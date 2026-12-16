# Copyright (c) ModelScope Contributors. All rights reserved.
"""Instrument the opt-in language-only Qwen3-VL LoRA recipes."""
import json
import math
import re
import torch
import torch.distributed as dist
from collections import Counter
from fsdp_turbo.models.qwen.qwen3_vl import prepare_packed_metadata
from fsdp_turbo.models.qwen.qwen3_vl.packed import PackedTextAttention
from pathlib import Path
from torch.distributed.tensor import DTensor

from ..trainer import FSDPTurboTrainer
from .bf16_lora_compute import enable_bf16_lora_compute
from .gate_up_lora_add import enable_gate_up_lora_add
from .length_sampler import bucket_loader
from .profiles import get_profile


def local_sample(parameter):
    array = parameter.to_local() if isinstance(parameter, DTensor) else parameter
    flat = array.detach().reshape(-1)
    return flat[::max(1, flat.numel() // 256)][:256].float().cpu()


class Qwen3VLTrainer(FSDPTurboTrainer):
    """Keep the Swift optimizer and global target-token normalization."""

    def setup(self):
        self.profile = get_profile(self.args.qwen3_vl_mfu_profile)
        super().setup()
        bf16_lora_modules = enable_bf16_lora_compute(self.model.model)
        self.fused_lora_add = enable_gate_up_lora_add(self.model.model) if self.profile.fuse_gate_up else []
        trainable = {name: param for name, param in self.model.named_parameters() if param.requires_grad}
        if not trainable or any('.language_model.' not in name or '.lora_' not in name for name in trainable):
            raise RuntimeError(f"Expected only language LoRA parameters, got {list(trainable)[:10]}")
        parameters_in_optimizer = {id(param) for group in self.optimizer.param_groups for param in group['params']}
        if parameters_in_optimizer != {id(param) for param in trainable.values()}:
            raise RuntimeError('Optimizer parameters do not match the enabled language adapters')
        projection_counts = Counter(
            name.split('.lora_', 1)[0].rsplit('.', 1)[-1] for name in trainable if '.lora_B.' in name)
        candidates = [(name, param) for name, param in trainable.items() if '.lora_B.' in name]
        projection_layers = {}
        for name, _ in candidates:
            match = re.search(
                r'\.language_model\.layers\.(\d+)\.(?:_checkpoint_wrapped_module\.)?(?:self_attn|mlp)\.(\w+)\.lora_B\.',
                name)
            if not match:
                raise RuntimeError(f"Cannot identify the decoder layer for {name}")
            index, projection = match.groups()
            projection_layers.setdefault(index, []).append(projection)
        stride = max(1, len(candidates) // 8)
        self.adapter_samples = [(name, param, local_sample(param).clone()) for name, param in candidates[::stride]]
        self.lora_receipt = {
            'rank': dist.get_rank(),
            'lora_rank': self.args.lora_rank,
            'lora_alpha': self.args.lora_alpha,
            'trainable_parameters': sum(param.numel() for param in trainable.values()),
            'frozen_parameters': sum(param.numel() for param in self.model.parameters() if not param.requires_grad),
            'trainable_dtypes': dict(Counter(str(param.dtype) for param in trainable.values())),
            'projection_counts': projection_counts,
            'optimizer_contains_only_language_adapters': True,
            'adapter_layers': {
                index: sorted(values)
                for index, values in projection_layers.items()
            },
            'query_gradient_requirements': {},
            'freeze_vit': self.args.freeze_vit,
            'freeze_aligner': self.args.freeze_aligner,
            'bf16_lora_projections': len(bf16_lora_modules),
        }
        self.lora_receipt['packed_rope_layers'] = sum(
            isinstance(module, PackedTextAttention) for module in self.model.model.modules())
        depth = self.lora_receipt['packed_rope_layers']
        projections = {'q_proj', 'k_proj', 'v_proj', 'o_proj'}
        if self.profile.projection_scope == 'all':
            projections.update({'gate_proj', 'up_proj', 'down_proj'})
        expected = {str(i): sorted(projections) for i in range(self.profile.first_layer, depth)}
        if depth != (36 if self.profile.model == '8B' else 64) or self.lora_receipt['adapter_layers'] != expected:
            raise ValueError('Model depth or enabled LoRA projections do not match the selected MFU profile.')
        self.query_probes = {}
        for name, module in self.model.model.named_modules():
            match = re.search(
                r'(?:^|\.)language_model\.layers\.(\d+)\.(?:_checkpoint_wrapped_module\.)?self_attn\.q_proj$', name)
            if match:
                index = match.group(1)
                self.query_probes[index] = module.register_forward_hook(self._observe_query(index))

    def _observe_query(self, index):

        def observe(module, args, output):
            self.lora_receipt['query_gradient_requirements'][index] = {
                'input': args[0].requires_grad,
                'output': output.requires_grad,
            }
            if index == '0':
                self.lora_receipt['first_decoder_input_requires_grad'] = args[0].requires_grad
            self.query_probes[index].remove()

        return observe

    def _clip_grad_norm(self):
        if self._global_step == 0:
            for name, param, _ in self.adapter_samples:
                if param.grad is None or not torch.isfinite(local_sample(param.grad)).all():
                    raise RuntimeError(f"Missing or non-finite sampled LoRA gradient: {name}")
            self.lora_receipt['first_sampled_adapter_gradients_finite'] = True
        return super()._clip_grad_norm()

    def _on_log_step(self, loss, grad_norm, aux_loss=None, **kwargs):
        self._record_memory()
        super()._on_log_step(loss, grad_norm, aux_loss, **kwargs)
        if self._global_step in (1, self.args.max_steps):
            deltas = {
                name: float(torch.linalg.vector_norm(local_sample(param) - start))
                for name, param, start in self.adapter_samples
            }
            if not all(math.isfinite(delta) for delta in deltas.values()) or not any(delta > 0
                                                                                     for delta in deltas.values()):
                raise RuntimeError(f"Sampled language LoRA weights never changed: {deltas}")
            used_lora_add = sum(module._vwi_lora_add_used for module in self.fused_lora_add)
            if used_lora_add != len(self.fused_lora_add):
                raise RuntimeError('Some of the fused LoRA residual adds were not exercised')
            self.lora_receipt.update(step=self._global_step, adapter_delta_norms=deltas)
            self.lora_receipt['fused_gate_up_residual_adds'] = used_lora_add
            receipt = Path(self.args.output_dir) / f"vwi-lora.rank{dist.get_rank()}.step{self._global_step}.json"
            receipt.write_text(json.dumps(self.lora_receipt, indent=2))

    def build_dataloader(self):
        return bucket_loader(super().build_dataloader(), self.args, self.profile)

    def prepare_batch(self, batch):
        mask = batch['attention_mask']
        if mask.device.type != 'cpu':
            raise ValueError('Compute packed metadata on CPU before moving the batch to the accelerator.')
        batch.update(prepare_packed_metadata(mask, batch['labels']))
        grid = batch.get('image_grid_thw')
        record = dict(
            step=self._global_step + 1,
            rank=dist.get_rank(),
            sequence_lengths=mask.long().sum(-1).tolist(),
            padded_shape=list(batch['input_ids'].shape),
            supervised_tokens=batch['labels'][..., 1:].ne(-100).sum().item(),
            image_grid_thw=grid.tolist() if grid is not None else [],
            cp_size=self.args.cp_size,
            tp_size=self.args.tp_size)
        self._append(f'workload-rank-{dist.get_rank()}.jsonl', record)
        return super().prepare_batch(batch)

    def _append(self, name, record):
        with (Path(self.args.output_dir) / name).open('a', encoding='utf-8') as output:
            output.write(json.dumps(record) + '\n')

    def _record_memory(self):
        allocator = torch.get_device_module(self.train_args.device)
        stats = allocator.memory_stats()
        record = dict(
            step=self._global_step,
            rank=dist.get_rank(),
            allocated_bytes=allocator.memory_allocated(),
            reserved_bytes=allocator.memory_reserved(),
            peak_allocated_bytes=allocator.max_memory_allocated(),
            allocation_retries=stats.get('num_alloc_retries', 0),
            out_of_memory_events=stats.get('num_ooms', 0))
        self._append(f'allocator.rank{dist.get_rank()}.jsonl', record)

    def write_receipts(self, result):
        """Require a complete finite trace before marking a rank as finished."""
        steps = self.args.max_steps
        history = result['log_history']
        if result['global_step'] != steps or [row['step'] for row in history] != list(range(1, steps + 1)):
            raise RuntimeError('Incomplete optimizer step history.')
        if not all(math.isfinite(row[key]) for row in history for key in ('loss', 'grad_norm', 'step_time')):
            raise FloatingPointError('Non-finite metrics in the measured run.')
        rank = dist.get_rank()
        output = Path(self.args.output_dir)
        if rank == 0:
            result.update(
                world_size=dist.get_world_size(),
                tuner_type=self.args.tuner_type,
                freeze_vit=self.args.freeze_vit,
                freeze_aligner=self.args.freeze_aligner,
                fsdp_size=self.args.fsdp_size,
                qwen3_vl_mfu_profile=self.args.qwen3_vl_mfu_profile,
                per_device_token_budget=self.profile.token_budget)
            (output / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        (output / f'training-complete.rank{rank}.json').write_text(
            json.dumps(dict(rank=rank, global_step=steps)), encoding='utf-8')
