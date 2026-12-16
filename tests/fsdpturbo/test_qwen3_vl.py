# Copyright (c) ModelScope Contributors. All rights reserved.
"""Exercise the VL model selection, real PEFT adapters and the measured sampler."""
import importlib.util
import re
import torch
import unittest
from collections import Counter
from pathlib import Path
from torch.utils.data import DistributedSampler
from types import SimpleNamespace
from unittest import mock

from swift.fsdpturbo.loading import _model_class_kwargs, load_rank0_model
from swift.fsdpturbo.qwen3_vl.profiles import PROFILES
from swift.fsdpturbo.qwen3_vl.vwi_balance import VisionBudgetBatchSampler


class TestVLBatching(unittest.TestCase):

    def test_variable_batches_keep_global_samples_and_per_rank_budget(self):
        lengths = [400 + (i * 13) % 750 for i in range(64)]
        costs = [(i + 1)**2 for i in range(64)]
        schedules = []
        for rank in range(4):
            source = DistributedSampler(lengths, num_replicas=4, rank=rank, seed=42)
            sampler = VisionBudgetBatchSampler(
                source,
                lengths,
                8,
                4800,
                costs,
                1.0,
                label_counts=[value // 2 for value in lengths],
                ce_chunk_size=768,
                patch_counts=[i + 1 for i in range(64)],
                patch_budget=140)
            batches = list(sampler)
            self.assertEqual(len(batches), len(sampler))
            for batch in batches:
                self.assertLessEqual(len(batch) * max(lengths[i] for i in batch), 4800)
            schedules.append(batches)
        self.assertEqual(Counter(i for rank in schedules for batch in rank for i in batch), Counter(range(64)))
        for step in zip(*schedules):
            self.assertEqual(len({len(batch) for batch in step}), 1)

    def test_loading_failure_releases_cpu_group(self):
        args = SimpleNamespace(model_type='qwen3_vl', resume_from_checkpoint=None, ddp_timeout=7200)
        with mock.patch('swift.fsdpturbo.loading.dist') as dist, mock.patch(
                'swift.fsdpturbo.loading._read_pretrained_model', side_effect=OSError('missing weight')):
            dist.get_rank.return_value = 0
            with self.assertRaisesRegex(RuntimeError, 'missing weight'):
                load_rank0_model(args)
            self.assertEqual(dist.new_group.call_args.kwargs['backend'], 'gloo')
            self.assertIs(dist.broadcast_object_list.call_args.kwargs['group'], dist.new_group.return_value)
            dist.destroy_process_group.assert_called_once_with(dist.new_group.return_value)


@unittest.skipUnless(importlib.util.find_spec('fsdp_turbo'), 'requires FSDPTurbo')
class TestQwen3VLProfiles(unittest.TestCase):

    def test_all_profiles_use_the_declared_layers_and_update_real_adapters(self):
        from peft import LoraConfig, get_peft_model
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig

        from swift.fsdpturbo.qwen3_vl.bf16_lora_compute import enable_bf16_lora_compute
        from swift.fsdpturbo.qwen3_vl.gate_up_lora_add import enable_gate_up_lora_add

        examples = Path(__file__).resolve().parents[2] / 'examples/train/fsdpturbo/qwen3_vl'
        for name, profile in PROFILES.items():
            with self.subTest(profile=name):
                script = next(examples.glob('*_qwen3vl_' + name.replace('-', '_') + '.sh')).read_text()
                regex = re.search(r"--target_regex '([^']+)'", script).group(1)
                cls = _model_class_kwargs(SimpleNamespace(model_type='qwen3_vl',
                                                          qwen3_vl_mfu_profile=name))['auto_model_cls']
                depth = 36 if name.startswith('8b') else 64
                config = Qwen3VLConfig(
                    text_config=dict(
                        vocab_size=64,
                        hidden_size=16,
                        intermediate_size=32,
                        num_hidden_layers=depth,
                        num_attention_heads=2,
                        num_key_value_heads=1,
                        head_dim=8,
                        pad_token_id=0,
                        rope_parameters=dict(rope_type='default', rope_theta=500000., mrope_section=[1, 1, 2])),
                    vision_config=dict(
                        depth=1,
                        hidden_size=16,
                        intermediate_size=32,
                        num_heads=2,
                        patch_size=16,
                        temporal_patch_size=2,
                        spatial_merge_size=2,
                        out_hidden_size=16,
                        num_position_embeddings=16,
                        deepstack_visual_indexes=[0]),
                    image_token_id=60,
                    video_token_id=61,
                    vision_start_token_id=62,
                    vision_end_token_id=63)
                model = cls(config).to(torch.bfloat16)
                peft = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=regex))
                opt = torch.optim.AdamW([p for p in peft.parameters() if p.requires_grad], lr=1e-5)
                before = [p.detach().clone() for p in opt.param_groups[0]['params']]
                enabled = enable_bf16_lora_compute(model)
                self.assertEqual(len(enabled), 168 if depth == 36 else 48)
                fused = enable_gate_up_lora_add(model) if profile.fuse_gate_up else []
                self.assertEqual(len(fused), 48 if depth == 36 else 0)
                ids = torch.tensor([[5, 6, 7, 8], [4, 5, 6, 0]])
                labels = ids.clone()
                labels[:, 0] = -100
                labels[ids == 0] = -100
                loss = model(input_ids=ids, attention_mask=ids.ne(0).long(), labels=labels).loss
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                params = opt.param_groups[0]['params']
                self.assertTrue(all(p.dtype == torch.float32 and p.grad is not None for p in params))
                self.assertTrue(all(m._vwi_lora_add_used for m in fused))
                opt.step()
                self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, params)))
