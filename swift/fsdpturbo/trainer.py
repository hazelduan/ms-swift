# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
import torch.distributed as dist
from dataclasses import replace
from fsdp_turbo.training.trainer import BaseTrainer
from functools import partial
from torch.utils.data import DataLoader, DistributedSampler

from swift.pipelines.train.tuner import TunerMixin
from swift.utils import seed_worker
from .loading import create_meta_model, load_rank0_model, materialize_sharded_model

_SHARD_MODULES = ('model.visual.blocks.{*}', 'model.visual.patch_embed', 'model.visual.pos_embed',
                  'model.language_model.layers.{*}', 'model.language_model.embed_tokens', 'lm_head')


def _scheduler_name(train_args) -> str:
    return getattr(train_args.lr_scheduler_type, 'value', train_args.lr_scheduler_type)


def build_fsdpturbo_config(args):
    from fsdp_turbo.fsdp_turbo_config import (CheckpointConfig, DataConfig, DistributedConfig, FSDPPlanConfig,
                                              FSDPTurboConfig, ModelConfig, OptimizerConfig, TrainRunConfig)

    train_args = args.training_args
    return FSDPTurboConfig(
        model=ModelConfig(
            model_name_or_path=args.model,
            tokenizer_name_or_path=args.model,
            torch_dtype=args.torch_dtype,
        ),
        optimizer=OptimizerConfig(
            optimizer_type='AdamW',
            weight_decay=train_args.weight_decay,
            adam_beta1=train_args.adam_beta1,
            adam_beta2=train_args.adam_beta2,
            adam_epsilon=train_args.adam_epsilon,
            lr=train_args.learning_rate,
            warmup_ratio=train_args.warmup_ratio,
            lr_scheduler_type=_scheduler_name(train_args),
            clip_grad=train_args.max_grad_norm,
        ),
        data=DataConfig(
            dataset_path=','.join((args.dataset or []) + (args.cached_dataset or [])),
            batch_size=train_args.per_device_train_batch_size,
            max_seq_length=args.max_length,
            num_workers=train_args.dataloader_num_workers,
            pin_memory=train_args.dataloader_pin_memory,
            shuffle=train_args.train_dataloader_shuffle,
        ),
        run=TrainRunConfig(
            seed=train_args.seed,
            max_steps=train_args.max_steps,
            # A positive max_steps owns termination, even for one-batch epochs.
            num_train_epochs=train_args.max_steps * train_args.gradient_accumulation_steps,
            gradient_accumulation_steps=train_args.gradient_accumulation_steps,
            logging_steps=train_args.logging_steps,
        ),
        checkpoint=CheckpointConfig(output_dir=args.output_dir, save_steps=train_args.max_steps + 1),
        distributed=DistributedConfig(
            fully_shard_parallel_size=args.fsdp_size,
            fsdp_plan=FSDPPlanConfig(
                apply_modules={pattern: {}
                               for pattern in _SHARD_MODULES},
                hook_modules=['model.language_model.layers.{*}'],
                # Retain FP32 loss and LoRA masters alongside the frozen BF16 weights.
                param_dtype=None,
                output_dtype=None,
                reduce_dtype='bf16',
                num_to_forward_prefetch=args.forward_prefetch,
                num_to_backward_prefetch=args.backward_prefetch,
            )))


class FSDPTurboTrainer(BaseTrainer):
    """Use Swift tokenization and PEFT with the FSDPTurbo training loop."""

    def __init__(self, args, template, processor, train_dataset):
        self.args = args
        self.train_args = args.training_args
        self.template = template
        self.train_dataset = train_dataset
        self._accumulated_tokens = 0
        self._gradient_scale = 1.0
        self._replicated_parameters = []
        super().__init__(config=build_fsdpturbo_config(args))
        self.processor = processor

    def setup(self):
        super().setup()
        self._initialize_loss_group()
        steps_per_epoch = len(self.dataloader)
        if steps_per_epoch < 1:
            raise ValueError('FSDPTurbo requires at least one local training batch per epoch.')

    def _initialize_loss_group(self):
        # HCCL allocates communicator buffers lazily. Initialize the separate
        # metric-reduction group before backward fills the allocator cache.
        parallel_state = self.model.parallel_state
        if parallel_state.get_data_group_size() > 1:
            device = self.train_args.device
            probe = torch.zeros((), device=device)
            dist.all_reduce(probe, group=parallel_state.get_data_group())
            probe.item()  # Complete communicator allocation before training.

    def _init_distributed(self):
        from fsdp_turbo.utils.log import set_log_level

        # Swift may already own the process group, so BaseTrainer can return
        # before configuring the backend topology and per-step metric logs.
        set_log_level('INFO')
        super()._init_distributed()

    def build_tokenizer(self):
        return self.template.tokenizer

    def build_model(self):
        from fsdp_turbo.fsdp_turbo import FSDPTurbo

        source_model, dtypes = load_rank0_model(self.args)
        model = create_meta_model(self.args)
        for name, param in model.named_parameters():
            param.data = param.data.to(dtypes[name])

        def prepare(base_model):
            peft = TunerMixin.prepare_model(
                self.args, base_model, template=self.template, train_dataset=self.train_dataset)
            return peft.get_base_model()

        model = prepare(model)
        if source_model is not None:
            source_model = prepare(source_model)
        # Exclude only FP32 tensors. Skipping whole projections also skips frozen base weights.
        replicated = {name for name, param in model.named_parameters() if param.dtype == torch.float32}
        plan = replace(self.config.distributed.fsdp_plan, ignored_params=sorted(replicated))
        self.config = replace(self.config, distributed=replace(self.config.distributed, fsdp_plan=plan))
        model.config.use_cache = False
        self.template.model = model
        wrapped = FSDPTurbo(self.config, model)
        materialize_sharded_model(wrapped.model, source_model)
        device = self.train_args.device
        for buffer in wrapped.model.buffers():
            buffer.data = buffer.data.to(device)
        for name, parameter in wrapped.model.named_parameters():
            if name in replicated:
                parameter.data = parameter.data.to(device)
                if parameter.requires_grad:
                    self._replicated_parameters.append(parameter)
            elif parameter.requires_grad:
                raise RuntimeError(f'Expected a replicated FP32 LoRA master for {name}')
        self.template.model = wrapped.model
        return wrapped

    def _sync_replicated_gradients(self):
        if not self._replicated_parameters or not dist.is_initialized() or dist.get_world_size() == 1:
            return
        parameters = [parameter for parameter in self._replicated_parameters if parameter.requires_grad]
        if not parameters:
            return
        # All ranks participate even when a local branch was unused. Globally
        # unused replicas retain grad=None, so AdamW cannot decay them.
        present = torch.tensor([parameter.grad is not None for parameter in parameters],
                               device=parameters[0].device,
                               dtype=torch.int32)
        gradients = torch.cat([
            (parameter.grad.detach() if parameter.grad is not None else torch.zeros_like(parameter)).reshape(-1)
            for parameter in parameters
        ])
        dist.all_reduce(gradients, op=dist.ReduceOp.SUM)
        dist.all_reduce(present, op=dist.ReduceOp.SUM)
        gradients.div_(dist.get_world_size())
        for parameter, gradient, active in zip(parameters, gradients.split([p.numel() for p in parameters]),
                                               present.tolist()):
            parameter.grad = gradient.view_as(parameter) if active else None

    def _on_optimizer_step(self):
        self._sync_replicated_gradients()
        for parameter in self.model.parameters():
            if parameter.grad is not None:
                parameter.grad.mul_(self._gradient_scale)
        return super()._on_optimizer_step()

    def sync_loss(self, accumulated_losses):
        """Normalize each update by the global count of valid next-token labels."""
        result = super().sync_loss(accumulated_losses)
        state = self.model.parallel_state
        tokens = self._accumulated_tokens.clone()
        data_size = state.get_group_size('data')
        if data_size > 1:
            dist.all_reduce(tokens, group=state.get_group('data'))
        total_tokens = tokens.item()
        if total_tokens == 0:
            raise ValueError('An optimizer update requires at least one valid next-token label.')
        self._gradient_scale = self.config.run.gradient_accumulation_steps * data_size / total_tokens
        result['loss'] *= self._gradient_scale
        self._accumulated_tokens = 0
        return result

    def build_dataloader(self):
        if self.train_dataset is None:
            raise ValueError('FSDPTurbo requires a training dataset.')
        parallel_state = self.model.parallel_state
        sampler = DistributedSampler(
            self.train_dataset,
            num_replicas=parallel_state.get_data_group_size(),
            rank=parallel_state.get_data_rank(),
            shuffle=self.train_args.train_dataloader_shuffle,
            seed=self.args.data_seed,
            drop_last=self.train_args.dataloader_drop_last,
        )
        workers = self.train_args.dataloader_num_workers
        collator = partial(self.template.data_collator, padding_to=None)
        kwargs = {
            'dataset': self.train_dataset,
            'batch_size': self.train_args.per_device_train_batch_size,
            'sampler': sampler,
            'collate_fn': collator,
            'num_workers': workers,
            'pin_memory': self.train_args.dataloader_pin_memory,
            'drop_last': self.train_args.dataloader_drop_last,
            'worker_init_fn': partial(seed_worker, num_workers=workers, rank=parallel_state.get_data_rank()),
            # Worker seeding must not consume the model RNG.
            'generator': torch.Generator().manual_seed(self.args.data_seed),
        }
        if workers > 0:
            kwargs.update({
                'persistent_workers': self.train_args.dataloader_persistent_workers,
                'prefetch_factor': self.train_args.dataloader_prefetch_factor,
                'multiprocessing_context': self.train_args.dataloader_multiprocessing_context,
            })
            kwargs = {key: value for key, value in kwargs.items() if value is not None}
        return DataLoader(**kwargs)

    def build_scheduler(self):
        from transformers import get_scheduler

        steps = self._resolve_max_steps()
        return get_scheduler(
            _scheduler_name(self.train_args),
            optimizer=self.optimizer,
            num_warmup_steps=self.train_args.get_warmup_steps(steps),
            num_training_steps=steps,
            scheduler_specific_kwargs=self.train_args.lr_scheduler_kwargs or {})

    def build_optimizer(self):
        from fsdp_turbo.quantization.cache import hook_optimizer_step
        from fsdp_turbo.training.factories import OptimizerFactory
        from transformers import Trainer

        decay_names = set(Trainer.get_decay_parameter_names(None, self.model))
        config = self.config.optimizer
        groups = [{
            'params': [
                parameter for name, parameter in self.model.named_parameters()
                if parameter.requires_grad and (name in decay_names) == decay
            ],
            'weight_decay':
            config.weight_decay if decay else 0.0,
        } for decay in (True, False)]
        kwargs = dict(lr=config.lr, betas=(config.adam_beta1, config.adam_beta2), eps=config.adam_epsilon)
        optimizer = OptimizerFactory.create(config.optimizer_type, groups, **kwargs)
        hook_optimizer_step(self.model, optimizer)
        return optimizer

    def _prepare_model_inputs(self, batch):
        loss_scale = batch.pop('loss_scale', None)
        batch.pop('channel', None)
        batch.pop('text_position_ids', None)
        batch.pop('_extra_kwargs', None)
        if loss_scale is not None and 'labels' in batch:
            active_scale = loss_scale.masked_select(batch['labels'].ne(-100))
            if active_scale.numel() and not torch.all(active_scale.eq(1)):
                raise NotImplementedError('Non-uniform Swift loss scaling is not supported by FSDPTurbo yet.')
        batch['use_cache'] = False
        return batch

    def train_step(self, batch):
        outputs = self.model(**self._prepare_model_inputs(batch))
        if outputs.loss is None:
            raise RuntimeError('Model did not return a loss; ensure the batch contains labels.')
        tokens = batch['labels'][..., 1:].ne(-100).sum()
        self._accumulated_tokens = self._accumulated_tokens + tokens.detach()
        # Backpropagate token sums; the complete update is normalized before clipping.
        loss = torch.where(tokens > 0, outputs.loss, 0) * tokens / self.config.run.gradient_accumulation_steps
        loss.backward()
        return loss, getattr(outputs, 'aux_loss', None)

    @property
    def result(self):
        history = []
        if self._monitor is not None:
            history = [{
                'step': step,
                'loss': loss,
                'step_time': step_time,
                'grad_norm': float(grad_norm) if grad_norm is not None else None,
            } for step, loss, step_time, grad_norm in self._monitor.loss_history]
        return {'global_step': self._global_step, 'log_history': history}
