# Copyright (c) ModelScope Contributors. All rights reserved.
import os
import torch
from dataclasses import dataclass
from typing import Optional

from swift.arguments import SftArguments
from .qwen3_vl.profiles import get_profile


@dataclass
class FSDPTurboSftArguments(SftArguments):
    """Swift arguments for the Qwen3-VL VisualWebInstruct LoRA runs."""

    fsdp_size: int = 1
    forward_prefetch: int = 1
    backward_prefetch: int = 1
    fsdp_implementation: str = 'native'
    tp_size: int = 1
    cp_size: int = 1
    ep_size: int = 1
    efsdp_size: int = 1
    ep_dispatcher: str = 'eager'
    offload_params: bool = False
    qwen3_vl_mfu_profile: Optional[str] = None
    qwen3_vl_length_file: Optional[str] = None
    add_version: bool = False
    optim: str = 'adamw_torch'

    def __post_init__(self):
        if self.enable_npu_model_patch or self.fsdp or self.deepspeed or self.add_version:
            raise ValueError('Disable Swift NPU model patches, other parallel backends and output versioning.')
        if self.resume_from_checkpoint or self.sequence_parallel_size != 1 or self.padding_free or self.packing:
            raise ValueError('The MFU profiles own the input layout and require a fresh run.')
        if self.fsdp_size < 1 or int(os.environ.get('WORLD_SIZE', '1')) % self.fsdp_size:
            raise ValueError('fsdp_size must be a positive divisor of WORLD_SIZE.')
        if self.forward_prefetch < 0 or self.backward_prefetch < 0:
            raise ValueError('FSDP prefetch counts must be non-negative.')
        super().__post_init__()
        if self.model_type != 'qwen3_vl' or self.tuner_type != 'lora' or self.task_type != 'causal_lm':
            raise ValueError('This FSDPTurbo branch supports Qwen3-VL LoRA SFT.')
        if self.tuner_backend != 'peft' or self.use_swift_lora or self.freeze_llm or self.adapters:
            raise ValueError('Use fresh PEFT language adapters.')
        if (self.target_parameters or self.modules_to_save or self.use_dora or self.lorap_lr_ratio is not None
                or self.lora_bias != 'none' or self.init_weights not in (True, 'gaussian')):
            raise ValueError('The measured profiles use vanilla linear LoRA without bias.')
        if self.attn_impl != 'eager' or self.torch_dtype != torch.bfloat16 or self.quant_method:
            raise ValueError('Use --attn_impl eager and unquantized BF16 weights for the packed VL model.')
        if self.max_steps <= 0 or self.streaming or self.group_by_length:
            raise ValueError('Set a positive max_steps and use an indexed dataset with the VL sampler.')
        if self.optimizer is not None or self.use_galore or self.training_args.optim != 'adamw_torch':
            raise ValueError('FSDPTurbo uses AdamW for these profiles.')
        custom_loss = self.loss_type is not None or self.enable_dft_loss or self.enable_channel_loss
        if custom_loss or self.label_smoothing_factor:
            raise ValueError('The packed head requires unmodified causal language modeling loss.')
        # The CPU length pass runs without a distributed profile and produces the length file.
        if self.qwen3_vl_mfu_profile:
            get_profile(self.qwen3_vl_mfu_profile).validate(self)
        elif not self.use_cpu:
            raise ValueError('Select a --qwen3_vl_mfu_profile to train.')
