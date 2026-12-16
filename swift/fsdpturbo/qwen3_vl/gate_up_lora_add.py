# Copyright (c) ModelScope Contributors. All rights reserved.
"""Fuse the residual scaling for the two widest standard LoRA projections."""
import torch
from peft.tuners.lora.layer import Linear as LoraLinear

from .bf16_lora_compute import BF16ComputeLinear


def wrap_forward(module, adapter):
    original = module.forward

    def forward(value, *args, **kwargs):
        if (args or kwargs or module.merged or module.disable_adapters or module.active_adapters != [adapter]):
            return original(value, *args, **kwargs)
        base_output = module.base_layer(value)
        adapter_output = module.lora_B[adapter](module.lora_A[adapter](value))
        module._vwi_lora_add_used = True
        return torch.add(base_output, adapter_output, alpha=module.scaling[adapter]).to(base_output.dtype)

    return forward


def enable_gate_up_lora_add(model):
    changed = []
    for name, module in model.named_modules():
        if not isinstance(module, LoraLinear) or not name.endswith(('.gate_proj', '.up_proj')):
            continue
        adapters = module.active_adapters
        if len(adapters) != 1 or module.lora_variant or module.cast_input_dtype_enabled:
            raise RuntimeError(f"Expected standard BF16 LoRA at {name}")
        adapter = adapters[0]
        if (not isinstance(module.lora_A[adapter], BF16ComputeLinear)
                or not isinstance(module.lora_B[adapter], BF16ComputeLinear)
                or not isinstance(module.lora_dropout[adapter], torch.nn.Identity)):
            raise RuntimeError(f"Unsupported adapter projections at {name}")
        module._vwi_lora_add_used = False
        module.forward = wrap_forward(module, adapter)
        changed.append(module)
    if not changed:
        raise RuntimeError('No gate/up LoRA projections were found')
    return changed
