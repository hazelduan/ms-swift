# Copyright (c) ModelScope Contributors. All rights reserved.
"""Keep FP32 LoRA masters while computing small projections in BF16."""
import torch
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from torch.nn import functional as F


class BF16ComputeLinear(nn.Linear):

    @classmethod
    def from_linear(cls, source):
        assert isinstance(source, nn.Linear)
        assert source.weight.dtype == torch.float32
        target = cls.__new__(cls)
        nn.Module.__init__(target)
        target.in_features = source.in_features
        target.out_features = source.out_features
        target.weight = source.weight
        target.bias = source.bias
        return target

    def forward(self, value):
        bias = None if self.bias is None else self.bias.to(torch.bfloat16)
        return F.linear(value.to(torch.bfloat16), self.weight.to(torch.bfloat16), bias)


def enable_bf16_lora_compute(model):
    """Reuse Parameter identities so optimizers and replica reduction stay intact."""
    changed = []
    for name, module in model.named_modules():
        if not isinstance(module, LoraLinear):
            continue
        assert not module.merged and not any(module.use_dora.values())
        assert not module.lora_variant
        for adapter in module.lora_A:
            assert isinstance(module.lora_dropout[adapter], nn.Identity)
            module.lora_A[adapter] = BF16ComputeLinear.from_linear(module.lora_A[adapter])
            module.lora_B[adapter] = BF16ComputeLinear.from_linear(module.lora_B[adapter])
        module.cast_input_dtype_enabled = False
        changed.append(name)
    if not changed:
        raise ValueError('No supported PEFT linear adapters found.')
    return changed
