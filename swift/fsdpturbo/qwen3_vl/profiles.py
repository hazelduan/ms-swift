# Copyright (c) ModelScope Contributors. All rights reserved.
"""Settings shared by the four VisualWebInstruct LoRA runs."""
import os
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Profile:
    model: str
    nodes: int
    token_budget: int
    binary_swiglu: bool
    patch_budget: Optional[int] = None

    @property
    def first_layer(self):
        return 12 if self.model == '8B' else 52

    @property
    def projection_scope(self):
        return 'all' if self.model == '8B' else 'attention'

    @property
    def fuse_gate_up(self):
        return self.model == '8B'

    def validate(self, args):
        if (args.model_type != 'qwen3_vl' or args.tuner_type != 'lora' or not args.freeze_vit or not args.freeze_aligner
                or args.lora_rank != 16 or args.lora_dropout != 0 or args.lora_alpha != 32):
            raise ValueError('Qwen3-VL MFU requires language LoRA r16/alpha32, no dropout and frozen vision/aligner.')
        if not args.qwen3_vl_length_file or not args.lazy_tokenize or len(args.dataset) != 1:
            raise ValueError('Specify one local JSONL dataset, lazy tokenization and --qwen3_vl_length_file.')
        if (args.gradient_accumulation_steps != 1 or args.logging_steps != 1 or args.resume_from_checkpoint
                or args.gradient_checkpointing or args.vit_gradient_checkpointing
                or args.fsdp_implementation != 'native' or args.cp_size != 1 or args.ep_size != 1 or args.tp_size != 1
                or args.efsdp_size != 1 or args.ep_dispatcher != 'eager' or args.offload_params):
            raise ValueError('The measured profiles require native FSDP, CP=TP=EP=GAS=1 and no offload or recompute.')
        if args.training_args.eval_strategy != 'no' or args.training_args.save_strategy != 'no':
            raise ValueError('The timed profiles require --save_strategy no --eval_strategy no.')
        if int(os.environ.get('WORLD_SIZE', '1')) != self.nodes * 8:
            raise ValueError(f'This profile requires {self.nodes * 8} ranks.')


PROFILES = {
    '8b-single': Profile('8B', 1, 20000, False, 37000),
    '8b-dual': Profile('8B', 2, 20000, True, 40000),
    '32b-single': Profile('32B', 1, 18000, True),
    '32b-dual': Profile('32B', 2, 18000, True),
}


def get_profile(name: str) -> Profile:
    """Resolve a measured profile without importing the accelerator runtime."""
    if name not in PROFILES:
        raise ValueError(f'Unknown Qwen3-VL profile {name!r}. Choose from {list(PROFILES)}.')
    return PROFILES[name]
