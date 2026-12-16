# Copyright (c) ModelScope Contributors. All rights reserved.
"""Load one Qwen3-VL checkpoint and broadcast directly into the local FSDP shards."""
import torch.distributed as dist
from datetime import timedelta

from .qwen3_vl.profiles import get_profile


def _model_class_kwargs(args):
    from fsdp_turbo.models.qwen.qwen3_vl import (FSDPTurboQwen3VLPackedBinaryForConditionalGeneration,
                                                 FSDPTurboQwen3VLPackedForConditionalGeneration)

    profile = get_profile(args.qwen3_vl_mfu_profile)
    cls = (
        FSDPTurboQwen3VLPackedBinaryForConditionalGeneration
        if profile.binary_swiglu else FSDPTurboQwen3VLPackedForConditionalGeneration)
    return {'auto_model_cls': cls}


def _read_pretrained_model(args):
    model_class = _model_class_kwargs(args)['auto_model_cls']

    class CheckedModel(model_class):
        """Fail before broadcasting if a checkpoint tensor was missing or mismatched."""

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            kwargs['output_loading_info'] = True
            model, info = super().from_pretrained(*args, **kwargs)
            failures = {key: info[key] for key in ('missing_keys', 'mismatched_keys', 'error_msgs') if info.get(key)}
            if failures:
                raise ValueError(f'Incomplete pretrained checkpoint: {failures}')
            return model

    model, _ = args.get_model_processor(device_map='cpu', auto_model_cls=CheckedModel)
    return model


def load_rank0_model(args):
    """Keep accelerator collectives out of the rank-zero disk I/O wait."""
    source_model = None
    payload = [None]
    group = dist.new_group(backend='gloo', timeout=timedelta(seconds=args.ddp_timeout))
    try:
        if dist.get_rank() == 0:
            try:
                source_model = _read_pretrained_model(args)
                payload[0] = ({name: param.dtype for name, param in source_model.named_parameters()}, None)
            except Exception as error:
                payload[0] = (None, f'{type(error).__name__}: {error}')
        dist.broadcast_object_list(payload, src=0, group=group)
    finally:
        dist.destroy_process_group(group)
    dtypes, error = payload[0]
    if error is not None:
        raise RuntimeError(f'FSDPTurbo rank-0 checkpoint loading failed: {error}')
    return source_model, dtypes


def create_meta_model(args):
    from accelerate import init_empty_weights

    with init_empty_weights(include_buffers=False):
        model, _ = args.get_model_processor(device_map='cpu', return_dummy_model=True, **_model_class_kwargs(args))
    return model


def materialize_sharded_model(model, source_model):
    """Preserve non-persistent rotary buffers while loading the checkpoint via DCP."""
    from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict

    state_dict = source_model.state_dict() if source_model is not None else {}
    set_model_state_dict(
        model,
        state_dict,
        options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True),
    )
    missing = [name for name, tensor in list(model.named_parameters()) + list(model.named_buffers()) if tensor.is_meta]
    if missing:
        raise RuntimeError(f'FSDPTurbo checkpoint left meta tensors: {missing}')
