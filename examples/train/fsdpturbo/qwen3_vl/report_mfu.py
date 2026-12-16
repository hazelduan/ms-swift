# Copyright (c) ModelScope Contributors. All rights reserved.
"""Reproduce the archived language-LoRA useful FLOPs accounting from rank receipts."""

import argparse
import json
import math
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

from swift.fsdpturbo.qwen3_vl.profiles import get_profile

PEAK_BF16_TFLOPS = 432
WARMUP = 5
ATTENTION = ('q_proj', 'k_proj', 'v_proj', 'o_proj')
PROJECTIONS = {'attention': ATTENTION, 'all': (*ATTENTION, 'gate_proj', 'up_proj', 'down_proj')}


def projection_shapes(text):
    hidden = text['hidden_size']
    query = text['num_attention_heads'] * text['head_dim']
    kv = text['num_key_value_heads'] * text['head_dim']
    inner = text['intermediate_size']
    return {
        'q_proj': (hidden, query),
        'k_proj': (hidden, kv),
        'v_proj': (hidden, kv),
        'o_proj': (query, hidden),
        'gate_proj': (hidden, inner),
        'up_proj': (hidden, inner),
        'down_proj': (inner, hidden)
    }


def visual_forward(vision, grids):
    width, depth = vision['hidden_size'], vision['depth']
    patch = vision['in_channels'] * vision['temporal_patch_size'] * vision['patch_size']**2 * width
    blocks = depth * (4 * width**2 + 2 * width * vision['intermediate_size'])
    merge = vision['spatial_merge_size']**2
    merger_width = merge * width
    merger = (1 + len(vision['deepstack_visual_indexes'])) * (
        merger_width**2 + merger_width * vision['out_hidden_size'])
    linear_flops = 2 * (patch + blocks + merger / merge)
    return sum(linear_flops * t * h * w + 4 * depth * width * t * (h * w)**2 for t, h, w in grids)


def measure_files(read, log, cfg, profile):
    rank_count = profile.nodes * 8
    if not __debug__:
        raise RuntimeError('MFU receipt validation requires Python assertions. Disable -O.')
    result = json.loads(read('result.json'))
    assert cfg['text_config']['num_hidden_layers'] == (36 if profile.model == '8B' else 64)
    assert result['world_size'] == rank_count and result['tuner_type'] == 'lora'
    assert result['freeze_vit'] and result['freeze_aligner']
    steps, history = result['global_step'], result['log_history']
    assert [row['step'] for row in history] == list(range(1, steps + 1))
    assert all(math.isfinite(row[key]) for row in history for key in ('loss', 'grad_norm', 'step_time'))
    timings = re.findall(r'(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}).*?=>\s+Step (\d+) \|', log)
    wall_end = {int(step): datetime.strptime(stamp, '%Y-%m-%d %H:%M:%S,%f') for stamp, step in timings}
    assert len(timings) == steps, 'Incomplete or duplicate step timestamps'
    assert sorted(wall_end) == list(range(1, steps + 1)) and steps > WARMUP
    wall_seconds = (wall_end[steps] - wall_end[WARMUP]).total_seconds()
    assert wall_seconds > 0

    text = cfg['text_config']
    layers, hidden, heads = text['num_hidden_layers'], text['hidden_size'], text['num_attention_heads']
    shapes = projection_shapes(text)
    frozen_prefix = profile.first_layer
    projections = PROJECTIONS[profile.projection_scope]
    active_layers = layers - frozen_prefix
    base_matrix_params = sum(in_dim * out_dim for in_dim, out_dim in shapes.values())
    decoder_flops = (2 * frozen_prefix + 4 * active_layers) * base_matrix_params
    attention_factor = 4 * frozen_prefix + 12 * active_layers
    flops, totals = Counter(), Counter()
    peak, retries, oom = 0.0, 0, 0
    adapter_rank = 16
    trainable_weights = adapter_rank * sum(sum(shapes[name]) for name in projections) * active_layers

    for rank in range(rank_count):
        done = json.loads(read(f"training-complete.rank{rank}.json"))
        assert done['rank'] == rank and done['global_step'] == steps
        audit = json.loads(read(f"vwi-lora.rank{rank}.step{steps}.json"))
        assert audit['optimizer_contains_only_language_adapters'] and audit['freeze_vit'] and audit['freeze_aligner']
        assert audit['first_sampled_adapter_gradients_finite']
        assert audit['lora_rank'] == adapter_rank and audit['trainable_parameters'] == trainable_weights
        assert audit['projection_counts'] == dict.fromkeys(projections, active_layers)
        assert audit['bf16_lora_projections'] == len(projections) * active_layers
        assert audit['packed_rope_layers'] == layers
        if profile.fuse_gate_up:
            assert audit['fused_gate_up_residual_adds'] == 2 * active_layers
        queries = audit['query_gradient_requirements']
        first_requires_grad = queries[str(frozen_prefix)]['input']
        expected_attention = {
            str(index): {
                'input': index > frozen_prefix,
                'output': index >= frozen_prefix
            }
            for index in range(layers)
        }
        assert queries == expected_attention, (rank, 'Unexpected decoder gradient coverage')
        assert audit['adapter_layers'] == {str(index): sorted(projections) for index in range(frozen_prefix, layers)}
        assert any(value > 0 and math.isfinite(value) for value in audit['adapter_delta_norms'].values())
        base_flops_per_token, adapter_flops_per_token = decoder_flops, 6 * trainable_weights
        if not first_requires_grad:
            first_qkv = ('q_proj', 'k_proj', 'v_proj')
            base_flops_per_token -= 2 * sum(shapes[name][0] * shapes[name][1] for name in first_qkv)
            adapter_flops_per_token -= 2 * adapter_rank * sum(shapes[name][0]
                                                              for name in first_qkv if name in projections)

        allocator = [
            row for row in map(json.loads,
                               read(f"allocator.rank{rank}.jsonl").splitlines()) if 'allocation_retries' in row
        ]
        assert [row['step'] for row in allocator] == list(range(1, steps + 1))
        retries += max(row['allocation_retries'] for row in allocator)
        oom += max(row['out_of_memory_events'] for row in allocator)
        peak = max(peak, max(row['peak_allocated_bytes'] for row in allocator) / 2**30)
        workload = list(map(json.loads, read(f"workload-rank-{rank}.jsonl").splitlines()))
        assert [row['step'] for row in workload] == list(range(1, steps + 1))
        for row in workload[WARMUP:]:
            assert row['rank'] == rank and row['cp_size'] == row['tp_size'] == 1
            lengths, targets, grids = row['sequence_lengths'], row['supervised_tokens'], row['image_grid_thw']
            tokens = sum(lengths)
            totals.update(tokens=tokens, targets=targets, images=len(grids), examples=len(lengths))
            flops.update(
                frozen_decoder=base_flops_per_token * tokens,
                adapters=adapter_flops_per_token * tokens,
                text_attention=attention_factor * heads * text['head_dim'] * sum(n * (n + 1) // 2 for n in lengths),
                frozen_head=4 * hidden * text['vocab_size'] * targets,
                frozen_vision_and_aligner=visual_forward(cfg['vision_config'], grids))

    total_flops = sum(flops.values())
    steady_steps = steps - WARMUP
    return {
        'model': profile.model,
        'ranks': rank_count,
        'steps': steps,
        'warmup_steps': WARMUP,
        'wall_seconds': wall_seconds,
        'seconds_per_step': wall_seconds / steady_steps,
        'mfu_percent': 100 * total_flops / wall_seconds / (rank_count * PEAK_BF16_TFLOPS * 10**12),
        'peak_tflops_bf16_per_device': PEAK_BF16_TFLOPS,
        'useful_flops_per_step': total_flops / steady_steps,
        'useful_flops_per_token': total_flops / totals['tokens'],
        'flops_by_component': dict(flops),
        'useful_totals': dict(totals),
        'trainable_language_adapter_weights': trainable_weights,
        'lora_rank': adapter_rank,
        'lora_projections': projections,
        'frozen_forward_only_decoder_layers': frozen_prefix,
        'freeze_vit': True,
        'freeze_aligner': True,
        'loss_first': history[0]['loss'],
        'loss_last': history[-1]['loss'],
        'allocator_retries': retries,
        'allocator_oom_events': oom,
        'max_peak_allocated_gib': peak,
    }


def main():
    """Check all ranks before reporting wall-clock MFU for the requested profile."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True, help='Local Qwen3-VL config.json')
    parser.add_argument('--run', type=Path, required=True, help='Run directory with all ranks and train.node0.log')
    parser.add_argument('--profile', required=True, help='8b-single, 8b-dual, 32b-single or 32b-dual')
    args = parser.parse_args()
    profile = get_profile(args.profile)
    result = measure_files(lambda name: (args.run / name).read_text(encoding='utf-8'),
                           (args.run / 'train.node0.log').read_text(encoding='utf-8', errors='replace'),
                           json.loads(args.config.read_text(encoding='utf-8')), profile)
    content = json.dumps(result, indent=2)
    (args.run / 'mfu.json').write_text(content + '\n', encoding='utf-8')
    print(content)


if __name__ == '__main__':
    main()
