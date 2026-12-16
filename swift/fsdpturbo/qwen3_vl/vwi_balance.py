# Copyright (c) ModelScope Contributors. All rights reserved.
"""Balance supervised head work while preserving the vision and token limits."""
import json
import torch
from bisect import bisect_right
from itertools import accumulate, chain
from pathlib import Path

from .image_cost_sampler import ImageCostBatchSampler, balanced_assignment


def balance_head(ranks: list[list[int]], vision: list[int], labels: list[int], chunk_size: int) -> list[list[int]]:
    """Improve the slowest CE rank with within-batch swaps of equal cardinality."""
    vision_load = [sum(vision[i] for i in rank) for rank in ranks]
    label_load = [sum(labels[i] for i in rank) for rank in ranks]
    vision_limit = max(vision_load) * 1.02
    for _ in range(len(ranks)):
        heavy = max(range(len(ranks)), key=label_load.__getitem__)
        lightest = min(label_load)
        if (label_load[heavy] + chunk_size - 1) // chunk_size == (lightest + chunk_size - 1) // chunk_size:
            break
        best = None
        for light in range(len(ranks)):
            gap = label_load[heavy] - label_load[light]
            if gap <= 0:
                continue
            for src, a in enumerate(ranks[heavy]):
                for dst, b in enumerate(ranks[light]):
                    label_shift = labels[a] - labels[b]
                    if not 0 < label_shift < gap:
                        continue
                    vision_shift = vision[a] - vision[b]
                    if max(vision_load[heavy] - vision_shift, vision_load[light] + vision_shift) > vision_limit:
                        continue
                    # Prefer a large reduction in imbalance without raising the vision peak.
                    score = (label_shift * (gap - label_shift), -abs(vision_shift))
                    if best is None or score > best[0]:
                        best = (score, light, src, dst, label_shift, vision_shift)
        if best is None:
            break
        _, light, src, dst, label_shift, vision_shift = best
        ranks[heavy][src], ranks[light][dst] = ranks[light][dst], ranks[heavy][src]
        label_load[heavy] -= label_shift
        label_load[light] += label_shift
        vision_load[heavy] -= vision_shift
        vision_load[light] += vision_shift
    return ranks


class HeadBalancedBatchSampler(ImageCostBatchSampler):
    """Reuse the original global batches and balance image and CE work across ranks."""

    def __init__(self, *args, label_counts: list[int], ce_chunk_size: int, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.label_counts = label_counts
        self.ce_chunk_size = ce_chunk_size

    def __iter__(self):
        batches = self._global_batches()
        local_batches = []
        for batch in batches:
            costs = self._balance_costs(batch)
            vision = balanced_assignment(batch, self.lengths, costs, self.sampler.num_replicas, self.vision_weight)
            mixed = balance_head(vision, costs, self.label_counts, self.ce_chunk_size)
            local_batches.append(mixed[self.sampler.rank])
        if self.audit_dir:
            self.audit_dir.mkdir(parents=True, exist_ok=True)
            record = self.audit_dir / f"head-cost-schedule.epoch{self.sampler.epoch}.rank{self.sampler.rank}.json"
            record.write_text(json.dumps(dict(original_global_batches=batches, local_batches=local_batches)))
        for rank_batch in local_batches:
            assert len(rank_batch) * max(self.lengths[i] for i in rank_batch) <= self.token_budget
            yield rank_batch

    def _balance_costs(self, batch):
        return self.image_costs


class VisionBudgetBatchSampler(HeadBalancedBatchSampler):
    """Use larger text batches while limiting the average visual patches per rank."""

    def __init__(self, *args, patch_counts, patch_budget, **kwargs):
        super().__init__(*args, **kwargs)
        if len(patch_counts) != len(self.lengths) or patch_budget <= 0:
            raise ValueError('Expected one visual patch count for every sample and a positive budget')
        self.patch_counts = patch_counts
        self.patch_budget = patch_budget
        self._vision_epoch = None
        self._vision_batches = []

    def _balance_costs(self, batch):
        total_patches = max(1, sum(self.patch_counts[index] for index in batch))
        total_attention = max(1, sum(self.image_costs[index] for index in batch))
        return {
            index: 0.75 * self.patch_counts[index] / total_patches + 0.25 * self.image_costs[index] / total_attention
            for index in batch
        }

    def _global_batches(self):
        sampler = self.sampler
        if self._vision_epoch == sampler.epoch:
            return self._vision_batches
        indices = sorted(chain.from_iterable(super()._global_batches()), key=self.lengths.__getitem__, reverse=True)
        prefix = list(accumulate((self.patch_counts[index] for index in indices), initial=0))
        ranks = sampler.num_replicas
        start = 0
        batches = []
        while start < len(indices):
            max_mbs = min(self.maximum_batch_size, self.token_budget // self.lengths[indices[start]],
                          (len(indices) - start) // ranks)
            limit = prefix[start] + self.patch_budget * ranks
            eligible = bisect_right(prefix, limit, lo=start, hi=start + max_mbs * ranks + 1) - 1 - start
            batch_mbs = max(1, eligible // ranks)
            end = start + batch_mbs * ranks
            batches.append(indices[start:end])
            start = end
        if sampler.shuffle:
            generator = torch.Generator().manual_seed(sampler.seed + sampler.epoch)
            batches = [batches[index] for index in torch.randperm(len(batches), generator=generator).tolist()]
        self._vision_epoch = sampler.epoch
        self._vision_batches = batches
        return batches
