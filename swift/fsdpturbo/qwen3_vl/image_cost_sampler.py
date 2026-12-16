# Copyright (c) ModelScope Contributors. All rights reserved.
"""Per-step image-cost balancing with unchanged global samples."""
import json
from pathlib import Path

from .token_budget_sampler import TokenBudgetBatchSampler


def balanced_assignment(batch: list[int],
                        lengths: list[int],
                        image_costs: list[int],
                        world_size: int,
                        vision_weight: float = 0.6) -> list[list[int]]:
    """Balance image-attention work and text lengths at fixed per-rank cardinality.

    The original sampler bounds the longest sample times this cardinality, so
    any within-step permutation retains its padded-token memory bound.
    """
    capacity, remainder = divmod(len(batch), world_size)
    if remainder or capacity < 1 or not 0 <= vision_weight <= 1:
        raise ValueError('A global batch needs equal nonempty rank cardinalities and a valid vision weight')
    mean_length = sum(lengths[index] for index in batch) / world_size
    mean_image = sum(image_costs[index] for index in batch) / world_size
    costs = {
        index: (1 - vision_weight) * lengths[index] / max(mean_length, 1)
        + vision_weight * image_costs[index] / max(mean_image, 1)
        for index in batch
    }
    order = sorted(enumerate(batch), key=lambda pair: (-costs[pair[1]], pair[0]))
    assigned = [[] for _ in range(world_size)]
    load = [0.0] * world_size
    tokens = [0] * world_size
    for _, index in order:
        rank = min((rank for rank in range(world_size) if len(assigned[rank]) < capacity),
                   key=lambda rank: (load[rank], tokens[rank], rank))
        assigned[rank].append(index)
        load[rank] += costs[index]
        tokens[rank] += lengths[index]
    return assigned


class ImageCostBatchSampler(TokenBudgetBatchSampler):
    """Preserve epoch generation and move samples only among ranks of one step."""

    def __init__(self,
                 sampler,
                 lengths,
                 maximum_batch_size,
                 token_budget,
                 image_costs,
                 vision_weight: float = 0.6,
                 audit_dir: Path | None = None):
        super().__init__(sampler, lengths, maximum_batch_size, token_budget)
        if len(image_costs) != len(lengths) or any(cost < 0 for cost in image_costs):
            raise ValueError('Every row needs a nonnegative image-attention cost')
        self.image_costs = image_costs
        self.vision_weight = vision_weight
        self.audit_dir = audit_dir

    def __iter__(self):
        batches = self._global_batches()
        local_batches = [
            balanced_assignment(batch, self.lengths, self.image_costs, self.sampler.num_replicas,
                                self.vision_weight)[self.sampler.rank] for batch in batches
        ]
        if self.audit_dir is not None:
            self.audit_dir.mkdir(parents=True, exist_ok=True)
            target = self.audit_dir / f'image-cost-schedule.epoch{self.sampler.epoch}.rank{self.sampler.rank}.json'
            audit = dict(
                epoch=self.sampler.epoch,
                seed=self.sampler.seed,
                rank=self.sampler.rank,
                world_size=self.sampler.num_replicas,
                token_budget=self.token_budget,
                vision_weight=self.vision_weight,
                original_global_batches=batches,
                local_batches=local_batches)
            content = json.dumps(audit)
            if target.exists():
                assert target.read_text() == content, 'Scheduling must be deterministic within an epoch'
            else:
                target.write_text(content)
        for local in local_batches:
            assert len(local) * max(self.lengths[index] for index in local) <= self.token_budget
            yield local
