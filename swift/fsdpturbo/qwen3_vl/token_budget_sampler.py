# Copyright (c) ModelScope Contributors. All rights reserved.
"""Token-budget batches with full epoch coverage, identical rank sizes."""
import torch


class TokenBudgetBatchSampler:

    def __init__(self, sampler, lengths, maximum_batch_size, token_budget):
        self.sampler = sampler
        self.lengths = lengths
        self.maximum_batch_size = maximum_batch_size
        self.token_budget = token_budget
        if not lengths or len(lengths) != len(sampler.dataset) or min(lengths) <= 0:
            raise ValueError('Expected one positive token length per example.')
        if max(lengths) > token_budget:
            raise ValueError(f'Longest example ({max(lengths)}) exceeds the per-rank token budget ({token_budget}).')
        assert maximum_batch_size > 0 and not sampler.drop_last
        self._epoch = None
        self._batches = None

    def _global_batches(self):
        if self._epoch == self.sampler.epoch:
            return self._batches
        sampler = self.sampler
        generator = torch.Generator().manual_seed(sampler.seed + sampler.epoch)
        indices = (
            torch.randperm(len(sampler.dataset), generator=generator).tolist() if sampler.shuffle else list(
                range(len(sampler.dataset))))
        padding = sampler.total_size - len(indices)
        indices += (indices * ((padding + len(indices) - 1) // len(indices)))[:padding]
        indices.sort(key=lambda index: self.lengths[index], reverse=True)
        batches, begin = [], 0
        while begin < len(indices):
            size = min(self.maximum_batch_size, self.token_budget // self.lengths[indices[begin]])
            end = min(begin + size * sampler.num_replicas, len(indices))
            batch = indices[begin:end]
            assert len(batch) % sampler.num_replicas == 0
            batches.append(batch)
            begin = end
        if sampler.shuffle:
            batches = [batches[i] for i in torch.randperm(len(batches), generator=generator).tolist()]
        self._epoch, self._batches = sampler.epoch, batches
        return batches

    def __iter__(self):
        for batch in self._global_batches():
            local = batch[self.sampler.rank::self.sampler.num_replicas]
            assert local and len(local) * max(self.lengths[i] for i in local) <= self.token_budget
            yield local

    def __len__(self):
        return len(self._global_batches())


class EpochAwareLoader:
    """Expose the original sampler so the unmodified trainer advances its epoch."""

    def __init__(self, loader, sampler):
        self.loader, self.sampler = loader, sampler

    def __iter__(self):
        return iter(self.loader)

    def __len__(self):
        return len(self.loader)

    def __getattr__(self, name):
        return getattr(self.loader, name)
