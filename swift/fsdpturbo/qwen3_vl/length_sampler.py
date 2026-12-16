# Copyright (c) ModelScope Contributors. All rights reserved.
"""Validate encoded data and schedule a fixed token budget on each rank."""
import hashlib
import json
import os
from pathlib import Path
from torch.utils.data import DataLoader


class CheckedLengthsDataset:
    """Refuse a cached length receipt whose actual encoding has changed."""

    def __init__(self, dataset, lengths):
        self.dataset, self.lengths = dataset, lengths

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        # A benchmark must never silently substitute another row on an encoding
        # error, even if both rows happen to have the same token length.
        row = self.dataset.encode_func(self.dataset.dataset[index], return_length=True)
        assert len(row['input_ids']) == self.lengths[index], (index, len(row['input_ids']), self.lengths[index])
        return row


def bucket_loader(loader, args, profile):
    """Preserve loader settings and validate the offline encoding receipt."""
    from .image_cost_sampler import ImageCostBatchSampler
    from .token_budget_sampler import EpochAwareLoader
    from .vwi_balance import VisionBudgetBatchSampler

    receipt = json.loads(Path(args.qwen3_vl_length_file).read_text(encoding='utf-8'))
    source = Path(args.dataset[0])
    with source.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    rows = receipt['rows']
    expected = dict(
        dataset_sha256=digest,
        max_length=args.max_length,
        data_seed=args.data_seed,
        max_pixels=os.environ.get('MAX_PIXELS'),
        model=args.model,
        truncation_strategy=args.truncation_strategy,
        fingerprint=getattr(loader.dataset.dataset, '_fingerprint', None))
    mismatches = [key for key, value in expected.items() if receipt.get(key) != value]
    if mismatches or receipt.get('errors') or [row['index'] for row in rows] != list(range(len(loader.dataset))):
        raise ValueError(f'Invalid length cache. Regenerate --qwen3_vl_length_file. Changed fields: {mismatches}')
    if args.gradient_accumulation_steps != 1 or loader.drop_last:
        raise ValueError('Token-budget sampling requires GAS=1 and dataloader_drop_last=false.')
    lengths = [row['length'] for row in rows]
    image_costs = [sum(t * (h * w)**2 for t, h, w in row['image_grid_thw']) for row in rows]
    sampler_cls = ImageCostBatchSampler
    extra = {}
    if profile.patch_budget is not None:
        sampler_cls = VisionBudgetBatchSampler
        extra = dict(
            label_counts=[row['supervised'] for row in rows],
            ce_chunk_size=768,
            patch_budget=profile.patch_budget,
            patch_counts=[sum(t * h * w for t, h, w in row['image_grid_thw']) for row in rows])
    sampler = sampler_cls(
        loader.sampler,
        lengths,
        loader.batch_size,
        profile.token_budget,
        image_costs,
        1.0,
        audit_dir=Path(args.output_dir),
        **extra)
    options = dict(
        dataset=CheckedLengthsDataset(loader.dataset, lengths),
        batch_sampler=sampler,
        num_workers=loader.num_workers,
        collate_fn=loader.collate_fn,
        pin_memory=loader.pin_memory,
        timeout=loader.timeout,
        worker_init_fn=loader.worker_init_fn,
        generator=loader.generator,
        persistent_workers=loader.persistent_workers)
    if loader.num_workers > 0:
        options.update(prefetch_factor=loader.prefetch_factor, multiprocessing_context=loader.multiprocessing_context)
    return EpochAwareLoader(DataLoader(**options), loader.sampler)
