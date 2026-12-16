# Copyright (c) ModelScope Contributors. All rights reserved.
"""Record exact Swift lengths, refusing silent replacement of invalid examples."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from torch.utils.data import DataLoader, Dataset

from swift.fsdpturbo.pipeline import FSDPTurboSft


class EncodedLengthRows(Dataset):

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        try:
            row = self.dataset.encode_func(self.dataset.dataset[index], return_length=True)
            grid = row.get('image_grid_thw')
            return dict(
                index=index,
                length=len(row['input_ids']),
                supervised=sum(x != -100 for x in row['labels'][1:]),
                image_grid_thw=grid.tolist() if grid is not None else [])
        except Exception as error:
            return dict(index=index, error=type(error).__name__, message=str(error)[:500])


def main():
    output = Path(sys.argv[1])
    if output.exists():
        raise FileExistsError(output)
    pipeline = FSDPTurboSft(sys.argv[2:])
    assert pipeline.args.training_args.device.type == 'cpu'
    dataset, validation = pipeline._prepare_dataset()
    assert validation is None
    workers = int(os.environ.get('LENGTH_WORKERS', '16'))
    options = dict(batch_size=None, num_workers=workers)
    if workers:
        options.update(multiprocessing_context='fork', prefetch_factor=2)
    records, errors = [], []
    begin = time.monotonic()
    for index, row in enumerate(DataLoader(EncodedLengthRows(dataset), **options)):
        (errors if 'error' in row else records).append(row)
        if (index + 1) % 1000 == 0:
            print(json.dumps(dict(encoded=index + 1, errors=len(errors), seconds=time.monotonic() - begin)), flush=True)
    source = Path(pipeline.args.dataset[0])
    with source.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    result = dict(
        dataset=str(source),
        dataset_sha256=digest,
        max_length=pipeline.args.max_length,
        truncation_strategy=pipeline.args.truncation_strategy,
        data_seed=pipeline.args.data_seed,
        max_pixels=os.environ.get('MAX_PIXELS'),
        fingerprint=getattr(dataset.dataset, '_fingerprint', None),
        model=pipeline.args.model,
        strict_source_encoding=True,
        workers=workers,
        rows=records,
        errors=errors)
    output.parent.mkdir(parents=True, exist_ok=True)
    target = output.with_suffix('.errors.json') if errors else output
    temporary = target.with_suffix(f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(result, indent=2), encoding='utf-8')
    temporary.replace(target)
    print(
        json.dumps(dict(output=str(target), rows=len(records), errors=len(errors), seconds=time.monotonic() - begin)),
        flush=True)
    if errors:
        raise ValueError(f'Failed to encode {len(errors)} examples. Inspect {target}.')


if __name__ == '__main__':
    main()
