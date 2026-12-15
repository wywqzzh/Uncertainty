"""One independent optimizer per experiment A data set. A stage never replaces existing fits."""

import argparse
import fcntl
import gc
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import joblib
import numpy as np
import torch

from uncertainty.data.splits import input_hashes
from uncertainty.experiments.integrity import check_paired, require_fingerprints
from uncertainty.training.paired import fit_dataset

from .data import DATA, EPOCHS, SPLITS, manifest, synthetic_data


def verify(root, row):
    folder = root / 'fits' / row['job']
    record = joblib.load(folder / 'fit.joblib')
    require_fingerprints(record)
    model = check_paired(
        record, row['monkey'], row['group'], 'expected', 'depth', 1, int(row['fit_seed']), EPOCHS
    )
    parts, _ = synthetic_data(root, row, record, SPLITS, 'cpu')
    if input_hashes(parts) != record['input_sha256']:
        raise ValueError('Fit inputs differ from the simulated trial data')
    if (
        not (folder / 'last.pt').exists()
        or not np.isfinite([r['train_loss'] for r in record['history']]).all()
    ):
        raise ValueError('Missing final state or nonfinite loss')
    return record, model


def run_one(root, row, device, smoke=False):
    torch.set_num_threads(1)
    job = row['job']
    folder = root / 'fits' / job
    cfg = SimpleNamespace(
        monkey=row['monkey'],
        group=row['group'],
        seed=int(row['fit_seed']),
        method='expected',
        choice='depth',
        unit_weights=True,
        epochs=EPOCHS,
        device=device,
        eager=False,
        smoke_test=smoke,
        resume=(folder / 'progress.pt').exists(),
        reference_kernels=False,
    )
    loader = partial(synthetic_data, root, row)
    if smoke:
        with TemporaryDirectory() as tmp:
            fit_dataset(cfg, Path(tmp), loader)
        return
    if (folder / 'STOP').exists():
        raise RuntimeError(f'{job} STOP requested')
    if not (folder / 'fit.joblib').exists():
        print(f"Start {job}   resume={cfg.resume}", flush=True)
        with (root / 'logs' / f'{job}.jsonl').open('a') as stream, redirect_stdout(stream):
            fit_dataset(cfg, folder, loader)
    if (folder / 'STOP').exists() and not (folder / 'fit.joblib').is_file():
        raise RuntimeError(f'{job} stopped at checkpoint')
    record, _ = verify(root, row)
    val = record['final_validation']
    result = (
        f"{job} best={record['best_epoch']} score={val['score']:.4f} "
        f"gaze={val['fixation_top1']:.3f} choice={val['choice_top1']:.3f} "
        f"end={val['terminal_stop_top1']:.3f} fit_s={record['fit_seconds']:.1f}"
    )
    gc.collect()
    if device == 'cuda':
        torch.cuda.empty_cache()
    return result


def run(args):
    root = args.root
    rows = manifest(root)
    seconds = {
        'xixi_low': 295,
        'yaya_low': 266,
        'yaya_no_mask': 178,
        'yaya_c1': 96,
        'xixi_no_mask': 92,
        'xixi_c1': 58,
    }
    if args.smoke_test:
        return run_one(root, next(row for row in rows if row['group'] == 'low'), args.device, True)
    (root / 'logs').mkdir(exist_ok=True)
    with (root / 'logs' / 'queue.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == 'remaining':
            for row in rows:
                if int(row['repeat']) == 1:
                    verify(root, row)
        selected = [r for r in rows if (int(r['repeat']) == 1) == (args.stage == 'first')]
        selected.sort(key=lambda r: (int(r['repeat']), -seconds[r['monkey'] + '_' + r['group']]))
        start = perf_counter()
        print(f'Stage={args.stage}  workers={args.workers}  jobs={len(selected)}', flush=True)
        with ProcessPoolExecutor(
            args.workers, mp_context=multiprocessing.get_context('spawn')
        ) as pool:
            pending = {pool.submit(run_one, root, r, args.device): r['job'] for r in selected}
            for i, f in enumerate(as_completed(pending), 1):
                try:
                    result = f.result()
                except BaseException:
                    for other in pending:
                        other.cancel()
                    print('Failed:', pending[f], flush=True)
                    raise
                print(
                    f'[{i}/{len(selected)}] {result} elapsed_s={perf_counter()-start:.1f}',
                    flush=True,
                )
        print(f'Finished {args.stage} in {perf_counter()-start:.1f}s', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=DATA)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--stage', choices=['first', 'remaining'], default='first')
    p.add_argument('--workers', type=int, choices=[1, 2, 3], default=3)
    p.add_argument('--smoke-test', action='store_true')
    run(p.parse_args())
