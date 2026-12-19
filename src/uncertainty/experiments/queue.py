"""Queue at most three CUDA fits at once. Completed runs are skipped."""

import subprocess
import sys
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import joblib

from uncertainty.config import settings
from uncertainty.experiments.registry import PAIRED, SEED, output_root, paired_run_dir

from .integrity import check_paired, require_fingerprints
from .registry import ensure_writable_destination


def run_one(job, args):
    method, monkey, group, choice = job
    folder = paired_run_dir(args.output, *job, args.unit_weights)
    ensure_writable_destination(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tag = '/'.join(job)
    path = folder / 'fit.joblib'
    if path.exists():
        result = joblib.load(path)
        require_fingerprints(result)
        check_paired(
            result,
            monkey,
            group,
            method,
            choice,
            1,
            args.seed,
            args.epochs,
            check_data=True,
        )
        print('Complete', tag, flush=True)
        return
    cmd = [
        sys.executable,
        '-u',
        '-m',
        'uncertainty.training.paired',
        '--method',
        method,
        '--monkey',
        monkey,
        '--group',
        group,
        '--output',
        str(args.output),
        '--device',
        'cuda',
        '--seed',
        str(args.seed),
        '--epochs',
        str(args.epochs),
    ]
    if (folder / 'progress.pt').exists():
        cmd.append('--resume')
    with (folder / 'training.log').open('a') as log:
        print('Starting', tag, flush=True)
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    if not path.exists():
        raise RuntimeError(f'No completed fit for {tag}, check STOP and training.log')
    print('Finished', tag, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--epochs', type=int, default=settings("training/paired")["max_epochs"])
    parser.add_argument('--model-id', type=int, choices=tuple(PAIRED), required=True)
    args = parser.parse_args()
    spec = PAIRED[args.model_id]
    args.unit_weights = True
    args.output = args.output or output_root(args.model_id)
    order = [
        ('xixi', 'low'),
        ('yaya', 'no_mask'),
        ('yaya', 'low'),
        ('xixi', 'c1'),
        ('yaya', 'c1'),
        ('xixi', 'no_mask'),
    ]
    jobs = [(spec.update, a, g, spec.choice) for a, g in order]
    errors = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = {pool.submit(run_one, j, args): j for j in jobs}
        for task in as_completed(pending):
            if task.exception():
                errors.append(pending[task])
                print('Failed', pending[task], task.exception(), flush=True)
    if errors:
        raise SystemExit(f'Check training.log for {errors}')


if __name__ == '__main__':
    main()
