"""Queue at most three CUDA fits at once. Completed runs are skipped."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import sys

import joblib

from scripts.descriptive.paired_updates.fit import (
    CHOICES,
    METHODS,
    OUTPUT,
    UNIT_OUTPUT,
    EXPECTED_OUTPUT,
    SEED,
    fit_dir,
)


def run_one(job, args):
    method, monkey, group, choice = job
    folder = fit_dir(args.output, *job)
    folder.mkdir(parents=True, exist_ok=True)
    tag = '/'.join(job)
    path = folder / 'fit.joblib'
    if path.exists():
        result = joblib.load(path)
        assert result['epochs'] == args.epochs and result['init_seed'] == args.seed
        assert result['schema_version'] == 'paired-belief-updates-v1'
        assert result['method'] == method
        assert result['config']['model'].get('choice_scope', 'path') == choice
        for key in ('terminal_weight', 'choice_weight'):
            assert result['config']['training'][key] == (1 if args.unit_weights else 2)
        print('Complete', tag, flush=True)
        return
    cmd = [
        sys.executable,
        '-u',
        '-m',
        'scripts.descriptive.paired_updates.fit',
        '--method',
        method,
        '--choice',
        choice,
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
    if args.unit_weights:
        cmd.append('--unit-weights')
    if (folder / 'progress.pt').exists():
        cmd.append('--resume')
    with (folder / 'training.log').open('a') as log:
        print('Starting', tag, flush=True)
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    print('Finished', tag, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--epochs', type=int, default=1000)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--sampled-choices', action='store_true', help='Fit only K=8 depth and node choices')
    mode.add_argument(
        '--unit-weights', action='store_true', help='Fit all three K=8 choices with unit weights'
    )
    mode.add_argument(
        '--expected-unit', action='store_true', help='Fit all three expected choices with unit weights'
    )
    args = parser.parse_args()
    if args.expected_unit:
        args.unit_weights = True
        args.output = args.output or EXPECTED_OUTPUT
    args.output = args.output or (UNIT_OUTPUT if args.unit_weights else OUTPUT)
    order = [
        ('xixi', 'low'),
        ('yaya', 'no_mask'),
        ('yaya', 'low'),
        ('xixi', 'c1'),
        ('yaya', 'c1'),
        ('xixi', 'no_mask'),
    ]
    if args.unit_weights:
        order[1], order[2] = order[2], order[1]
        method = 'expected' if args.expected_unit else 'sampled'
        jobs = [(method, a, g, choice) for a, g in order for choice in CHOICES]
    elif args.sampled_choices:
        order[1], order[2] = order[2], order[1]
        jobs = [('sampled', a, g, choice) for a, g in order for choice in ('depth', 'node')]
    else:
        jobs = [(m, a, g, 'path') for a, g in order for m in METHODS]
        jobs[1], jobs[2] = jobs[2], jobs[1]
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
