"""Three normalized choice models with STOP: four-mask joint and separate No mask fits.

Each job starts fresh and selects an epoch using validation only. Mask groups share near/far parameters and learn condition-specific gamma.
--run-all uses at most three GPU processes.
"""

import argparse
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from uncertainty.config import settings
from uncertainty.experiments.registry import output_root
from uncertainty.experiments.standard import initial_record

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
import torch

from analysis.comparison.standard import analyze, information_criteria, report, write_json
from uncertainty.data.datasets import SUBJECTS as GROUPS
from uncertainty.evaluation.standard import evaluate_experiment
from uncertainty.experiments.registry import VARIANTS
from uncertainty.models.factory import build_model_from_config
from uncertainty.experiments.jobs import completed_fit, jobs as registered_jobs
from uncertainty.experiments.registry import ensure_writable_destination
from uncertainty.paths import ROOT
from uncertainty.training.trainer import fit


def run_dir(args):
    return args.output / args.monkey / args.partition / args.variant


def run_all(args):
    jobs = [(m, p, v) for p in ('mask', 'no_mask') for m in GROUPS for v in VARIANTS]
    status = dict(
        stage='running',
        pid=os.getpid(),
        max_epochs=args.max_epochs,
        parallel=args.parallel,
        stop_enabled=True,
        normalize_values=True,
        observation='standard',
        jobs={'/'.join(j): dict(stage='queued') for j in jobs},
    )
    lock = threading.Lock()

    def update(job, **values):
        with lock:
            status['jobs']['/'.join(job)].update(values)
            status['updated_unix'] = time.time()
            write_json(args.output / 'status.json', status)

    def execute(job):
        monkey, partition, variant = job
        folder = args.output / monkey / partition / variant
        folder.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            '-u',
            '-m',
            'analysis.comparison.standard_pipeline',
            '--monkey',
            monkey,
            '--partition',
            partition,
            '--variant',
            variant,
            '--output',
            str(args.output),
            '--device',
            args.device,
            '--max-epochs',
            str(args.max_epochs),
        ]
        spec = next(registered_jobs(4 + VARIANTS.index(variant), monkey, partition))
        if completed_fit(spec, folder / 'fit.joblib', args.max_epochs):
            command += ['--analyze-only']
        elif (folder / 'training_state.pt').exists():
            command += ['--resume']
        with (folder / 'run.log').open('a') as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            update(job, stage='running', pid=process.pid, started_unix=time.time())
            code = process.wait()
        update(job, stage='complete' if code == 0 else 'failed', exit_code=code, ended_unix=time.time())
        return code

    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        codes = list(pool.map(execute, jobs))
    status['stage'] = 'reporting' if not any(codes) else 'failed'
    write_json(args.output / 'status.json', status)
    report(args.output)
    if any(codes):
        raise RuntimeError('Some fits failed; inspect status.json and the corresponding run.log.')
    if args.partition in ('mask', 'no_mask'):
        subprocess.run(
            [sys.executable, '-m', 'analysis.parameters.standard', '--root', str(args.output)],
            cwd=ROOT,
            check=True,
        )
    status['stage'] = 'complete'
    write_json(args.output / 'status.json', status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--monkey', choices=GROUPS, default='xixi')
    parser.add_argument('--partition', choices=('mask', 'no_mask'), default='mask')
    parser.add_argument('--variant', choices=VARIANTS, default='path_entropy')
    parser.add_argument('--output', type=Path, default=output_root(4))
    parser.add_argument('--device', default='cuda')
    parser.add_argument(
        '--max-epochs', type=int, default=settings('training/confirmation')['max_epochs']
    )
    parser.add_argument('--parallel', type=int, choices=(1, 2, 3), default=3)
    parser.add_argument('--run-all', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--analyze-only', action='store_true')
    parser.add_argument('--report-only', action='store_true')
    parser.add_argument(
        '--information-criteria-only',
        action='store_true',
        help='Replay TRAIN at saved best checkpoints; descriptive AIC/BIC only, no fitting or TEST.',
    )
    args = parser.parse_args()
    if not args.smoke_test:
        ensure_writable_destination(args.output)
    torch.set_num_threads(1)
    if args.max_epochs < 1:
        parser.error('--max-epochs must be positive')
    if args.information_criteria_only:
        if args.run_all or args.resume or args.smoke_test or args.analyze_only or args.report_only:
            parser.error('--information-criteria-only cannot be combined with other operation flags')
        information_criteria(args.output, args.device)
    elif args.report_only:
        report(args.output)
    elif args.run_all:
        if args.smoke_test or args.resume or args.analyze_only:
            parser.error('--run-all manages continuation itself; do not combine operation flags')
        run_all(args)
    else:
        folder = run_dir(args)
        args.group, args.forgetting = GROUPS[args.monkey], True
        args.patience, args.validation_interval = (
            args.max_epochs + 1,
            settings('training/confirmation')['validation_interval'],
        )
        if not args.analyze_only:
            fit(
                args,
                create_record=partial(initial_record, partition=args.partition, variant=args.variant),
                model_factory=build_model_from_config,
                evaluator=evaluate_experiment,
                destination=folder / 'fit.joblib',
            )
        if not args.smoke_test:
            spec = next(registered_jobs(4 + VARIANTS.index(args.variant), args.monkey, args.partition))
            if not completed_fit(spec, folder / 'fit.joblib', args.max_epochs):
                raise RuntimeError("Fit incomplete. Resume before analysis.")
            analyze(folder, args.device)


if __name__ == '__main__':
    main()
