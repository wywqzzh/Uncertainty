"""Posterior choice, bias plus two certainty STOP terms; mask/No mask separate."""

import argparse
import fcntl
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from threading import Lock

from uncertainty.config import settings
from uncertainty.experiments.posterior import initial_record
from uncertainty.experiments.registry import ensure_writable_destination, output_root
from uncertainty.experiments.jobs import completed_fit, jobs as registered_jobs

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
import joblib
import pandas as pd
import torch

from analysis.comparison.posterior import write_json
from analysis.simulation.posterior import analyze
from uncertainty.data.datasets import SUBJECTS as GROUPS
from uncertainty.evaluation.posterior import evaluate_conditions
from uncertainty.models.factory import build_model_from_config
from uncertainty.paths import ROOT
from uncertainty.training.trainer import fit


def summarize(root):
    rows, means, simulations = [], [], []
    for path in sorted(root.glob('*/*/fit.joblib')):
        monkey, partition = path.relative_to(root).parts[:2]
        record = joblib.load(path)
        base = dict(
            monkey=monkey,
            partition=partition,
            epochs=record['epochs'],
            best_epoch=record['best_epoch'],
            parameters=record['parameter_count'],
        )
        means.append(dict(**base, **record['validation']['mean']))
        for dataset, metrics in record['validation']['conditions'].items():
            keys = record['validation']['mean']
            rows.append(
                dict(
                    **base,
                    dataset=dataset,
                    contrast=dataset.split('-c')[1].split('_')[0] if '-c' in dataset else 'No mask',
                    choice_top2=metrics['choice_top2'],
                    **{k: metrics[k] for k in keys},
                )
            )
        sim = path.parent / 'validation/simulation_counts.csv'
        if sim.exists():
            simulations.append(pd.read_csv(sim).assign(monkey=monkey, partition=partition))
    summary = root / 'summary'
    summary.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(summary / 'validation_conditions.csv', index=False)
    if rows:
        table[['monkey', 'dataset', 'contrast', 'choice_top1', 'choice_top2']].to_csv(
            summary / 'choice_by_condition.csv', index=False
        )
    pd.DataFrame(means).to_csv(summary / 'validation_groups.csv', index=False)
    if simulations:
        pd.concat(simulations, ignore_index=True).to_csv(summary / 'simulation_counts.csv', index=False)


def run_all(args):
    args.output.mkdir(parents=True, exist_ok=True)
    run_lock = (args.output / 'run.lock').open('w')
    fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    jobs = [('yaya', 'no_mask'), ('xixi', 'mask'), ('yaya', 'mask'), ('xixi', 'no_mask')]
    status = dict(
        stage='running',
        max_epochs=args.max_epochs,
        parallel=args.parallel,
        test_evaluated=False,
        jobs={f'{m}/{p}': dict(stage='queued') for m, p in jobs},
    )
    lock = Lock()

    def update(key, **values):
        with lock:
            status['jobs'][key].update(values)
            write_json(args.output / 'status.json', status)

    def execute(job):
        monkey, partition = job
        key = f'{monkey}/{partition}'
        folder = args.output / key
        folder.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            '-u',
            '-m',
            'analysis.comparison.posterior_pipeline',
            '--monkey',
            monkey,
            '--partition',
            partition,
            '--output',
            str(args.output),
            '--device',
            args.device,
            '--max-epochs',
            str(args.max_epochs),
        ]
        spec = next(registered_jobs(3, monkey, partition))
        if completed_fit(spec, folder / 'fit.joblib', args.max_epochs):
            command.append('--analyze-only')
        elif (folder / 'training_state.pt').exists():
            command.append('--resume')
        with (folder / 'run.log').open('a') as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            update(key, stage='running', pid=process.pid, started=time.time())
            code = process.wait()
        update(key, stage='complete' if code == 0 else 'failed', exit_code=code, ended=time.time())
        return code

    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        codes = list(pool.map(execute, jobs))
    summarize(args.output)
    status['stage'] = 'failed' if any(codes) else 'complete'
    write_json(args.output / 'status.json', status)
    if any(codes):
        raise RuntimeError('A job failed; see its run.log.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--monkey', choices=GROUPS, default='xixi')
    parser.add_argument('--partition', choices=('mask', 'no_mask'), default='mask')
    parser.add_argument('--output', type=Path, default=output_root(3))
    parser.add_argument('--device', default='cuda')
    parser.add_argument(
        '--max-epochs', type=int, default=settings('training/confirmation')['max_epochs']
    )
    parser.add_argument('--parallel', type=int, choices=(1, 2, 3), default=3)
    for flag in ('run-all', 'resume', 'smoke-test', 'analyze-only', 'report-only'):
        parser.add_argument('--' + flag, action='store_true')
    args = parser.parse_args()
    if not args.smoke_test:
        ensure_writable_destination(args.output)
    torch.set_num_threads(1)
    if args.report_only:
        summarize(args.output)
    elif args.run_all:
        if args.resume or args.smoke_test or args.analyze_only:
            parser.error('--run-all manages its own resume and analysis')
        run_all(args)
    else:
        args.group, args.forgetting = GROUPS[args.monkey], True
        args.patience, args.validation_interval = (
            args.max_epochs + 1,
            settings('training/confirmation')['validation_interval'],
        )
        path = args.output / args.monkey / args.partition / 'fit.joblib'
        if not args.analyze_only:
            fit(
                args,
                create_record=partial(initial_record, partition=args.partition),
                model_factory=build_model_from_config,
                evaluator=evaluate_conditions,
                destination=path,
            )
        if not args.smoke_test:
            spec = next(registered_jobs(3, args.monkey, args.partition))
            if not completed_fit(spec, path, args.max_epochs):
                raise RuntimeError("Fit incomplete. Resume before analysis.")
            analyze(argparse.Namespace(checkpoint=path, group=args.group, device=args.device))


if __name__ == '__main__':
    main()
