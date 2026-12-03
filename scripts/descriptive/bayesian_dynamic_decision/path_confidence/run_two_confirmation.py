"""Posterior choice, bias plus two certainty STOP terms; mask/No mask separate."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock
import time

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]

import joblib
import pandas as pd
import torch

from uncertainty.bayesian_dynamic_decision.checkpoint import build_model_from_config, path_confidence_schema
from scripts.descriptive.bayesian_dynamic_decision.unified_path.common import baseline_record
from scripts.descriptive.bayesian_dynamic_decision.race.joint.fit import fit
from scripts.descriptive.bayesian_dynamic_decision.path_confidence.common import evaluate_conditions
from scripts.descriptive.bayesian_dynamic_decision.path_confidence.analyze import analyze
from scripts.descriptive.bayesian_dynamic_decision.path_confidence.report import write_json

OUTPUT = ROOT/'exploration/bayesian_dynamic_decision_posterior_two_confirmation'
GROUPS = {'xixi': 'xixi_bhv', 'yaya': 'yaya_mvb'}


def initial_record(group, forgetting=True, *, partition):
    if partition not in ('mask', 'no_mask'):
        raise ValueError('Expected mask or no_mask partition.')
    record = baseline_record(group, forgetting)
    config = record['config']
    joint = config['model']['joint_contrast']
    pairs = [(d, c) for d, c in zip(joint['datasets'], joint['contrasts'])
             if (c == 'reference') == (partition == 'no_mask')]
    joint.update(datasets=[d for d, _ in pairs], contrasts=[c for _, c in pairs])
    record['split'] = {d: record['split'][d] for d, _ in pairs}
    config['model'].update(kind='path_confidence', path_confidence=dict(
        mechanism='posterior_confirmation', include_confidence=False))
    config['training']['gamma_lambda'] = 0.
    record.update(schema_version=path_confidence_schema(config), partition=partition,
        variant='posterior_two_confirmation', reference_train_subsample=False,
        experiment_label='Posterior choice; bias + policy-node + max-path certainty STOP')
    sources = [Path(__file__), ROOT/'src/uncertainty/bayesian_dynamic_decision/path_confidence.py',
               ROOT/'src/uncertainty/bayesian_dynamic_decision/checkpoint.py',
               ROOT/'scripts/descriptive/bayesian_dynamic_decision/race/joint/fit.py']
    record['source_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    return record


def summarize(root):
    rows, means, simulations = [], [], []
    for path in sorted(root.glob('*/*/fit.joblib')):
        monkey, partition = path.relative_to(root).parts[:2]
        record = joblib.load(path)
        base = dict(monkey=monkey, partition=partition, epochs=record['epochs'],
                    best_epoch=record['best_epoch'], parameters=record['parameter_count'])
        means.append(dict(**base, **record['validation']['mean']))
        for dataset, metrics in record['validation']['conditions'].items():
            keys = record['validation']['mean']
            rows.append(dict(**base, dataset=dataset,
                contrast=dataset.split('-c')[1].split('_')[0] if '-c' in dataset else 'No mask',
                choice_top2=metrics['choice_top2'], **{k: metrics[k] for k in keys}))
        sim = path.parent/'validation/simulation_counts.csv'
        if sim.exists():
            simulations.append(pd.read_csv(sim).assign(monkey=monkey, partition=partition))
    summary = root/'summary'
    summary.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(summary/'validation_conditions.csv', index=False)
    if rows:
        table[['monkey', 'dataset', 'contrast', 'choice_top1', 'choice_top2']].to_csv(
            summary/'choice_by_condition.csv', index=False)
    pd.DataFrame(means).to_csv(summary/'validation_groups.csv', index=False)
    if simulations:
        pd.concat(simulations, ignore_index=True).to_csv(summary/'simulation_counts.csv', index=False)


def run_all(args):
    args.output.mkdir(parents=True, exist_ok=True)
    run_lock = (args.output/'run.lock').open('w')
    fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    jobs = [('yaya', 'no_mask'), ('xixi', 'mask'), ('yaya', 'mask'), ('xixi', 'no_mask')]
    status = dict(stage='running', max_epochs=args.max_epochs, parallel=args.parallel,
                  test_evaluated=False, jobs={f'{m}/{p}': dict(stage='queued') for m, p in jobs})
    lock = Lock()

    def update(key, **values):
        with lock:
            status['jobs'][key].update(values)
            write_json(args.output/'status.json', status)

    def execute(job):
        monkey, partition = job
        key = f'{monkey}/{partition}'
        folder = args.output/key
        folder.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, '-u', str(Path(__file__)), '--monkey', monkey, '--partition', partition,
                   '--output', str(args.output), '--device', args.device, '--max-epochs', str(args.max_epochs)]
        complete = (folder/'fit.joblib').exists() and joblib.load(folder/'fit.joblib')['epochs'] >= args.max_epochs
        if complete:
            command.append('--analyze-only')
        elif (folder/'training_state.pt').exists():
            command.append('--resume')
        with (folder/'run.log').open('a') as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            update(key, stage='running', pid=process.pid, started=time.time())
            code = process.wait()
        update(key, stage='complete' if code == 0 else 'failed', exit_code=code, ended=time.time())
        return code

    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        codes = list(pool.map(execute, jobs))
    summarize(args.output)
    status['stage'] = 'failed' if any(codes) else 'complete'
    write_json(args.output/'status.json', status)
    if any(codes):
        raise RuntimeError('A job failed; see its run.log.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--monkey', choices=GROUPS, default='xixi')
    parser.add_argument('--partition', choices=('mask', 'no_mask'), default='mask')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--max-epochs', type=int, default=500)
    parser.add_argument('--parallel', type=int, choices=(1, 2, 3), default=3)
    for flag in ('run-all', 'resume', 'smoke-test', 'analyze-only', 'report-only'):
        parser.add_argument('--'+flag, action='store_true')
    args = parser.parse_args()
    for old in ('bayesian_dynamic_decision_choice_confirmation_standard',):
        if args.output.resolve().is_relative_to((ROOT/'exploration'/old).resolve()):
            parser.error('New STOP fits require a separate output directory.')
    torch.set_num_threads(1)
    if args.report_only:
        summarize(args.output)
    elif args.run_all:
        if args.resume or args.smoke_test or args.analyze_only:
            parser.error('--run-all manages its own resume and analysis')
        run_all(args)
    else:
        args.group, args.forgetting = GROUPS[args.monkey], True
        args.patience, args.validation_interval = args.max_epochs+1, 5
        path = args.output/args.monkey/args.partition/'fit.joblib'
        if not args.analyze_only:
            if args.resume:
                saved = torch.load(path.parent/'training_state.pt', map_location='cpu', weights_only=False)['result']
                expected = initial_record(args.group, partition=args.partition)
                assert saved['schema_version'] == expected['schema_version'] and saved['split'] == expected['split']
            fit(args, create_record=partial(initial_record, partition=args.partition),
                model_factory=build_model_from_config, evaluator=evaluate_conditions, destination=path)
        if not args.smoke_test:
            analyze(argparse.Namespace(checkpoint=path, group=args.group, device=args.device))


if __name__ == '__main__':
    main()
