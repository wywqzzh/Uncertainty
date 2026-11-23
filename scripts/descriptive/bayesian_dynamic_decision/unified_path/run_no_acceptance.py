"""Fit and analyze both subjects with mean-entropy choice and two-term STOP."""

import argparse
from concurrent.futures import ThreadPoolExecutor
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
import numpy as np
import pandas as pd

from scripts.descriptive.bayesian_dynamic_decision.unified_path.common import (
    GROUPS, OUTPUT, checkpoint_path,
)

METRICS = ('fixation_top1', 'stop_top1', 'terminal_stop_top1', 'choice_top1')


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def protected_results(output):
    """Protect other retained results without depending on old experiment manifests."""
    folders = [ROOT/'data/bayesian_dynamic_decision', ROOT/'data/paper', ROOT/'figures',
        ROOT/'exploration/bayesian_dynamic_decision_race_joint',
        ROOT/'exploration/bayesian_dynamic_decision_acceptance_gain_choice/mean_entropy',
        OUTPUT, ROOT/'exploration/bayesian_dynamic_decision_raw_posterior']
    output = output.resolve()
    return {str(path.relative_to(ROOT)):file_hash(path) for folder in folders
            for path in folder.rglob('*') if path.is_file() and not path.resolve().is_relative_to(output)}


def summarize_results(output):
    """Summarize saved validation results; no fitting, simulation or TEST access."""
    summaries, conditions = [], []
    for group in GROUPS:
        path = checkpoint_path(output, group, True)
        record = joblib.load(path)
        counts = pd.read_csv(path.parent/'validation/simulation_counts.csv')
        summaries.append(dict(group=group, parameters=record['parameter_count'],
            epochs=record['epochs'], best_epoch=record['best_epoch'],
            **record['validation']['mean'],
            **{key:float(counts[key].mean()) for key in
               ('wasserstein', 'total_variation', 'truncation_fraction')}))
        for dataset, metrics in record['validation']['conditions'].items():
            conditions.append(dict(group=group, dataset=dataset,
                                   **{key:metrics[key] for key in METRICS}))
    folder = output/'summary'
    folder.mkdir(exist_ok=True)
    pd.DataFrame(summaries).to_csv(folder/'validation.csv', index=False)
    table = pd.DataFrame(conditions)
    table.to_csv(folder/'conditions.csv', index=False)
    from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.plot import plt, save, style
    figure, axes = plt.subplots(2, 4, figsize=(13, 7), layout='constrained')
    titles = ('Fixation', 'Overall STOP', 'Terminal STOP', 'Choice')
    labels = ('No mask', '1', '.25', '.125', '.0625')
    for row, group in enumerate(GROUPS):
        values = table.loc[table.group == group]
        for column, (key, title) in enumerate(zip(METRICS, titles)):
            axis = axes[row, column]
            heights = values[key].to_numpy()*100
            axis.bar(labels, heights, color='#3686a0')
            for x, height in enumerate(heights):
                axis.text(x, height+1.2, f'{height:.1f}', ha='center', fontsize=8)
            axis.set(ylim=(0, 105), title=title if row == 0 else '',
                     xlabel='Condition', ylabel=('Xixi' if row == 0 else 'Yaya')+' accuracy (%)' if column == 0 else '')
    style(axes)
    save(figure, folder/'1_validation_accuracy.png')
    return summaries


def run(args):
    if args.report_only:
        summarize_results(args.output)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    batch = args.output/'batch'
    batch.mkdir(exist_ok=True)
    scripts = Path(__file__).parent
    protected = protected_results(args.output)
    report = dict(stage='fitting', pid=os.getpid(), started=time.time(),
                  max_epochs=args.max_epochs, test_evaluated=False, jobs={})
    lock = Lock()

    def mark(group, stage, **details):
        with lock:
            report['jobs'].setdefault(group, {}).update(stage=stage, **details)
            report['updated'] = time.time()
            write_json(batch/'status.json', report)

    def command(script, arguments, group, stage):
        log = batch/f'{group}_{stage}.log'
        with log.open('a') as stream:
            process = subprocess.Popen([sys.executable, '-u', str(scripts/script), *arguments],
                                       cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            mark(group, stage, pid=process.pid, log=str(log))
            while process.poll() is None:
                time.sleep(5)
        if process.returncode:
            raise RuntimeError(f'{group} {stage} failed; see {log}')

    def subject(group):
        path = checkpoint_path(args.output, group, True)
        arguments = ['--group', group, '--output', str(args.output), '--device', args.device]
        complete = path.exists() and joblib.load(path)['epochs'] >= args.max_epochs
        if not complete:
            fit_args = [*arguments, '--max-epochs', str(args.max_epochs), '--patience', str(args.max_epochs)]
            if (path.parent/'training_state.pt').exists():
                fit_args.append('--resume')
            command('fit.py', fit_args, group, 'fit')
        command('analyze.py', [*arguments, '--checkpoint', str(path)], group, 'analysis')
        command('mechanism.py', ['--checkpoint', str(path)], group, 'mechanism')
        mark(group, 'complete')

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(subject, GROUPS))
        report['summary'] = summarize_results(args.output)
        changed = [name for name, digest in protected.items()
                   if not (ROOT/name).is_file() or file_hash(ROOT/name) != digest]
        assert not changed, changed
        report.update(stage='complete', protected_files=len(protected), ended=time.time())
    except Exception as error:
        report.update(stage='failed', error=str(error), ended=time.time())
        raise
    finally:
        write_json(batch/'status.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--max-epochs', type=int, default=1000)
    parser.add_argument('--report-only', action='store_true')
    run(parser.parse_args())
