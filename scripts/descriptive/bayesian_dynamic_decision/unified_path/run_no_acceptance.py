"""Fit both subjects without acceptance, then analyze paired validation behavior."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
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
    OUTPUT, checkpoint_path, initial_record, result_root,
)

GROUPS = ('xixi_bhv', 'yaya_mvb')
METRICS = ('fixation_top1', 'stop_top1', 'terminal_stop_top1', 'choice_top1',
           'selection_score', 'fixation_nll_mean', 'stopping_time_nll_mean', 'choice_nll_mean')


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


def comparison(output):
    summaries, conditions = [], []
    for group in GROUPS:
        for name, path in (
            ('with_acceptance', checkpoint_path(result_root(group), group, True)),
            ('without_acceptance', checkpoint_path(output, group, True)),
        ):
            record = joblib.load(path)
            rows = pd.read_csv(path.parent/'validation/simulation_counts.csv')
            summary = dict(group=group, model=name, parameters=record['parameter_count'],
                epochs=record['epochs'], best_epoch=record['best_epoch'],
                **record['validation']['mean'])
            for key in ('wasserstein', 'total_variation', 'truncation_fraction'):
                if key in rows:
                    summary[key] = float(rows[key].mean())
            summaries.append(summary)
            for dataset, metrics in record['validation']['conditions'].items():
                conditions.append(dict(group=group, model=name, dataset=dataset,
                    **{key:metrics[key] for key in METRICS}))
            if name == 'without_acceptance':
                limited = [row for row in record['history'] if row['epoch'] <= 500 and 'validation' in row]
                best = min(limited, key=lambda row: row['validation']['selection_score'])
                summaries.append(dict(group=group, model='without_acceptance_first_500', parameters=629,
                    epochs=500, best_epoch=best['epoch'], **best['validation']))
    folder = output/'summary'
    folder.mkdir(exist_ok=True)
    pd.DataFrame(summaries).to_csv(folder/'comparison.csv', index=False)
    table = pd.DataFrame(conditions)
    table.to_csv(folder/'conditions.csv', index=False)
    from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.plot import plt, save, style
    figure, axes = plt.subplots(2, 4, figsize=(17, 8), layout='constrained')
    titles = ('Fixation top1', 'Overall STOP top1', 'Terminal STOP top1', 'Choice top1')
    for row, group in enumerate(GROUPS):
        for column, (key, title) in enumerate(zip(METRICS[:4], titles)):
            axis = axes[row, column]
            for model, label, color, line in (
                ('with_acceptance', 'With acceptance', '#d55e00', '--'),
                ('without_acceptance', 'Without acceptance', '#0072b2', '-'),
            ):
                part = table.loc[(table.group == group) & (table.model == model)]
                axis.plot(np.arange(5), part[key], color=color, ls=line, marker='o', label=label)
            axis.set(title=title, xlabel='Condition', ylabel=('Xixi' if row == 0 else 'Yaya')+'\nAccuracy')
            axis.set_xticks(np.arange(5), ['No mask', '1', '.25', '.125', '.0625'], rotation=25)
    axes[0, 0].legend(frameon=False, fontsize=8, loc='best')
    style(axes, probability=True)
    save(figure, folder/'1_validation_comparison.png')
    return summaries


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    batch = args.output/'batch'
    batch.mkdir(exist_ok=True)
    scripts = Path(__file__).parent
    manifest_path = batch/'protected_results.json'
    if not manifest_path.exists():
        folders = [ROOT/'data/bayesian_dynamic_decision', ROOT/'figures',
            ROOT/'exploration/bayesian_dynamic_decision_race_joint',
            ROOT/'exploration/bayesian_dynamic_decision_acceptance_gain_choice']
        folders += [checkpoint_path(result_root(group), group, True).parent for group in GROUPS]
        protected = {str(path.relative_to(ROOT)):file_hash(path) for folder in folders
                     for path in folder.rglob('*') if path.is_file()}
        write_json(manifest_path, protected)
    report = dict(stage='fitting', pid=os.getpid(), started=time.time(), max_epochs=args.max_epochs,
                  test_evaluated=False, jobs={group:dict(stage='queued') for group in GROUPS})
    lock = Lock()

    def mark(group, stage, **details):
        with lock:
            report['jobs'][group].update(stage=stage, **details)
            report['updated'] = time.time()
            write_json(batch/'status.json', report)

    def command(script, arguments, log, group, stage):
        with log.open('a', buffering=1) as stream:
            process = subprocess.Popen([sys.executable, '-u', str(scripts/script), *arguments],
                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            mark(group, stage, pid=process.pid)
            last = None
            while process.poll() is None:
                if stage == 'fitting':
                    for line in reversed(log.read_text().splitlines()):
                        if line.startswith('{'):
                            item = json.loads(line)
                            if 'epoch' in item and item['epoch'] != last:
                                last = item['epoch']
                                mark(group, stage, current=item)
                                if last % 50 == 0:
                                    print(json.dumps(dict(stage=stage, **item)), flush=True)
                            break
                time.sleep(5)
        if process.returncode:
            raise RuntimeError(f'{group} {stage} failed; see {log}')

    def subject(group):
        baseline = joblib.load(checkpoint_path(result_root(group), group, True))
        record = initial_record(group, reference_train_size=2088 if group == 'yaya_mvb' else None,
                                use_acceptance=False)
        assert record['split'] == baseline['split']
        assert record['config']['task'] == baseline['config']['task']
        assert record['config']['data'] == baseline['config']['data']
        write_json(batch/f'{group}_split_check.json', dict(identical_to_baseline=True,
            train_trials={name:len(split['train']) for name,split in record['split'].items()},
            reference_train_size=2088, test_evaluated=False))
        path = checkpoint_path(args.output, group, True)
        arguments = ['--group', group, '--output', str(args.output), '--device', args.device]
        if not path.exists():
            command('fit.py', [*arguments, '--no-acceptance', '--max-epochs', str(args.max_epochs),
                    '--patience', str(args.max_epochs)], batch/f'{group}_fit.log', group, 'fitting')
        fitted = joblib.load(path)
        assert fitted['epochs'] == args.max_epochs and fitted['stop_reason'] == 'max_epochs'
        assert fitted['parameter_count'] == 629
        assert fitted['evaluation_stage'] == 'validation_only'
        assert fitted['config']['model']['unified_path']['use_acceptance'] is False
        command('analyze.py', [*arguments, '--checkpoint', str(path)],
                batch/f'{group}_analyze.log', group, 'validation_simulation')
        command('mechanism.py', ['--checkpoint', str(path)],
                batch/f'{group}_mechanism.log', group, 'mechanism_figures')
        mark(group, 'complete', epochs=fitted['epochs'], best_epoch=fitted['best_epoch'],
             validation=fitted['validation']['mean'])

    write_json(batch/'run.json', dict(seed=1234, parameters=629, max_epochs=args.max_epochs,
        patience=args.max_epochs, validation_interval=5, batch_per_condition=128, learning_rate=.001,
        device=args.device, max_parallel=2, model='Mean-entropy choice, bias + policy-node + max-path STOP',
        selection='Equal-condition validation predictive NLL', test_evaluated=False))
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {pool.submit(subject, group):group for group in GROUPS}
            for future in as_completed(futures):
                future.result()
        report['comparison'] = comparison(args.output)
        protected = json.loads(manifest_path.read_text())
        changed = [name for name,digest in protected.items() if not (ROOT/name).is_file() or file_hash(ROOT/name) != digest]
        assert not changed, changed
        report.update(stage='complete', protected_files=len(protected), ended=time.time())
        write_json(batch/'complete.json', report)
    except Exception as error:
        report.update(stage='failed', error=str(error), ended=time.time())
        raise
    finally:
        write_json(batch/'status.json', report)
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT/'no_acceptance')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--max-epochs', type=int, default=1000)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
