"""Fit both retained DDMs on additional datasets, then audit, evaluate and simulate."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from threading import Lock

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
ROOT = Path(__file__).resolve().parents[5]
SCRIPTS = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from scripts.descriptive.bayesian_dynamic_decision.common import (
    DATASETS, DATASET_PATHS, DATA_DIR, FIGURE_DIR, fit_path, select_trials, simulation_path,
)
from scripts.descriptive.bayesian_dynamic_decision.race.adaptive.fit import DATASET, OUTPUT
from scripts.descriptive.bayesian_dynamic_decision.race.adaptive.analyze import distribution_distances

FORGETTING_OUTPUT = OUTPUT.with_name('bayesian_dynamic_decision_race_forgetting')
BATCH = OUTPUT / 'batch'
VARIANTS = {'F8-8': OUTPUT, 'F8-8-forgetting': FORGETTING_OUTPUT}


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def run_cli(script, arguments, log):
    command = [sys.executable, str(SCRIPTS / script), *arguments]
    with log.open('a', buffering=1) as stream:
        print(shlex.join(command), file=stream, flush=True)
        subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)


def fit_candidate(dataset, variant, device, mark):
    root = VARIANTS[variant]
    destination = fit_path(root / 'history/data', dataset)
    if destination.exists():
        mark(dataset, variant, 'fitted', reused=True)
        return
    log = BATCH / 'logs' / f'{dataset}_{variant}.log'
    initial_root = root / 'initial'
    initial_path = fit_path(initial_root / 'history/data', dataset)
    base = ['--dataset', dataset, '--device', device]
    if not initial_path.exists():
        mark(dataset, variant, 'initial_fit')
        arguments = [*base, '--output', str(initial_root), '--max-epochs', '600']
        if (initial_path.parent / 'training_state.pt').exists():
            arguments.append('--resume')
        elif variant == 'F8-8-forgetting':
            arguments.append('--forgetting')
        run_cli('fit.py', arguments, log)
    initial = joblib.load(initial_path)
    if initial['dataset'] != dataset or initial['experiment'] != variant or 'test' in initial:
        raise ValueError(f'Expected matching validation-only initial checkpoint: {initial_path}')
    mark(dataset, variant, 'continuation_fit', initial_best_epoch=initial['best_epoch'])
    arguments = [*base, '--output', str(root), '--max-epochs', str(initial['best_epoch'] + 1000)]
    if (destination.parent / 'training_state.pt').exists():
        arguments.append('--resume')
    else:
        arguments.extend(['--continue-from', str(initial_path)])
    run_cli('fit.py', arguments, log)
    mark(dataset, variant, 'fitted')


def check_protected():
    manifest = BATCH / 'protected_files.json'
    if not manifest.exists():
        files = {}
        for folder in [DATA_DIR, FIGURE_DIR, OUTPUT, FORGETTING_OUTPUT]:
            for path in sorted(folder.rglob('*')):
                if path.is_file() and BATCH not in path.parents:
                    files[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        write_json(manifest, files)
    files = json.loads(manifest.read_text())
    changed = [name for name, digest in files.items()
               if not (ROOT / name).exists() or hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if changed:
        raise RuntimeError(f'Protected results changed: {changed}')
    return len(files)


def comparison_row(dataset, name, record):
    metrics = record['test']
    train = record['train']
    nll = sum(train[key] for key in ('fixation_nll', 'stop_nll', 'choice_nll'))
    k, n = record['parameter_count'], train['trial_count']
    return dict(dataset=dataset, model=name, parameters=k, best_epoch=record['best_epoch'],
        **{key: metrics[key] for key in ('fixation_top1', 'stop_top1', 'terminal_stop_top1',
                                         'choice_top1', 'selection_score', 'stopping_time_nll_mean')},
        memory_retention=record.get('parameters', {}).get('memory_retention', np.nan),
        train_trials=n, raw_train_nll=nll, aic=2 * k + 2 * nll, bic=k * np.log(n) + 2 * nll,
        criteria_note='Descriptive only: validation-selected regularized checkpoint is not an MLE')


def summarize():
    sources = {'Baseline': DATA_DIR, 'F8-8': OUTPUT / 'history/data',
               'F8-8-forgetting': FORGETTING_OUTPUT / 'history/data'}
    rows, simulations = [], []
    for dataset in DATASETS:
        frame = select_trials(joblib.load(DATASET_PATHS[dataset]), dataset, 2.4)
        real = frame.fixation_seq.map(len).to_numpy()
        for name, source in sources.items():
            path = fit_path(source, dataset)
            if not path.exists():
                continue
            record = joblib.load(path)
            if record.get('evaluation_stage') != 'test_finalized' and 'test' not in record:
                continue
            rows.append(comparison_row(dataset, name, record))
            seeds = [1234] if name == 'Baseline' else [1234, 1235, 1236]
            for seed in seeds:
                path = simulation_path(source, dataset, seed=seed)
                if not path.exists():
                    continue
                generated = joblib.load(path)
                np.testing.assert_array_equal(frame.trial_uid, generated.trial_uid)
                counts = generated.fixation_seq.map(len).to_numpy()
                state_path = path.with_name(f'adaptive_state_seed-{seed}.joblib')
                truncated = float(joblib.load(state_path).truncated.mean()) if name != 'Baseline' else np.nan
                simulations.append(dict(dataset=dataset, model=name, seed=seed,
                    mean=float(counts.mean()), sd=float(counts.std()), tail_ge10=float((counts >= 10).mean()),
                    truncation_fraction=truncated, **distribution_distances(real, counts)))
    table, simulation_table = pd.DataFrame(rows), pd.DataFrame(simulations)
    destination = BATCH / 'summary'
    destination.mkdir(exist_ok=True)
    table.to_csv(destination / 'prediction_comparison.csv', index=False)
    table[['dataset', 'model', 'parameters', 'train_trials', 'raw_train_nll', 'aic', 'bic',
           'criteria_note']].to_csv(destination / 'information_criteria.csv', index=False)
    simulation_table.to_csv(destination / 'simulation_comparison.csv', index=False)
    colors = ['#555555', '#315b8a', '#397c5b']
    labels = [name.replace('_mask_bhv', '').replace('_mask_mvb', '').replace('_dedup', '') for name in DATASETS]
    fig, axes = plt.subplots(2, 2, figsize=(17, 10), layout='constrained')
    for ax, key, title in zip(axes.flat,
            ['fixation_top1', 'stop_top1', 'terminal_stop_top1', 'choice_top1'],
            ['Fixation top1', 'Overall STOP/continue top1', 'Terminal STOP top1', 'Choice top1']):
        for i, (name, color) in enumerate(zip(sources, colors)):
            values = table[table.model == name].set_index('dataset').reindex(DATASETS)[key]
            ax.bar(np.arange(len(DATASETS)) + (i - 1) * .25, values, .25, color=color, label=name)
        ax.set(title=title, xticks=np.arange(len(DATASETS)), xticklabels=labels, ylim=(0, 1))
        ax.tick_params(axis='x', rotation=45)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0, 0].legend(frameon=False)
    fig.savefig(destination / '1_prediction_comparison.png', dpi=180)
    plt.close(fig)
    ordered = ['Xixi5_dedup', *[f'Xixi_mask_bhv-c{c}_dedup' for c in ('1', '0.25', '0.125', '0.0625')],
               'Yaya20_dedup', *[f'Yaya_mask_mvb-c{c}_dedup' for c in ('1', '0.25', '0.125', '0.0625')]]
    fig, axes = plt.subplots(2, 5, figsize=(22, 8), layout='constrained')
    for ax, dataset in zip(axes.flat, ordered):
        frame = select_trials(joblib.load(DATASET_PATHS[dataset]), dataset, 2.4)
        real = frame.fixation_seq.map(len).to_numpy()
        size = max(31, int(real.max()) + 1)
        x = np.arange(size)
        ax.plot(x, np.bincount(real, minlength=size) / len(real), 'k-', lw=2, label='Real')
        for (name, source), color in zip(sources.items(), colors):
            probabilities = []
            for seed in ([1234] if name == 'Baseline' else [1234, 1235, 1236]):
                path = simulation_path(source, dataset, seed=seed)
                if path.exists():
                    counts = joblib.load(path).fixation_seq.map(len).to_numpy()
                    probabilities.append(np.bincount(counts, minlength=size) / len(counts))
            if probabilities:
                probabilities = np.stack(probabilities)
                ax.plot(x, probabilities.mean(0), '--', color=color, label=name)
                if len(probabilities) > 1:
                    ax.fill_between(x, probabilities.min(0), probabilities.max(0), color=color, alpha=.12)
        ax.set(title=dataset.replace('_mask_bhv', '').replace('_mask_mvb', '').replace('_dedup', ''),
               xlabel='Fixation count', ylabel='Proportion')
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.savefig(destination / '2_fixation_count_comparison.png', dpi=180)
    plt.close(fig)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS,
                        default=[name for name in DATASETS if name != DATASET])
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--max-workers', type=int, default=3)
    args = parser.parse_args()
    (BATCH / 'logs').mkdir(parents=True, exist_ok=True)
    process_lock = (BATCH / 'run.lock').open('w')
    fcntl.flock(process_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protected = check_protected()
    jobs = [(dataset, variant) for dataset in args.datasets for variant in VARIANTS]
    report = dict(stage='fitting', pid=os.getpid(), started=datetime.now(timezone.utc).isoformat(),
        device=args.device, max_workers=args.max_workers, datasets=args.datasets, protected_files=protected, jobs={})
    for dataset, variant in jobs:
        report['jobs'][f'{dataset}/{variant}'] = dict(dataset=dataset, variant=variant, stage='pending')
    write_json(BATCH / 'run.json', dict(report, initial_epochs=600, continuation_epochs=1000,
        patience=100, training_seed=1234, simulation_seeds=[1234, 1235, 1236],
        selection='Validation NLL only; audit before TEST; no changes to model or loss'))
    lock = Lock()

    def mark(dataset, variant, stage, **values):
        with lock:
            key = f'{dataset}/{variant}'
            report['jobs'].setdefault(key, dict(dataset=dataset, variant=variant))
            report['jobs'][key].update(stage=stage, updated=datetime.now(timezone.utc).isoformat(), **values)
            write_json(BATCH / 'status.json', report)
            print(json.dumps(dict(dataset=dataset, variant=variant, stage=stage, **values)), flush=True)

    failed = set()
    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        pending = {pool.submit(fit_candidate, dataset, variant, args.device, mark): (dataset, variant)
                   for dataset, variant in jobs}
        for future in as_completed(pending):
            dataset, variant = pending[future]
            try:
                future.result()
            except Exception as error:
                failed.add((dataset, variant))
                mark(dataset, variant, 'failed', error=str(error))
    report['stage'] = 'evaluation'
    # Audit one candidate at a time: the reference grid is larger than the training grid.
    # Finish no-forgetting candidates first, because forgetting comparisons read them.
    for variant, root in VARIANTS.items():
        for dataset in args.datasets:
            if (dataset, variant) in failed:
                continue
            if variant == 'F8-8-forgetting' and (dataset, 'F8-8') in failed:
                failed.add((dataset, variant))
                mark(dataset, variant, 'blocked', error='Matching no-forgetting comparison is incomplete')
                continue
            path = fit_path(root / 'history/data', dataset)
            if (path.parent / 'status.json').exists() or (dataset == DATASET and (root / 'status.json').exists()):
                mark(dataset, variant, 'complete', reused=True)
                continue
            mark(dataset, variant, 'audit_test_simulation')
            try:
                run_cli('analyze.py', ['--dataset', dataset, '--output', str(root),
                        '--device', args.device, '--finalize'], BATCH / 'logs' / f'{dataset}_{variant}_analysis.log')
                mark(dataset, variant, 'complete')
            except Exception as error:
                failed.add((dataset, variant))
                mark(dataset, variant, 'failed', error=str(error))
    report.update(stage='failed' if failed else 'complete', protected_files=check_protected(),
                  summary_rows=summarize(), ended=datetime.now(timezone.utc).isoformat())
    write_json(BATCH / 'status.json', report)
    print(json.dumps(report), flush=True)
    return int(bool(failed))


if __name__ == '__main__':
    raise SystemExit(main())
