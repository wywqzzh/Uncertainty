#!/usr/bin/env python
"""Organise fixed-.9 mask fits with fixed-.9 or fixed-1 reference fits."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zoneinfo import ZoneInfo

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

import joblib
import pandas as pd
import torch

from scripts.descriptive.bayesian_dynamic_decision.common import fit_path, load_result, simulation_path
from scripts.descriptive.bayesian_dynamic_decision.mechanism.plot import plot_dataset, plot_stop_summary

REFERENCES = ('Xixi15_dedup', 'Yaya20_dedup')
CONTRAST_DATASETS = []
for batch in ('Xixi_mask_bhv', 'Yaya_mask_bhv', 'Yaya_mask_mvb'):
    for contrast in ('1', '0.25', '0.125', '0.0625'):
        CONTRAST_DATASETS.append(f'{batch}-c{contrast}_dedup')


def run(script: str, arguments: list[str]) -> None:
    command = [sys.executable, '-B', str(SCRIPTS / script), *arguments]
    print('Running:', command, flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def ensure_mechanisms(source: Path, dataset: str) -> None:
    required = [simulation_path(source, dataset),
                source / dataset / 'model_based/mechanism_metrics.joblib',
                source / dataset / 'observable/observable_metrics.joblib']
    if all(path.exists() for path in required):
        return
    datasets = ['--datasets', dataset]
    run('simulate.py', [*datasets, '--result-dir', str(source), '--policy', 'stochastic',
                        '--fit-seed', '1234', '--seed', '1234', '--max-fixations', '30', '--device', 'cpu'])
    paired = ['--simulation-dir', str(source), '--policy', 'stochastic',
              '--simulation-seed', '1234', '--max-fixations', '30', '--seed', '1234']
    run('mechanism/compute.py', [*datasets, '--fit-dir', str(source), '--fit-seed', '1234',
                               '--output-dir', str(source), *paired])
    run('mechanism/observable.py', [*datasets, '--result-dir', str(source),
                                  '--output-dir', str(source), *paired])


def build_collection(contrast_dir: Path, reference_dir: Path, output: Path,
                     reference_q: float, contrast_cache: Path | None) -> dict:
    destination = output / f'contrast-0.9_reference-{reference_q:.1f}'
    data = destination / 'data'
    figures = destination / 'figures'
    summary = data / 'summary'
    summary.mkdir(parents=True, exist_ok=True)
    sources = []
    for dataset in CONTRAST_DATASETS:
        sources.append((dataset, contrast_dir / 'data', .9))
    for dataset in REFERENCES:
        sources.append((dataset, reference_dir / f'qnear-{reference_q:.1f}/data', reference_q))
    rows = []
    available = []
    for dataset, source, q in sources:
        checkpoint = fit_path(source, dataset)
        row = dict(dataset=dataset, q_near=q, source=str(source / dataset), status='pending', figures=0)
        rows.append(row)
        if not checkpoint.exists():
            print('Pending, skipped:', dataset, q, flush=True)
            continue
        result = load_result(checkpoint)
        assert result['dataset'] == dataset
        assert result['config']['model']['belief']['fixed_q_near'] == q
        assert float(result['state_dict']['belief.q_near']) == q
        assert result['stop_reason'] in ('patience', 'max_epochs')
        ensure_mechanisms(source, dataset)
        link = data / dataset
        if not link.exists():
            link.symlink_to(source / dataset, target_is_directory=True)
        assert link.resolve() == (source / dataset).resolve()
        source_figures = source.parent / 'figures' / dataset
        if dataset in CONTRAST_DATASETS and contrast_cache is not None:
            source_figures = contrast_cache / dataset
        target = figures / dataset
        target.mkdir(parents=True, exist_ok=True)
        for path in source_figures.glob('*.png'):
            shutil.copy2(path, target / path.name)
        available.append(dataset)
        row['status'] = 'complete'

    missing_predictions = [name for name in available if not (figures / name / '1.1_prediction_diagnostics.png').exists()]
    if missing_predictions:
        run('plot.py', ['--datasets', *missing_predictions, '--result-dir', str(data),
                        '--figure-dir', str(figures), '--device', 'cpu', '--fit-seed', '1234'])
    missing_observable = [name for name in available if not (figures / name / '3.1_stopping.png').exists()]
    if missing_observable:
        run('mechanism/plot_observable.py', ['--datasets', *missing_observable,
                                            '--input-dir', str(data), '--output-dir', str(figures)])
    for dataset in available:
        if not (figures / dataset / '4.6_single_trial_stop_evidence.png').exists():
            metrics = joblib.load(data / dataset / 'model_based/mechanism_metrics.joblib')
            plot_dataset(metrics, dataset, figures)
    run('summary.py', ['--result-dir', str(data), '--output-dir', str(figures / 'summary'),
                       '--xixi-reference', 'Xixi15_dedup', '--seed', '1234'])
    run('mechanism/contrast_summary.py', ['--result-dir', str(data), '--simulation-dir', str(data),
                                         '--output-dir', str(figures / 'summary'), '--policy', 'stochastic',
                                         '--simulation-seed', '1234', '--seed', '1234', '--max-fixations', '30'])
    plot_stop_summary(data, figures, xixi_reference='Xixi15_dedup')
    for row in rows:
        row['figures'] = len(list((figures / row['dataset']).glob('*.png')))
    pd.DataFrame(rows).to_csv(summary / 'dataset_status.csv', index=False)
    pending = [row['dataset'] for row in rows if row['status'] == 'pending']
    manifest = dict(created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                    status='partial' if pending else 'complete', contrast_q_near=.9,
                    reference_q_near=reference_q, reference_datasets=list(REFERENCES),
                    available_datasets=available, pending_datasets=pending,
                    data=str(data), figures=str(figures),
                    note='Data directories link to the selected fitted sources. Plotting reads them without refitting. All individual figures are paired with the corresponding source; summaries use Xixi15 explicitly. Missing checkpoints are skipped without fallback.')
    (destination / 'collection.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest), flush=True)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contrast-dir', type=Path, default=ROOT / 'exploration/bayesian_dynamic_decision_qnear09')
    parser.add_argument('--reference-dir', type=Path, default=ROOT / 'exploration/bayesian_dynamic_decision_reference_qnear')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'exploration/bayesian_dynamic_decision_qnear_sets')
    parser.add_argument('--reference-q', nargs='+', type=float, choices=(.9, 1.), default=[1., .9])
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    cache = None
    for q in args.reference_q:
        manifest = build_collection(args.contrast_dir.resolve(), args.reference_dir.resolve(),
                                    args.output_dir.resolve(), q, cache)
        cache = Path(manifest['figures'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
