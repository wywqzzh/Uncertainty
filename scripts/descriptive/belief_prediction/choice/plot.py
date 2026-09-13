#!/usr/bin/env python
"""Plot frozen choice A/V/D metrics and paired D-session bootstrap intervals.

Only saved, hash-checked evaluations are read; this script never evaluates data.
D differences use trial-weighted paired session bootstrap (2,000 resamples,
seed 20260913). A/V are shown per fold because their sessions overlap across
folds. With <=6 D sessions the intervals are unstable; individual session
differences are always plotted and printed. Fit seeds are not behavioral samples.
R0 and R5 with an identical exploration anchor need only one choice experiment.
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import joblib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from scripts.descriptive.belief_prediction import common
from scripts.descriptive.belief_prediction.choice import fit
from scripts.descriptive.belief_prediction.compare import save

METRICS = ('choice_top1', 'choice_top2', 'choice_nll_mean')
LABELS = ('Choice Top-1', 'Choice Top-2', 'Choice mean NLL')


def paired_statistics(evaluations, models, folds, seed=20260913, resamples=2000):
    """Return trial-weighted differences, percentile CIs and every D-session delta."""
    if not models or not folds or resamples < 1:
        raise ValueError('Nonempty models/folds and positive resamples required.')
    sessions = {model: {} for model in models}
    for fold in folds:
        reference = evaluations[models[0], fold]['development']
        reference_ids = set(zip(reference['sessions'], reference['trial_ids']))
        if len(reference_ids) != reference['trial_count']:
            raise ValueError('Duplicate or missing D trial identities.')
        for model in models:
            result = evaluations[model, fold]['development']
            if (set(zip(result['sessions'], result['trial_ids'])) != reference_ids
                    or result['trial_count'] != reference['trial_count']):
                raise ValueError('Paired comparisons require identical D trials.')
            for session, row in result['per_session'].items():
                if session in sessions[model]:
                    raise ValueError('D sessions must not overlap across folds.')
                sessions[model][session] = row
    keys = sorted(sessions[models[0]])
    if not keys:
        raise ValueError('No D sessions.')
    counts = np.array([sessions[models[0]][s]['trial_count'] for s in keys])
    if np.any(counts <= 0):
        raise ValueError('D sessions must contain trials.')
    draws = np.random.default_rng(seed).integers(len(keys), size=(resamples, len(keys)))
    output = {}
    for model in models:
        if set(sessions[model]) != set(keys) or any(sessions[model][s]['trial_count'] != counts[i]
                                                  for i, s in enumerate(keys)):
            raise ValueError('Paired comparisons require matching session counts.')
        output[model] = {}
        for metric in METRICS:
            delta = np.array([sessions[model][s][metric] - sessions[models[0]][s][metric] for s in keys])
            if not np.isfinite(delta).all():
                raise ValueError('Nonfinite session metrics.')
            boot = (delta[draws] * counts[draws]).sum(1) / counts[draws].sum(1)
            output[model][metric] = dict(difference=float(np.average(delta, weights=counts)),
                interval=np.quantile(boot, [.025, .975]), per_session=dict(zip(keys, delta)))
    return output


def plot_evaluations(evaluations, models, folds, output, seed=20260913):
    paired = paired_statistics(evaluations, models, folds, seed)
    fig, axes = plt.subplots(3, len(folds), figsize=(6 * len(folds), 11), squeeze=False, layout='constrained')
    for column, fold in enumerate(folds):
        for row, (metric, label) in enumerate(zip(METRICS, LABELS)):
            ax = axes[row, column]
            for offset, subset, color in zip((-1, 0, 1), ('train', 'validation', 'development'),
                                             ('#3976aa', '#ce8531', '#339475')):
                ax.bar(np.arange(len(models)) + offset * .25,
                       [evaluations[m, fold][subset][metric] for m in models],
                       width=.24, color=color, label={'train': 'A', 'validation': 'V', 'development': 'D'}[subset])
            ax.set(title=f'{fold} | {label}', xticks=np.arange(len(models)), xticklabels=models,
                   ylim=(0, 1 if row < 2 else None))
            if row < 2:
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(axis='y', alpha=.2)
    axes[0, 0].legend()
    fig.suptitle('V-NLL-selected choice heads at actual exploration endpoints; D is development, not blind test')
    save(fig, output / 'choice_comparison.png')
    fig, axes = plt.subplots(2, 3, figsize=(18, 9), layout='constrained')
    for column, (metric, label) in enumerate(zip(METRICS, LABELS)):
        rows = [paired[m][metric] for m in models]
        intervals = np.array([r['interval'] for r in rows])
        ax = axes[0, column]
        ax.bar(models, [r['difference'] for r in rows], color='#3976aa')
        ax.vlines(np.arange(len(models)), intervals[:, 0], intervals[:, 1], color='black')
        ax.set(title=f'D {label}: difference from {models[0]}')
        for model, result in zip(models, rows):
            axes[1, column].plot(list(result['per_session']), list(result['per_session'].values()),
                                 marker='o', label=model)
        axes[1, column].tick_params(axis='x', labelrotation=45)
        axes[1, column].set(title=f'Individual session {label} differences')
        for ax in axes[:, column]:
            ax.axhline(0, color='black', linewidth=.8)
            ax.grid(axis='y', alpha=.2)
            if column < 2:
                ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[1, 0].legend()
    count = len(paired[models[0]][METRICS[0]]['per_session'])
    caveat = '; <=6 sessions: intervals unstable' if count <= 6 else ''
    fig.suptitle(f'Paired session bootstrap 95% intervals; 2,000 resamples; {count} D sessions{caveat}')
    save(fig, output / 'choice_paired_sessions.png')
    return paired


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=common.STUDY)
    parser.add_argument('--source-stage', required=True)
    parser.add_argument('--source-model', required=True)
    parser.add_argument('--selection-stage', default=fit.STAGE)
    parser.add_argument('--models', nargs='+', choices=fit.MODELS, default=list(fit.MODELS))
    parser.add_argument('--folds', nargs='+', default=['F1', 'F2', 'F3'])
    parser.add_argument('--statistics-seed', type=int, default=20260913)
    args = parser.parse_args(argv)
    study = common.load_study(args.study)
    if any(f not in study['folds'] for f in args.folds):
        parser.error('unknown study fold')
    if any(len(v) != len(set(v)) for v in (args.models, args.folds)):
        parser.error('models/folds must not repeat')
    refs = {fold: fit.load_source(study, args.source_stage, args.source_model, fold)[1] for fold in args.folds}
    evaluations = {}
    for model in args.models:
        for fold in args.folds:
            name = fit.model_name(args.source_stage, args.source_model, model)
            result = common.load_selected(study, args.selection_stage, name, fold)
            path = common.selection_path(study, args.selection_stage, name, fold)
            evaluation = joblib.load(path.with_name('evaluation.joblib'))
            if (result['study'] != study or result['model'] != name or result['fold'] != fold
                    or result['source_selection'] != refs[fold] or not result['exploration_confirmed']
                    or evaluation['schema'] != 'belief-choice-evaluation-v1' or evaluation['stage'] != args.selection_stage
                    or evaluation['study'] != study or evaluation['model'] != name or evaluation['fold'] != fold
                    or evaluation['selection'] != joblib.load(path) or evaluation['source_selection'] != refs[fold]):
                raise ValueError('Frozen choice evaluation/source identity mismatch.')
            evaluations[model, fold] = evaluation
    output = ROOT / study['output'] / args.selection_stage / f'{args.source_stage}--{args.source_model}' / 'figs'
    paired = plot_evaluations(evaluations, args.models, args.folds, output, args.statistics_seed)
    for model in args.models:
        print(model, paired[model], flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
