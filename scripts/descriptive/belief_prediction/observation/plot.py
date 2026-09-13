#!/usr/bin/env python
"""Stage-3 frozen comparisons and observation diagnostics; never fit or select."""

import argparse
from dataclasses import replace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from scripts.descriptive.belief_prediction import common
from scripts.descriptive.belief_prediction.compare import save
from scripts.descriptive.belief_prediction.observation import fit
from uncertainty.categorical import CategoricalParams, parse_model_config
from uncertainty.categorical.generative import (
    _fill_observation_kernels, _pack_params, information_weight,
)
from uncertainty.categorical.observation_variants import replay_beliefs
from uncertainty.task import make_geometry
import joblib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
from scipy.special import logsumexp

METRICS = ('eye_top1', 'eye_top2', 'eye_nll_mean')
LABELS = ('Top-1', 'Top-2', 'NLL (nat / prediction)')
COLORS = dict(zip(fit.VARIANTS, ('#333333', '#2673a5', '#bd7823', '#36866c', '#af527d')))


def load_frozen(study, stage, readouts, variants, folds):
    """Validate the entire requested grid and paired trials before behavioral replay."""
    selected, evaluations, candidates = {}, {}, {}
    selections = {}
    for readout in readouts:
        for variant in variants:
            for fold in folds:
                key = readout, variant, fold
                name = fit.model_name(readout, variant)
                result = common.load_selected(study, stage, name, fold)
                path = common.selection_path(study, stage, name, fold)
                selection = joblib.load(path)
                if (result['study'] != study or result['model'] != name
                        or result['readout'] != readout or result['variant'] != variant
                        or result['fold'] != fold):
                    raise ValueError('Frozen observation identity mismatch.')
                selected[key], selections[key] = result, selection
    # No D evaluation is even opened until all selected source hashes pass.
    for key, result in selected.items():
        readout, variant, fold = key
        name = fit.model_name(readout, variant)
        path = common.selection_path(study, stage, name, fold)
        selection = selections[key]
        evaluation = joblib.load(path.with_name('evaluation.joblib'))
        if (evaluation['study'] != study or evaluation['model'] != name or evaluation['fold'] != fold
                or evaluation['stage'] != stage or evaluation['selection'] != selection
                or evaluation['fit_seed'] != result['fit_seed']):
            raise ValueError('Frozen evaluation identity mismatch.')
        for subset in ('train', 'validation'):
            if joblib.hash(evaluation[subset]) != joblib.hash(result[subset]):
                raise ValueError('Evaluation A/V metrics differ from selected checkpoint.')
        evaluations[key] = evaluation
        # Follow the frozen source, including alternate selection stages. Retain
        # only observation parameters, not every start's large trial diagnostics.
        rows = []
        for source in sorted((common.ROOT / selection['source']).parent.glob('*.joblib')):
            row = joblib.load(source)
            if any(joblib.hash(row[field]) != joblib.hash(result[field]) for field in
                   ('study', 'model', 'fold', 'config', 'baseline_config',
                    'source_selection', 'anchor_selection')):
                raise ValueError('Candidate observation fits have mixed provenance.')
            rows.append(dict(params=row['params'], strength=row['strength']))
        candidates[key] = rows
    for readout in readouts:
        for fold in folds:
            for subset in ('train', 'validation', 'development'):
                reference = evaluations[readout, 'O0', fold][subset]
                for variant in variants:
                    row = evaluations[readout, variant, fold][subset]
                    if any(not np.array_equal(row[field], reference[field]) for field in
                           ('trial_ids', 'sessions', 'trial_prediction_count')):
                        raise ValueError('Paired comparisons require identical ordered trials and sessions.')
    return selected, evaluations, candidates


def paired_statistics(evaluations, readout, variants, folds, *, seed=20260913, resamples=2000):
    """Prediction-weighted D deltas, resampling paired sessions, never fit seeds."""
    sessions = {}
    for variant in variants:
        rows = {}
        for fold in folds:
            extra = evaluations[readout, variant, fold]['development']['per_session']
            if rows.keys() & extra.keys():
                raise ValueError('D sessions must be disjoint across folds for session bootstrap.')
            rows.update(extra)
        sessions[variant] = rows
    keys = sorted(sessions['O0'])
    if not keys:
        raise ValueError('Session bootstrap needs nonempty D predictions.')
    counts = np.array([sessions['O0'][key]['prediction_count'] for key in keys])
    if np.any(counts <= 0):
        raise ValueError('Session bootstrap needs positive prediction counts.')
    draws = np.random.default_rng(seed).integers(len(keys), size=(resamples, len(keys)))
    output = {}
    for variant, rows in sessions.items():
        if set(rows) != set(keys) or any(rows[key]['prediction_count'] != counts[i] for i, key in enumerate(keys)):
            raise ValueError('Paired bootstrap requires matching sessions/predictions.')
        output[variant] = {}
        for metric in METRICS:
            delta = np.array([rows[key][metric] - sessions['O0'][key][metric] for key in keys])
            if not np.isfinite(delta).all():
                raise ValueError('Session metrics must be finite.')
            boot = (delta[draws] * counts[draws]).sum(1) / counts[draws].sum(1)
            output[variant][metric] = dict(mean=float(np.average(delta, weights=counts)),
                interval=np.quantile(boot, [.025, .975]), sessions=keys, deltas=delta)
    return output


def kernel_diagnostics(result):
    """Actual geometry kernels, not a distance grid or a surrogate Bayes update."""
    config = parse_model_config(result['config']['model'])
    geometry = make_geometry(result['config']['task']['scale'])
    params = CategoricalParams(**result['params'])
    variant, strength = result['variant'], result['strength']
    if variant == 'Oconf':
        wrong = (np.ones((6, 6)) - np.eye(6)) / 5.
        config = replace(config, confusion=(1. - strength) * config.confusion + strength * wrong)
    distance = geometry.distances[:, 1:]
    weights = np.array([information_weight(d, geometry.distances.max(), params.a_far, params.gamma)
                        for d in distance.ravel()]).reshape(distance.shape)
    kernels = np.empty((15, 14, 6, 6))
    _fill_observation_kernels(geometry.distances, config.confusion, _pack_params(config, params), kernels)
    center = np.zeros((15, 14), dtype=bool)
    center[0] = True
    direct = np.arange(15)[:, None] == np.arange(1, 15)[None, :]
    peripheral = ~(center | direct)
    affected = center if variant == 'Oc' else peripheral if variant == 'Op' else np.zeros_like(center)
    weights[affected] *= strength
    kernels[affected] = strength * kernels[affected] + (1. - strength) / 6.
    return dict(distance=distance, weight=weights, kernels=kernels, confusion=config.confusion,
                correct=np.diagonal(kernels, axis1=-2, axis2=-1).mean(-1),
                contexts=dict(center=center, direct=direct, peripheral=peripheral))


def replay_diagnostics(result, state, expected):
    """Predecision entropy and target revisit strata, with saved-D replay verification."""
    data, active = state['data'], state['active']
    if (not np.array_equal(data.trial_ids, expected['trial_ids'])
            or not np.array_equal(data.lengths, expected['trial_prediction_count'])
            or not np.array_equal(np.asarray(state['sessions'], dtype=str), expected['sessions'])):
        raise ValueError('D replay rows differ from frozen evaluation.')
    logits = fit.predict(result, state)
    actual = fit.metrics(logits, state)
    for key in METRICS:
        if not np.isclose(actual[key], expected[key], rtol=0., atol=1e-10):
            raise ValueError('D replay metrics differ from frozen evaluation.')
    replay = replay_beliefs(data, state['geometry'], state['config'],
                           CategoricalParams(**result['params']), result['variant'], result['strength'])
    _, steps = np.nonzero(active)
    targets = data.fixations[active] - 1
    strata = np.empty(len(targets), dtype=np.int64)
    offset = 0
    for sequence, length in zip(data.fixations, data.lengths):
        seen, previous = set(), None
        for node in sequence[:length]:
            strata[offset] = 1 if node == previous else 2 if node in seen else 0
            seen.add(node)
            previous = node
            offset += 1
    count = np.bincount(steps, minlength=data.max_fixations)
    entropy = np.vstack((replay.entropy.mean(1), replay.entropy[np.arange(len(targets)), targets]))
    entropy_sum = np.array([np.bincount(steps, weights=row, minlength=len(count)) for row in entropy])
    order = np.argsort(-logits, axis=1, kind='stable')
    values = np.column_stack((order[:, 0] == targets, (order[:, :2] == targets[:, None]).any(1),
                              logsumexp(logits, axis=1) - logits[np.arange(len(targets)), targets]))
    stratum_count = np.bincount(strata, minlength=3)
    totals = np.array([values[strata == index].sum(0) for index in range(3)])
    return dict(step_count=count, entropy_sum=entropy_sum, stratum_count=stratum_count, totals=totals)


def plot_metrics(evaluations, readout, variants, folds, output):
    fig, axes = plt.subplots(3, len(folds), figsize=(5 * len(folds), 10), squeeze=False, layout='constrained')
    x = np.arange(len(variants))
    for column, fold in enumerate(folds):
        for row, (metric, label) in enumerate(zip(METRICS, LABELS)):
            ax = axes[row, column]
            for i, (subset, short, color) in enumerate(zip(('train', 'validation', 'development'),
                                                         ('A', 'V', 'D'), ('#2673a5', '#bd7823', '#36866c'))):
                ax.bar(x + (i - 1) * .25, [evaluations[readout, v, fold][subset][metric] for v in variants],
                       width=.24, label=short, color=color)
            ax.set(title=f'{fold} | {label}', xticks=x, xticklabels=variants, ylim=(0, 1 if row < 2 else None))
            if row < 2:
                ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0, 0].legend(ncols=3)
    fig.suptitle(f'{readout}: same V-selected checkpoint on A / V / D; old test excluded')
    save(fig, output / f'{readout}_prediction_comparison.png')
    paired = paired_statistics(evaluations, readout, variants, folds)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), layout='constrained')
    for column, (metric, label) in enumerate(zip(METRICS, LABELS)):
        for i, variant in enumerate(variants):
            row = paired[variant][metric]
            axes[0, column].vlines(i, *row['interval'], color=COLORS[variant])
            axes[0, column].scatter(i, row['mean'], color=COLORS[variant])
            axes[1, column].plot(row['sessions'], row['deltas'], '.-', label=variant, color=COLORS[variant])
        axes[0, column].set(title=label, xticks=x, xticklabels=variants)
        axes[1, column].set(xlabel='D session')
        axes[1, column].tick_params(axis='x', rotation=45)
        for ax in axes[:, column]:
            ax.axhline(0, color='#555555', linewidth=.8)
            if column < 2:
                ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[1, 0].legend(ncols=3, fontsize=8)
    n = len(paired['O0'][METRICS[0]]['sessions'])
    fig.suptitle(f'{readout}: D difference from own O0; 95% paired session bootstrap, 2,000 resamples\n'
                 f'{n} sessions; intervals unstable with <=6 sessions. Positive NLL means worse.')
    save(fig, output / f'{readout}_paired_development_delta.png')


def plot_kernels(selected, readout, variants, folds, output):
    diagnostics = {(v, f): kernel_diagnostics(selected[readout, v, f]) for v in variants for f in folds}
    for fold in folds:
        fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout='constrained')
        for variant in variants:
            values = diagnostics[variant, fold]
            for column, (context, mask) in enumerate(values['contexts'].items()):
                for row, key in enumerate(('weight', 'correct')):
                    pairs = np.unique(np.column_stack((values['distance'][mask], values[key][mask])), axis=0)
                    axes[row, column].plot(pairs[:, 0], pairs[:, 1], '.-', label=variant, color=COLORS[variant])
                    axes[row, column].set(title=context, xlabel='Actual task distance', ylim=(0, 1),
                                           ylabel='Near-kernel mixture weight' if row == 0 else 'K(observed=true)')
                    if context == 'direct':
                        axes[row, column].set_xticks([0.])
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f'{readout} | {fold}: selected effective kernels; Orep changes assimilation, not K')
        save(fig, output / f'{readout}_{fold}_distance_kernels.png')
    fig, axes = plt.subplots(len(folds), len(variants), figsize=(3.2 * len(variants), 3.2 * len(folds)),
                             squeeze=False, layout='constrained')
    maximum = max(row['confusion'].max() for row in diagnostics.values())
    for i, fold in enumerate(folds):
        for j, variant in enumerate(variants):
            ax = axes[i, j]
            im = ax.imshow(diagnostics[variant, fold]['confusion'], vmin=0, vmax=maximum, cmap='viridis')
            levels = parse_model_config(selected[readout, variant, fold]['config']['model']).value_levels
            ax.set(title=f'{fold} | {variant}', xlabel='True value', ylabel='Observed value',
                   xticks=np.arange(6), yticks=np.arange(6), xticklabels=levels, yticklabels=levels)
    fig.colorbar(im, ax=axes.ravel().tolist(), label='Wrong-category probability C (columns sum to 1)', shrink=.7)
    fig.suptitle(f'{readout}: selected confusion matrices, not fitted perceptual ground truth')
    save(fig, output / f'{readout}_confusion_matrices.png')
    if 'Orep' in variants:
        fig, ax = plt.subplots(figsize=(7, 4), layout='constrained')
        visits = np.arange(11)
        for fold in folds:
            rho = selected[readout, 'Orep', fold]['strength']
            ax.plot(visits, 1 / (1 + rho * visits), '.-', label=f'{fold}: rho={rho:.3g}')
        ax.set(xlabel='Previous direct visits (center excluded)', ylabel='Posterior exponent alpha', ylim=(0, 1.05))
        ax.legend()
        save(fig, output / f'{readout}_repeat_discount.png')


def plot_replay(selected, evaluations, readout, variants, folds, study, output):
    diagnostics = {}
    for fold in folds:
        for variant in variants:
            result = selected[readout, variant, fold]
            state = fit.load_state(study, fold, 'development', result['config'])
            diagnostics[variant, fold] = replay_diagnostics(result, state, evaluations[readout, variant, fold]['development'])
    fig, axes = plt.subplots(3, len(folds), figsize=(5 * len(folds), 9), squeeze=False, layout='constrained')
    for column, fold in enumerate(folds):
        for variant in variants:
            values = diagnostics[variant, fold]
            count = values['step_count']
            for row in range(2):
                mean = np.divide(values['entropy_sum'][row], count, out=np.full(len(count), np.nan), where=count > 0)
                axes[row, column].plot(np.arange(1, len(count) + 1), mean, '.-', color=COLORS[variant], label=variant)
                axes[row, column].set(title=f'{fold} | ' + ('All 14 nodes' if row == 0 else 'Next target node'),
                                      ylabel='Mean predecision entropy / log(6)', ylim=(0, 1))
        axes[2, column].bar(np.arange(1, len(count) + 1), count, color='#777777')
        axes[2, column].set(xlabel='Fixation step', ylabel='D predictions')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f'{readout}: D predecision entropy; next-target panel conditions on observed action')
    save(fig, output / f'{readout}_entropy_trajectory.png')
    fig, axes = plt.subplots(1, 4, figsize=(19, 5), layout='constrained')
    for variant in variants:
        count = sum(diagnostics[variant, fold]['stratum_count'] for fold in folds)
        totals = sum(diagnostics[variant, fold]['totals'] for fold in folds)
        mean = np.divide(totals, count[:, None], out=np.full((3, 3), np.nan), where=count[:, None] > 0)
        for column, label in enumerate(LABELS):
            axes[column].plot(np.arange(3), mean[:, column], '.-', color=COLORS[variant], label=variant)
            axes[column].set(title=label, xticks=np.arange(3), xticklabels=('New', 'Immediate', 'Nonconsecutive'), ylim=(0, 1 if column < 2 else None))
            if column < 2:
                axes[column].yaxis.set_major_formatter(PercentFormatter(1))
    axes[3].bar(np.arange(3), count, color='#777777')
    axes[3].set(title='D prediction support', xticks=np.arange(3), xticklabels=('New', 'Immediate', 'Nonconsecutive'))
    for i, value in enumerate(count):
        axes[3].text(i, value, str(value), ha='center', va='bottom')
    axes[3].margins(y=.15)
    axes[0].legend(fontsize=8)
    fig.suptitle(f'{readout}: target revisit strata, prior direct visits within trial; no center visits counted')
    save(fig, output / f'{readout}_revisit_strata.png')


def plot_compensation(selected, candidates, readout, variants, folds, output):
    pairs = (('q_near', 'a_far'), ('q_near', 'gamma'), ('a_far', 'gamma'),
             ('strength', 'q_near'), ('strength', 'a_far'), ('strength', 'gamma'))
    for fold in folds:
        fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout='constrained')
        for ax, (x, y) in zip(axes.ravel(), pairs):
            def value(result, key):
                return result['strength'] if key == 'strength' else result['params'][key]
            for variant in variants:
                if x == 'strength' and variant == 'O0':
                    continue
                rows = candidates[readout, variant, fold]
                best = selected[readout, variant, fold]
                ax.scatter([value(r, x) for r in rows], [value(r, y) for r in rows],
                           color=COLORS[variant], alpha=.25, s=15)
                ax.scatter(value(best, x), value(best, y), color=COLORS[variant], marker='*',
                           edgecolor='black', linewidth=.5, s=140, label=f'{variant} (n={len(rows)})')
            ax.set(xlabel='Variant strength (eta or rho)' if x == 'strength' else x, ylabel=y)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_locator(MaxNLocator(5))
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f'{readout} | {fold}: all saved starts (dots), V-selected (stars)\n'
                     'Strength has variant-specific meaning; Orep rho in [0,10], eta in [0,1]. No D selection.')
        save(fig, output / f'{readout}_{fold}_parameter_compensation.png')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=common.STUDY)
    parser.add_argument('--selection-stage', default=fit.STAGE)
    parser.add_argument('--readouts', nargs='+', choices=fit.READOUTS, default=['R0', 'R5'])
    parser.add_argument('--variants', nargs='+', choices=tuple(fit.VARIANTS), default=list(fit.VARIANTS))
    parser.add_argument('--folds', nargs='+', default=['F1', 'F2', 'F3'])
    args = parser.parse_args(argv)
    study = common.load_study(args.study)
    if 'O0' not in args.variants or any(fold not in study['folds'] for fold in args.folds):
        parser.error('O0 is required for paired comparisons; folds must exist in study')
    if any(len(values) != len(set(values)) for values in (args.readouts, args.variants, args.folds)):
        parser.error('readouts/variants/folds must not repeat')
    selected, evaluations, candidates = load_frozen(study, args.selection_stage, args.readouts, args.variants, args.folds)
    output = common.ROOT / study['output'] / args.selection_stage / 'figs'
    for readout in args.readouts:
        plot_metrics(evaluations, readout, args.variants, args.folds, output)
        plot_kernels(selected, readout, args.variants, args.folds, output)
        plot_compensation(selected, candidates, readout, args.variants, args.folds, output)
        plot_replay(selected, evaluations, readout, args.variants, args.folds, study, output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
