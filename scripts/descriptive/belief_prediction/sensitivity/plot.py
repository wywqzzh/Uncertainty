#!/usr/bin/env python
"""Compare frozen joint L-BFGS-B accuracy-0 refits against matched accuracy-2 controls.

Read saved selections/evaluations only: no fitting, selection, data loading or
belief replay. Every requested checkpoint and upstream reference must pass the
freeze barrier before any evaluation is opened; every evaluation and pairing
must pass before any figure is written. Controls match readout, variant, start
budget, anchor, source, bounds and readout L2, not necessarily the selected seed.
A/V remain fold-local. D is pooled by prediction count, with the existing
observation plot's paired-session bootstrap (2,000 draws, fixed statistics seed).
Differences are accuracy 0 minus 2; positive NLL means worse. D is development,
not independent confirmation, and <=6-session intervals are unstable.
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.descriptive.belief_prediction import common
from scripts.descriptive.belief_prediction.compare import save
from scripts.descriptive.belief_prediction.observation import plot as observation_plot
from scripts.descriptive.belief_prediction.sensitivity import fit

import joblib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

METRICS = observation_plot.METRICS
LABELS = observation_plot.LABELS
SUBSETS = ('train', 'validation', 'development')
PAIR_FIELDS = ('config', 'baseline_config', 'regularization', 'bias_names', 'network_shapes',
               'columns', 'interaction_center', 'bounds', 'parameter_names', 'parameter_count',
               'anchor_stage', 'anchor_selection', 'source_stage', 'source_selection')


def load_frozen(study, readouts, variants, folds, *, selection_stage=fit.STAGE,
                control_stage=fit.obs.STAGE):
    """Return evaluations keyed by (accuracy_lambda, readout, variant, fold)."""
    if (not readouts or not variants or not folds or selection_stage == control_stage
            or any(r not in fit.READOUTS for r in readouts)
            or any(v not in fit.obs.VARIANTS for v in variants)
            or any(f not in study['folds'] for f in folds)
            or any(len(v) != len(set(v)) for v in (readouts, variants, folds))):
        raise ValueError('Require distinct stages and nonempty, valid, unique readouts/variants/folds.')
    selected, selections, locations, upstream = {}, {}, {}, {}
    counts = set()
    for accuracy, stage, fit_stage in ((2., control_stage, fit.obs.STAGE), (0., selection_stage, fit.STAGE)):
        for readout in readouts:
            for variant in variants:
                for fold in folds:
                    key = accuracy, readout, variant, fold
                    name = fit.obs.model_name(readout, variant)
                    result = common.load_selected(study, stage, name, fold)
                    path = common.selection_path(study, stage, name, fold)
                    selection = joblib.load(path)
                    expected_loss = dict(fit.LOSS_SETTINGS, accuracy_lambda=accuracy)
                    if (result['schema'] != 'belief-observation-v1' or result['stage'] != fit_stage
                            or result['study'] != study or result['model'] != name or result['readout'] != readout
                            or result['variant'] != variant or result['fold'] != fold
                            or result['loss_settings'] != expected_loss or selection['fit_seed'] != result['fit_seed']
                            or not 1 <= selection['count'] <= study['initial_total']
                            or not study['seed'] <= result['fit_seed'] < study['seed'] + selection['count']):
                        raise ValueError('Frozen joint-fit identity/loss/budget mismatch.')
                    for prefix, model in (('anchor', 'anchor'), ('source', readout)):
                        reference = result[f'{prefix}_stage'], model, fold
                        if reference not in upstream:
                            common.load_selected(study, *reference)
                            upstream[reference] = joblib.load(common.selection_path(study, *reference))
                        if upstream[reference] != result[f'{prefix}_selection']:
                            raise ValueError('Frozen upstream source/anchor changed.')
                    selected[key], selections[key], locations[key] = result, selection, path
                    counts.add(selection['count'])
    if len(counts) != 1:
        raise ValueError('All paired accuracy controls require the same start count.')
    for readout in readouts:
        for variant in variants:
            for fold in folds:
                control, sensitivity = selected[2., readout, variant, fold], selected[0., readout, variant, fold]
                if any(joblib.hash(control[field]) != joblib.hash(sensitivity[field]) for field in PAIR_FIELDS):
                    raise ValueError('Paired joint fits differ in source, bounds, architecture or regularization.')
                if (sensitivity.get('observation_selection') is not None
                        and sensitivity['observation_selection'] != selections[2., readout, variant, fold]):
                    raise ValueError('Sensitivity observation warm start is not the frozen control.')
    # This second pass cannot start until the complete two-stage freeze barrier passes.
    evaluations = {}
    for key, result in selected.items():
        accuracy, readout, variant, fold = key
        stage = selection_stage if accuracy == 0. else control_stage
        evaluation = joblib.load(locations[key].with_name('evaluation.joblib'))
        if (evaluation['schema'] != 'belief-evaluation-v1' or evaluation['stage'] != stage
                or evaluation['study'] != study or evaluation['model'] != result['model']
                or evaluation['fold'] != fold or evaluation['fit_seed'] != result['fit_seed']
                or evaluation['parameter_count'] != result['parameter_count']
                or evaluation['selection'] != selections[key]):
            raise ValueError('Frozen evaluation identity/selection mismatch.')
        for field in ('loss_settings', 'source_selection', 'observation_selection'):
            if field in evaluation and evaluation[field] != result.get(field):
                raise ValueError('Evaluation loss/source metadata mismatch.')
        for subset in ('train', 'validation'):
            if joblib.hash(evaluation[subset]) != joblib.hash(result[subset]):
                raise ValueError('Evaluation A/V differs from its selected checkpoint.')
        for subset in SUBSETS:
            row = evaluation[subset]
            if (row['prediction_count'] <= 0 or row['prediction_count'] != np.sum(row['trial_prediction_count'])
                    or not np.isfinite([row[m] for m in METRICS]).all()
                    or set(row['sessions']) != set(study['folds'][fold][subset])
                    or len(set(zip(row['sessions'], row['trial_ids']))) != row['trial_count']):
                raise ValueError('Invalid metric support, session split or trial identities.')
        evaluations[key] = evaluation
    for readout in readouts:
        for variant in variants:
            for fold in folds:
                for subset in SUBSETS:
                    control = evaluations[2., readout, variant, fold][subset]
                    row = evaluations[0., readout, variant, fold][subset]
                    if (row['prediction_count'] != control['prediction_count'] or row['trial_count'] != control['trial_count']
                            or any(not np.array_equal(row[field], control[field]) for field in
                                   ('trial_ids', 'sessions', 'trial_prediction_count'))):
                        raise ValueError('Paired comparisons require identical ordered trials and predictions.')
    return evaluations


def paired_statistics(evaluations, readout, variant, folds, *, seed=20260913):
    """Adapt the existing bootstrap: its O0 key denotes the accuracy-2 control here."""
    paired = {(readout, label, fold): evaluations[accuracy, readout, variant, fold]
              for accuracy, label in ((2., 'O0'), (0., 'accuracy0')) for fold in folds}
    return observation_plot.paired_statistics(paired, readout, ('O0', 'accuracy0'), folds,
                                              seed=seed, resamples=2000)['accuracy0']


def plot_comparison(evaluations, readout, variant, folds, paired, output):
    name = fit.obs.model_name(readout, variant)
    count = evaluations[0., readout, variant, folds[0]]['selection']['count']
    fig, axes = plt.subplots(3, len(folds), figsize=(5 * len(folds), 10), squeeze=False, layout='constrained')
    for column, fold in enumerate(folds):
        for row, (metric, label) in enumerate(zip(METRICS, LABELS)):
            ax = axes[row, column]
            for accuracy, offset, color in ((2., -.18, '#3976aa'), (0., .18, '#c56e37')):
                values = [evaluations[accuracy, readout, variant, fold][subset][metric] for subset in SUBSETS]
                ax.bar(np.arange(3) + offset, values, width=.35, label=f'accuracy lambda = {accuracy:g}', color=color)
            ax.set(title=f'{fold} | {label}', xticks=np.arange(3), xticklabels=('A', 'V', 'D'),
                   ylim=(0, 1 if row < 2 else None))
            ax.grid(axis='y', alpha=.2)
            if row < 2:
                ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f'{name}: joint observation + policy L-BFGS-B; {count} starts per loss\n'
                 'V-selected checkpoints on A / V / D; D is development, not independent confirmation', fontsize=11)
    save(fig, output / f'{name}_accuracy_loss_comparison.png')
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), layout='constrained')
    for column, (metric, label) in enumerate(zip(METRICS, LABELS)):
        row = paired[metric]
        axes[0, column].vlines(0, *row['interval'], color='#3976aa')
        axes[0, column].scatter(0, row['mean'], color='#3976aa')
        axes[0, column].set(title=f'D {label}', xticks=[0], xticklabels=['accuracy 0 minus 2'], xlim=(-.5, .5))
        axes[1, column].plot(row['sessions'], row['deltas'], 'o-', color='#3976aa')
        axes[1, column].set(title='Individual D-session differences', xlabel='Session')
        axes[1, column].tick_params(axis='x', rotation=45)
        for ax in axes[:, column]:
            ax.axhline(0, color='#555555', linewidth=.8)
            ax.grid(axis='y', alpha=.2)
            if column < 2:
                ax.yaxis.set_major_formatter(PercentFormatter(1))
    sessions = len(paired[METRICS[0]]['sessions'])
    fig.suptitle(f'{name}: joint L-BFGS-B, matched {count}-start budgets; positive NLL difference means worse\n'
                 f'95% paired-session bootstrap, 2,000 resamples; {sessions} D sessions; '
                 'intervals unstable with <=6 sessions', fontsize=11)
    save(fig, output / f'{name}_accuracy_loss_paired_sessions.png')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=common.STUDY)
    parser.add_argument('--selection-stage', default=fit.STAGE)
    parser.add_argument('--control-stage', default=fit.obs.STAGE)
    parser.add_argument('--readouts', nargs='+', choices=fit.READOUTS, default=list(fit.READOUTS))
    parser.add_argument('--variants', nargs='+', choices=tuple(fit.obs.VARIANTS), default=['O0'])
    parser.add_argument('--folds', nargs='+', default=['F1', 'F2', 'F3'])
    parser.add_argument('--statistics-seed', type=int, default=20260913)
    args = parser.parse_args(argv)
    study = common.load_study(args.study)
    evaluations = load_frozen(study, args.readouts, args.variants, args.folds,
                              selection_stage=args.selection_stage, control_stage=args.control_stage)
    paired = {(readout, variant): paired_statistics(evaluations, readout, variant, args.folds,
                                                   seed=args.statistics_seed)
              for readout in args.readouts for variant in args.variants}
    output = common.ROOT / study['output'] / args.selection_stage / 'figs' / f'vs-{args.control_stage}'
    # All requested evaluations and session bootstraps have passed before any plot is saved.
    for (readout, variant), comparison in paired.items():
        plot_comparison(evaluations, readout, variant, args.folds, comparison, output)
        for accuracy in (2., 0.):
            for fold in args.folds:
                for subset in SUBSETS:
                    row = evaluations[accuracy, readout, variant, fold][subset]
                    print(readout, variant, f'accuracy={accuracy:g}', fold, subset,
                          'predictions', row['prediction_count'], {m: row[m] for m in METRICS}, flush=True)
            rows = [evaluations[accuracy, readout, variant, f]['development'] for f in args.folds]
            counts = [r['prediction_count'] for r in rows]
            print(readout, variant, f'accuracy={accuracy:g}', 'pooled D',
                  {m: float(np.average([r[m] for r in rows], weights=counts)) for m in METRICS}, flush=True)
        print(readout, variant, 'D accuracy 0 minus 2; session CIs', comparison, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
