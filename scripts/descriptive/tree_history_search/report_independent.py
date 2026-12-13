"""Compare independent and pooled Mask fits of the sampled update model on VALIDATION."""
from argparse import ArgumentParser

import joblib
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import PercentFormatter

from scripts.descriptive.bayesian_dynamic_decision.common import ROOT
from scripts.descriptive.tree_history_search.fit_stop_a3 import (
    A3_ROOT, CONTRASTS, INDEPENDENT_ROOT, initialize_a3, load_weights, prepare_conditions,
)
from scripts.descriptive.tree_history_search.plot_stop_a3 import (
    ACCURACIES, CONDITIONS, configure_plots,
)
from scripts.descriptive.tree_history_search.report_stop_a3 import (
    CAP, REPEATS, SEED, check_predictions, count_pmf, simulate_counts,
)
from matplotlib import pyplot as plt

POOLED = A3_ROOT / 'seed1234'
SINGLE = INDEPENDENT_ROOT / 'seed1234'
STYLE = {'pooled': ('Joint fit', '#245486', 'D', '--'),
         'independent': ('Independent fits', '#c14f15', 'o', '-')}
NO_MASK = ('No mask (same fit)', '#78718f')


def checked_metrics(folder, fit, name, trials, labels):
    pred = joblib.load(folder / 'validation' / name / 'predictions.joblib')
    metrics = check_predictions(pred, trials, labels)
    for k, v in metrics.items():
        np.testing.assert_allclose(v, fit['final_by_condition'][name][k], atol=1e-10, rtol=0.)
    return metrics


def check_design(fit, joint, name, index):
    assert fit['split'] == {name: joint['split'][name]}
    assert fit['replay_seeds'] == {name: joint['replay_seeds'][name]}
    assert fit['selection_seed'] == joint['selection_seed'] + index
    assert fit['config']['training'] == joint['config']['training']
    assert fit['epochs'] == joint['epochs'] == len(fit['history']) == 1000
    assert fit['source_index'] == index and fit['parameter_count'] == 624
    assert fit['config']['model']['joint_contrast']['datasets'] == [name]
    for key, value in fit['initial_state_dict'].items():
        original = joint['initial_state_dict'][key.replace('stop.0.', f'stop.{index}.')]
        if key in ('policy.gaze.belief.log_gamma', 'count_weight'):
            original = original[[index]]
        np.testing.assert_array_equal(value, original)
    assert all(np.isfinite(x['train_loss'] + x['mean_grad_norm']) for x in fit['history'])
    best = min((x for x in fit['history'] if 'score' in x), key=lambda x: x['score'])
    assert fit['best_epoch'] == best['epoch']


@torch.no_grad()
def compare(monkey, device):
    """No mask uses its existing independent fit once. Each Mask trial is paired by ID."""
    cache = POOLED / f'summary_{monkey}'
    old = pd.read_csv(cache / 'validation_by_condition.csv', dtype={'condition': str})
    old = old[old.variant == 'A3'].set_index('condition')
    rows, pmfs = [], []
    for scope in ('no_mask', 'mask'):
        base = POOLED / monkey / scope
        joint = joblib.load(base / 'fit.joblib')
        prepared, tensors = prepare_conditions(joint, ('validation',), device)
        for index, (name, parts) in enumerate(tensors.items()):
            c = 'No mask' if scope == 'no_mask' else joint['config']['model']['joint_contrast']['contrasts'][index]
            trials = prepared[name]['subsets']['validation']['trials']
            d = parts['validation']
            labels = d.choices.cpu().numpy()
            with np.load(cache / f'{name}_counts.npz') as cached:
                np.testing.assert_array_equal(cached['trial_ids'], trials.trial_ids)
                np.testing.assert_array_equal(cached['observed'], trials.lengths)
                assert cached['seed'] == SEED
                baseline = cached['A3']
            assert baseline.shape == (REPEATS, len(labels))
            support = max(CAP, int(trials.lengths.max()))
            pmf = pd.DataFrame({'observed': count_pmf(trials.lengths, support_max=support)})
            for mode in (('no_mask',) if scope == 'no_mask' else STYLE):
                if mode == 'independent':
                    folder = SINGLE / monkey / f'c{c}'
                    fit = joblib.load(folder / 'fit.joblib')
                    check_design(fit, joint, name, index)
                    model, _ = initialize_a3(monkey, scope, fit['init_seed'], contrast=c)
                    load_weights(model, fit)
                    model.to(device).eval()
                    counts, truncation = simulate_counts(model, d.value_indices, REPEATS, SEED, CAP)
                    counts = counts.reshape(REPEATS, len(labels))
                    np.savez_compressed(folder / 'validation' / name / 'counts.npz', counts=counts,
                                        seed=SEED, trial_ids=trials.trial_ids, observed=trials.lengths)
                    params = model.settings(0)
                    params['q1'] = model.policy.gaze.belief.observation_kernels(0)[0, 0].diagonal().mean().item()
                else:
                    folder, fit, counts = base, joint, baseline
                    truncation = old.loc[c, 'truncation']
                    params = {k: old.loc[c, k] for k in [*fit['parameters'], 'q1']}
                metrics = checked_metrics(folder, fit, name, trials, labels)
                pmf[mode] = count_pmf(counts, support_max=support)
                tv = .5 * (pmf[mode] - pmf.observed).abs().sum()
                if mode != 'independent':
                    np.testing.assert_allclose(tv, old.loc[c, 'count_tv'], atol=1e-12)
                rows.append(dict(monkey=monkey, condition=c, fit=mode, dataset=name,
                                 checkpoint=str((folder / 'fit.joblib').relative_to(ROOT)),
                                 train_trials=len(fit['split'][name]['train']), validation_trials=len(labels),
                                 fixations=trials.lengths.sum(), best_epoch=fit['best_epoch'],
                                 **metrics, **params, observed_mean=trials.lengths.mean(),
                                 mean_count=counts.mean(), count_tv=tv, truncation=truncation))
            pmfs.append(pmf.rename_axis('count').reset_index().assign(monkey=monkey, condition=c))
    return pd.DataFrame(rows), pd.concat(pmfs, ignore_index=True)


def export_parameters(data, output):
    """Export all ten independent policies in the feature coordinates used at prediction."""
    single = data[data.fit != 'pooled']
    columns = ['monkey', 'condition', 'dataset', 'best_epoch', 'q_near', 'a_far', 'gamma',
               'q1', 'retention', 'alpha', 'penalty', 'stop_bias', 'policy_confirmation_weight',
               'path_confirmation_weight', 'count_weight', 'checkpoint']
    single[columns].to_csv(output / 'parameters.csv', index=False)
    features = [f'{kind}_{j}' for kind in ('value','entropy') for j in range(1,15)]
    features += [f'position_{j}' for j in range(15)]
    heads = []
    for row in single.itertuples():
        state = joblib.load(ROOT / row.checkpoint)['state_dict']
        layer = pd.DataFrame(state['policy.gaze.fixation_head.weight'], columns=features)
        layer.insert(0, 'bias', state['policy.gaze.fixation_head.bias'])
        layer.insert(0, 'target', np.arange(1,15))
        layer.insert(0, 'condition', row.condition)
        layer.insert(0, 'monkey', row.monkey)
        heads.append(layer)
    pd.concat(heads, ignore_index=True).to_csv(output / 'fixation_readout.csv', index=False)


def plot(tables, counts, output):
    configure_plots()
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.4), sharex=True, sharey='col')
    dist, panels = plt.subplots(2, 5, figsize=(16, 6.6), sharex='col', sharey='col')
    for row, monkey in enumerate(('xixi', 'yaya')):
        data = tables[tables.monkey == monkey].set_index(['condition', 'fit'])
        for col, (metric, title) in enumerate(ACCURACIES.items()):
            ax = axes[row, col]
            if not row:
                ax.set_title(title)
            if not col:
                ax.set_ylabel(monkey.capitalize(), weight='bold')
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.plot(0, data.loc[('No mask', 'no_mask'), metric], 'o', color=NO_MASK[1], label=NO_MASK[0])
            for mode, (label, color, marker, ls) in STYLE.items():
                values = data[metric].xs(mode, level='fit').loc[list(CONTRASTS)]
                ax.plot(range(1,5), values, color=color, marker=marker, ls=ls, lw=2.,
                        ms=6, mfc='white' if mode=='pooled' else color, label=label)
            ax.set_xticks(range(5), CONDITIONS, fontsize=9)
            ax.margins(x=.1, y=.14)
        for col, c in enumerate(CONDITIONS):
            ax = panels[row,col]
            if not row:
                ax.set_title(f'Contrast {c}' if col else c)
            if not col:
                ax.set_ylabel(monkey.capitalize(), weight='bold')
            sub = counts[(counts.monkey == monkey) & (counts.condition == c)]
            limit = 10 if not col else 24
            pmf = sub.groupby(sub['count'].clip(upper=limit)).sum(numeric_only=True)
            ax.plot(pmf.index, pmf.observed, color='#202329', lw=2, label='Observed')
            if col:
                for mode, (label, color, _, ls) in STYLE.items():
                    ax.plot(pmf.index, pmf[mode], color=color, lw=1.8, ls=ls, label=label)
            else:
                ax.plot(pmf.index, pmf.no_mask, color=NO_MASK[1], lw=1.8, ls='--', label=NO_MASK[0])
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ticks = range(0, limit+1, 2 if not col else 6)
            ax.set_xticks(ticks, [str(t) if t < limit else f'{limit}+' for t in ticks])
    # Set shared limits after both monkeys have contributed their observed peaks.
    for col in panels.T:
        peak = max(line.get_ydata().max() for ax in col for line in ax.lines)
        col[0].set_ylim(0., peak * 1.08)
    for f, first, xlabel, filename in [(fig, axes[0], 'Contrast', 'accuracy'),
                                       (dist, panels[0], 'Number of fixations', 'fixation_counts')]:
        legend = {line.get_label(): line for ax in first[:2] for line in ax.lines}
        f.legend(legend.values(), legend.keys(), loc='upper center', frameon=False, ncol=len(legend))
        f.supxlabel(xlabel, fontsize=11)
        f.tight_layout(rect=(0, .02, 1, .95))
        for ext in ('png', 'pdf'):
            f.savefig(output / f'{filename}.{ext}', dpi=180)
        plt.close(f)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    output = SINGLE / 'summary'
    paths = output / 'validation.csv', output / 'fixation_counts.csv'
    if args.plot_only:
        data, counts = [pd.read_csv(p, dtype={'condition':str}) for p in paths]
    else:
        results = [compare(m, 'cuda') for m in ('xixi','yaya')]
        data, counts = [pd.concat(frames, ignore_index=True) for frames in zip(*results)]
        output.mkdir(exist_ok=True)
        for frame, path in zip((data,counts), paths):
            frame.to_csv(path, index=False)
        export_parameters(data, output)
        metrics = [*ACCURACIES, 'score', 'count_tv']
        mask = data[data.fit != 'no_mask'].set_index(['monkey', 'condition', 'fit'])[metrics]
        delta = mask.xs('independent', level='fit') - mask.xs('pooled', level='fit')
        delta.to_csv(output / 'independent_minus_joint.csv')
        print(delta.groupby(level='monkey').mean().to_string())
    plot(data, counts, output)


if __name__ == '__main__':
    main()
