"""Audit the K=8 loss ablation and compare paired validation results with model 6."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from analysis.comparison.paired import CONDITIONS, LABELS, METRICS, save
from uncertainty.experiments.registry import OUTPUT
from uncertainty.experiments.registry import STANDARD as REFERENCE
from uncertainty.experiments.registry import UNIT_OUTPUT, fit_dir

KEYS = ['monkey', 'group', 'scope', 'dataset', 'contrast']
VALUES = METRICS + ['mean_count', 'observed_mean', 'full_trial_nll', 'q1', 'retention']
COLORS = {'Model 6': '#475569', 'K=8  ×2': '#C45C26', 'K=8  ×1': '#007C77'}


def audit_runs(latest):
    timing = []
    for monkey in ('xixi', 'yaya'):
        for group in ('low', 'no_mask', 'c1'):
            part = 'no_mask' if group == 'no_mask' else 'mask'
            ref = joblib.load(REFERENCE / monkey / part / 'node_weights/fit.joblib')
            for scope in ('path', 'depth', 'node'):
                old, new = [
                    joblib.load(fit_dir(folder, 'sampled', monkey, group, scope) / 'fit.joblib')
                    for folder in (OUTPUT, latest)
                ]
                for field in (
                    'split',
                    'init_seed',
                    'selection_seed',
                    'replay_seeds',
                    'parameter_count',
                    'epochs',
                ):
                    assert old[field] == new[field], field
                for dataset, split in new['split'].items():
                    for subset in ('train', 'validation'):
                        assert split[subset] == ref['split'][dataset][subset]
                for key, x in old['initial_state_dict'].items():
                    np.testing.assert_array_equal(x, new['initial_state_dict'][key])
                for run, expected in [(old, 2), (new, 1)]:
                    cfg = run['config']['training']
                    assert cfg['terminal_weight'] == cfg['choice_weight'] == expected
                a, b = old['config']['training'], new['config']['training']
                assert {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} == {
                    'objective',
                    'terminal_weight',
                    'choice_weight',
                }
                timing.append(
                    dict(
                        monkey=monkey,
                        group=group,
                        scope=scope,
                        old_seconds=old['fit_seconds'],
                        new_seconds=new['fit_seconds'],
                        speedup=old['fit_seconds'] / new['fit_seconds'],
                    )
                )
    return pd.DataFrame(timing)


def plot_node(before, after, ref, out):
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.6), sharey='col')
    metrics = [
        ('score', 'Combined score'),
        ('stopping_time_nll', 'Stopping time NLL'),
        ('terminal_stop_top1', 'Terminal STOP'),
        ('choice_top1', 'Path choice'),
    ]
    for i, monkey in enumerate(('xixi', 'yaya')):
        axes[i, 0].set_ylabel(monkey.capitalize(), weight='bold')
        for j, (key, title) in enumerate(metrics):
            ax = axes[i, j]
            if not i:
                ax.set_title(title, weight='bold', pad=10)
            for label, data, marker, ls in zip(
                COLORS, [ref, before, after], ['s', '^', 'o'], [':', '--', '-']
            ):
                vals = data[(data.monkey == monkey) & (data.scope == 'node')].set_index('dataset')[key]
                order = (
                    after[(after.monkey == monkey) & (after.scope == 'node')]
                    .set_index('contrast')
                    .loc[CONDITIONS, 'dataset']
                )
                ax.plot(
                    range(5),
                    vals.loc[order],
                    marker=marker,
                    ls=ls,
                    lw=1.9,
                    ms=5,
                    label=label,
                    color=COLORS[label],
                )
            ax.set_xticks(range(5), LABELS, fontsize=8.5)
            ax.set_xlim(-0.44, 4.32)
            ax.margins(y=0.15)
            ax.grid(axis='y', alpha=0.2)
            ax.spines[['right', 'top']].set_visible(False)
            if j >= 2:
                ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), loc='upper center', ncol=3, frameon=False, fontsize=11
    )
    fig.subplots_adjust(left=0.057, right=0.99, wspace=0.26, hspace=0.24, top=0.86, bottom=0.07)
    save(fig, out, 'node_vs_model6')


def plot_counts(latest, df, out, *, expected=False):
    sources = (
        [(UNIT_OUTPUT, 'sampled', 'Sampled K=8'), (latest, 'expected', 'Expected')]
        if expected
        else [(OUTPUT, 'sampled', 'K=8  ×2'), (latest, 'sampled', 'K=8  ×1')]
    )
    fig, axes = plt.subplots(2, 5, figsize=(16, 6.6), sharex=True, sharey='col')
    for i, monkey in enumerate(('xixi', 'yaya')):
        axes[i, 0].set_ylabel(monkey.capitalize() + '\nProbability', weight='bold')
        node = df[(df.monkey == monkey) & (df.scope == 'node')].set_index('contrast')
        for j, contrast in enumerate(CONDITIONS):
            row = node.loc[contrast]
            ax = axes[i, j]
            if not i:
                ax.set_title('No mask' if not j else 'c = ' + contrast, weight='bold')
            data = []
            for folder, method, _ in sources:
                p = fit_dir(folder, method, monkey, row.group, 'node') / 'validation' / row.dataset
                with np.load(p / 'simulation.npz') as sim:
                    data.append(sim['lengths'].ravel())
            observed = joblib.load(p / 'predictions.joblib')['lengths']
            for x, name, col, ls in zip(
                [observed] + data,
                ['Observed', sources[0][2], sources[1][2]],
                ['#1C242C', COLORS['K=8  ×2'], COLORS['K=8  ×1']],
                ['-', '--', '-'],
            ):
                pmf = np.bincount(x, minlength=21) / x.size
                # Pool, never drop, the long tail.
                ax.plot(range(21), np.r_[pmf[:20], pmf[20:].sum()], color=col, ls=ls, lw=1.8, label=name)
            ax.set_xticks([0, 5, 10, 15, 20], ['0', '5', '10', '15', '20+'])
            ax.set_ylim(0, max(ax.get_ylim()[1], 1.09 * max(max(line.get_ydata()) for line in ax.lines)))
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(axis='y', alpha=0.16)
    fig.subplots_adjust(left=0.059, right=0.99, wspace=0.28, hspace=0.13, top=0.86, bottom=0.11)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), loc='upper center', ncol=3, frameon=False, fontsize=11
    )
    fig.supxlabel('Fixation count')
    save(fig, out, 'node_counts')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=UNIT_OUTPUT)
    latest = parser.parse_args().output
    out = latest / 'choice_comparison'
    timing = audit_runs(latest)
    timing.to_csv(out / 'timing.csv', index=False)
    before, after = [
        pd.read_csv(p / 'choice_comparison/validation.csv', dtype={'contrast': str})
        for p in (OUTPUT, latest)
    ]
    for key in KEYS + ['trials', 'fixations', 'observed_mean']:
        np.testing.assert_array_equal(before[key], after[key])
    ref = (
        pd.read_csv(REFERENCE / 'summary/validation_conditions.csv')
        .query("model=='node_weights'")
        .rename(columns={'selection_score': 'score', 'stopping_time_nll_mean': 'stopping_time_nll'})
        .assign(scope='node')
    )
    diff = after[KEYS].copy()
    diff[VALUES] = after[VALUES] - before[VALUES]
    diff.to_csv(out / 'change_unit_minus_double.csv', index=False)
    overall = (
        pd.concat([before.assign(weight=2), after.assign(weight=1)])
        .groupby(['scope', 'weight'])[VALUES]
        .mean()
    )
    overall.to_csv(out / 'loss_comparison.csv')
    print(overall.round(5).to_string())
    print(
        'Relative throughput from saved training times', timing.old_seconds.sum() / timing.new_seconds.sum()
    )
    plot_node(before, after, ref, out)
    plot_counts(latest, after, out)


if __name__ == '__main__':
    main()
