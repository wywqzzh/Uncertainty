"""Summarize the three retained sampled-update fits per monkey on VALIDATION."""
from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import PercentFormatter

from scripts.descriptive.bayesian_dynamic_decision.common import ROOT
from scripts.descriptive.tree_history_search.plot_stop_a3 import (
    ACCURACIES, CONDITIONS, configure_plots, plot_report,
)
from scripts.descriptive.tree_history_search.plot_independent_fixation import plot_weights
from scripts.descriptive.tree_history_search.plot_independent_observation import plot_observation
from scripts.descriptive.tree_history_search.report_independent import export_parameters
from scripts.descriptive.tree_history_search.report_stop_a3 import FITS, gather, read_tables
from matplotlib import pyplot as plt


SUMMARY = FITS / 'summary'
MONKEYS = ('xixi', 'yaya')
GROUPS = {'No mask': ('no_mask', 'no_mask'), '1': ('c1', 'independent')}
COLOR = '#067767'


def summarize(*, plot_only=False, fits=FITS):
    """Use exactly one policy per dataset, with the low-contrast checkpoint shared."""
    rows, distributions = [], []
    for monkey in MONKEYS:
        output = fits / f'summary_{monkey}'
        results = read_tables(output) if plot_only else gather('cuda', output, monkey, fits=fits)
        plot_report(results, output, monkey)
        for c in CONDITIONS:
            table, _, pmf = results[c]
            row = table.loc['A3']
            group, mode = GROUPS.get(c, ('mask', 'low_joint'))
            path = fits / monkey / group / 'fit.joblib'
            fit = joblib.load(path)
            name = row.dataset
            assert fit['monkey'] == monkey and name in fit['split']
            assert len(fit['split']) == (3 if mode == 'low_joint' else 1)
            assert fit['best_epoch'] == row.best_epoch
            metrics = fit['final_by_condition'][name]
            for key, val in metrics.items():
                np.testing.assert_allclose(row[key], val, rtol=0., atol=1e-10)
            fields = ['alpha', 'penalty', 'retention', 'q_near', 'a_far', 'gamma',
                      'stop_bias', 'policy_confirmation_weight', 'path_confirmation_weight',
                      'count_weight', 'q1', 'observed_mean', 'mean_count', 'count_tv', 'truncation']
            rows.append(dict(monkey=monkey, condition=c, fit=mode, dataset=name,
                             checkpoint=str(path.relative_to(ROOT)), train_trials=len(fit['split'][name]['train']),
                             validation_trials=row.trials, fixations=row.fixations, best_epoch=fit['best_epoch'],
                             **metrics, **row[fields].to_dict()))
            distributions.append(pmf[['observed', 'A3']].rename_axis('count').reset_index()
                                 .assign(monkey=monkey, condition=c))
    chosen = pd.DataFrame(rows)
    assert len(chosen) == chosen.dataset.nunique() == 10 and chosen.checkpoint.nunique() == 6
    counts = pd.concat(distributions, ignore_index=True)
    summary = fits / 'summary'
    summary.mkdir(exist_ok=True)
    chosen.to_csv(summary / 'validation.csv', index=False)
    export_parameters(chosen, summary)
    counts.to_csv(summary / 'fixation_counts.csv', index=False)
    return chosen, counts


def plot(metrics, counts, *, summary=SUMMARY):
    configure_plots()
    fig, axes = plt.subplots(2, 4, figsize=(14.2, 6.1), sharey='col', sharex=True)
    dist, panels = plt.subplots(2, 5, figsize=(16, 6.4), sharey='col', sharex='col')
    for i, monkey in enumerate(MONKEYS):
        data = metrics[metrics.monkey == monkey].set_index('condition').loc[CONDITIONS]
        for col, (metric, label) in enumerate(ACCURACIES.items()):
            ax = axes[i, col]
            if not i:
                ax.set_title(label)
            ax.plot(range(5), data[metric], marker='o', color=COLOR, lw=1.9)
            ax.set_xticks(range(5), CONDITIONS)
            ax.margins(x=.11, y=.17)
            ax.tick_params(axis='x', labelsize=9)
        for col, c in enumerate(CONDITIONS):
            ax = panels[i, col]
            if not i:
                ax.set_title(f'Contrast {c}' if col else c)
            sub = counts[(counts.monkey == monkey) & (counts.condition == c)]
            limit = 24 if col else 10
            pmf = sub.groupby(sub['count'].clip(upper=limit)).sum(numeric_only=True)
            ax.plot(pmf.index, pmf.observed, color='#22252a', label='Observed', lw=2)
            ax.plot(pmf.index, pmf.A3, color=COLOR, linestyle='--', label='Sampled update', lw=2)
            ticks = range(0, limit+1, 6 if col else 2)
            ax.set_xticks(ticks, [str(t) if t < limit else f'{limit}+' for t in ticks])
        for row in (axes[i], panels[i]):
            row[0].set_ylabel(monkey.capitalize(), weight='bold')
            for ax in row:
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for column in panels.T:
        peak = max(line.get_ydata().max() for ax in column for line in ax.lines)
        column[0].set_ylim(0, 1.08 * peak)
    dist.legend(*panels[0, 0].get_legend_handles_labels(), loc='upper center', ncol=2, frameon=False)
    for f, xlabel, name in [(fig, 'Contrast', 'accuracy'), (dist, 'Number of fixations', 'fixation_counts')]:
        f.supxlabel(xlabel, fontsize=11)
        f.tight_layout(rect=(0, .02, 1, .94 if f is dist else 1.))
        for ext in ('png', 'pdf'):
            f.savefig(summary / f'{name}.{ext}', dpi=190)
        plt.close(f)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plot-only', action='store_true', help='Use existing validation tables without GPU replay')
    parser.add_argument('--fits', type=Path, default=FITS, help='Root containing both monkeys and all retained fits')
    args = parser.parse_args()
    fits = args.fits.resolve()
    summary = fits / 'summary'
    torch.set_num_threads(1)
    plot(*summarize(plot_only=args.plot_only, fits=fits), summary=summary)
    plot_observation(summary)
    plot_weights(summary)
