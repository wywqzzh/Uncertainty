"""Paired validation of sampled and expected belief updates with the same unit weights."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from scripts.descriptive.paired_updates.compare_weights import KEYS, VALUES, plot_counts
from scripts.descriptive.paired_updates.fit import UNIT_OUTPUT, EXPECTED_OUTPUT, CHOICES, GROUPS, fit_dir
from scripts.descriptive.paired_updates.report import CONDITIONS, LABELS, save


def check_pair(sampled, expected):
    for field in (
        'split',
        'init_seed',
        'selection_seed',
        'replay_seeds',
        'parameter_count',
        'epochs',
        'monkey',
        'group',
    ):
        assert sampled[field] == expected[field], field
    assert sampled['method'] == 'sampled' and expected['method'] == 'expected'
    assert sampled['initial_state_dict'].keys() == expected['initial_state_dict'].keys()
    for key, value in sampled['initial_state_dict'].items():
        np.testing.assert_array_equal(value, expected['initial_state_dict'][key])
    configs = []
    for record, draws in [(sampled, (8, 64, 1024)), (expected, (0, 0, 0))]:
        cfg = record['config']
        training = dict(cfg['training'])
        assert training['terminal_weight'] == training['choice_weight'] == 1
        assert tuple(training.pop(key) for key in ('train_draws', 'selection_draws', 'final_draws')) == draws
        configs.append(dict(cfg, training=training, model=dict(cfg['model'], kind=None)))
    assert configs[0] == configs[1]
    for name, row in expected['final_by_condition'].items():
        for key in ('score', 'choice_nll', 'stopping_time_nll', 'fixation_nll'):
            np.testing.assert_allclose(
                row[key], expected['condition_validation'][name][key], atol=1e-10, rtol=0
            )


def plot_comparison(table, out):
    metrics = [
        ('score', 'Combined score'),
        ('fixation_top1', 'Next fixation'),
        ('choice_top1', 'Path choice'),
        ('terminal_stop_top1', 'Terminal STOP'),
        ('count_tv', 'Fixation count TV'),
        ('q1', 'Observation q(1)'),
    ]
    names = ['Path mean & entropy', 'Depth weights', 'Node weights']
    fig, axes = plt.subplots(3, 6, figsize=(20, 9), sharex=True, sharey='col')
    for i, scope in enumerate(CHOICES):
        axes[i, 0].set_ylabel(names[i], weight='bold')
        for j, (metric, title) in enumerate(metrics):
            ax = axes[i, j]
            if not i:
                ax.set_title(title, weight='bold', pad=9)
            for monkey, color, marker in [('xixi', '#265998', 'o'), ('yaya', '#BA5019', 's')]:
                for method, label, ls in [('sampled', 'K=8', '--'), ('expected', 'Expected', '-')]:
                    subset = table[
                        (table.monkey == monkey) & (table.method == method) & (table.scope == scope)
                    ]
                    vals = subset.set_index('contrast').loc[CONDITIONS, metric]
                    ax.plot(
                        np.arange(5),
                        vals,
                        color=color,
                        marker=marker,
                        ms=5,
                        mfc='white' if ls == '--' else color,
                        ls=ls,
                        lw=1.65,
                        label=f'{monkey.capitalize()} · {label}',
                    )
            ax.set_xticks(np.arange(5), LABELS, fontsize=8)
            ax.set_xlim(-0.52, 4.38)
            ax.margins(y=0.11)
            if metric != 'score':
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), ncol=4, frameon=False, loc='upper center', fontsize=11
    )
    fig.subplots_adjust(left=0.048, right=0.99, wspace=0.28, hspace=0.19, top=0.895, bottom=0.07)
    save(fig, out, 'update_comparison')


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=EXPECTED_OUTPUT)
    root = p.parse_args().output
    out = root / 'choice_comparison'
    sources = [('sampled', UNIT_OUTPUT), ('expected', root)]
    for monkey in ('xixi', 'yaya'):
        for group in GROUPS:
            for scope in CHOICES:
                check_pair(
                    *(
                        joblib.load(fit_dir(base, method, monkey, group, scope) / 'fit.joblib')
                        for method, base in sources
                    )
                )
    data = []
    for offset, (method, base) in enumerate(sources):
        df = pd.read_csv(base / 'choice_comparison/validation.csv', dtype={'contrast': str})
        df['method'] = method
        df['model'] = df.scope.map({s: 11 + 3 * offset + i for i, s in enumerate(CHOICES)})
        assert len(df) == 30 and not df.duplicated(KEYS).any()
        data.append(df.sort_values(KEYS).reset_index(drop=True))
    before, after = data
    same = KEYS + ['trials', 'fixations', 'parameter_count', 'observed_mean']
    pd.testing.assert_frame_equal(before[same], after[same])
    diff = after[KEYS].copy()
    diff[VALUES] = after[VALUES] - before[VALUES]
    diff.to_csv(out / 'expected_minus_sampled.csv', index=False)
    merged = pd.concat(data, ignore_index=True)
    overall = merged.groupby(['model', 'method', 'scope'])[VALUES].mean()
    print(overall.round(5).to_string())
    overall.to_csv(out / 'update_comparison.csv')
    merged.to_csv(out / 'update_conditions.csv', index=False)
    plot_comparison(merged, out)
    plot_counts(root, after, out, expected=True)


if __name__ == '__main__':
    main()
