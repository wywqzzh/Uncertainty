"""Compare observed chosen-path rewards with the fitted acceptance threshold."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from scripts.descriptive.bayesian_dynamic_decision.common import DATASET_PATHS, select_trials
from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.common import (
    CONFIRMATION_OUTPUT, load_model,
)


def reward_summary(rewards, threshold):
    return dict(trials=len(rewards), chosen_reward_mean=float(rewards.mean()),
                chosen_reward_sd=float(rewards.std(ddof=1)),
                chosen_reward_median=float(np.median(rewards)),
                threshold=threshold, mean_minus_threshold=float(rewards.mean() - threshold),
                fraction_at_least_threshold=float((rewards >= threshold).mean()))


def plot_acceptance(table, threshold, smoothing, output):
    """Show the reward kernel and its value at each observed condition mean."""
    selected = table[(table.subset == 'all') & (table.dataset != 'pooled_trials')].copy()
    selected['acceptance_at_mean'] = expit((selected.chosen_reward_mean - threshold) / smoothing)
    selected['reward_smoothing'] = smoothing
    selected.to_csv(output / 'acceptance_at_mean_reward.csv', index=False)
    colors = ['#222222', '#0072B2', '#009E73', '#E69F00', '#CC79A7']
    labels = ['Unmasked' if c == 'reference' else f'c={c}' for c in selected.contrast]
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42})
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
    reward = np.linspace(3, 18, 1500)
    acceptance = expit((reward - threshold) / smoothing)
    for axis in axes:
        axis.plot(reward, acceptance, color='#555555', lw=2)
        axis.set_xlabel('Path reward (sum of 3 nodes)')
        axis.grid(axis='y', color='#eeeeee')
    axes[0].set(title='Reward acceptance function', xlim=(3, 18), ylim=(-.025, 1.045),
                ylabel=r'$f(R)=\sigma((R-A)/\delta)$')
    axes[0].axvline(threshold, color='#888888', ls='--', lw=1)
    axes[0].scatter([threshold], [.5], color='#555555', s=20)
    axes[0].text(threshold + .3, .43, f'A = {threshold:.4f}\n' + r'$\delta$' + f' = {smoothing:g} (fixed)')
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    means = selected.chosen_reward_mean.to_numpy()
    values = selected.acceptance_at_mean.to_numpy()
    xspan = np.ptp(means)
    yspan = 1. - values.min()
    axes[1].set(title='At each condition mean (zoom)',
                xlim=(means.min() - .2*xspan, means.max() + .2*xspan),
                ylim=(values.min() - .35*yspan, 1. + .1*yspan), ylabel=r'$f(\overline{R}_{\mathrm{chosen}})$')
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=3))
    positions = [(.57, .47), (.36, .77), (.10, .57), (.32, .30), (.32, .08)]
    for row, label, color, position in zip(selected.itertuples(), labels, colors, positions):
        for axis in axes:
            axis.scatter(row.chosen_reward_mean, row.acceptance_at_mean, s=32,
                         color=color, edgecolor='white', linewidth=.6, zorder=4)
        axes[0].plot([], [], 'o', color=color, label=label, ms=5)
        axes[1].annotate(f'{label}: R = {row.chosen_reward_mean:.3f}\n'
                         f'f(R) = {100*row.acceptance_at_mean:.5f}%',
                         xy=(row.chosen_reward_mean, row.acceptance_at_mean),
                         xytext=position, textcoords='axes fraction', color=color,
                         fontsize=9, va='bottom',
                         arrowprops=dict(arrowstyle='-', color=color, lw=.8))
    axes[0].legend(loc='lower right', frameon=False)
    for suffix in ('png', 'pdf'):
        figure.savefig(output / f'acceptance_function_chosen_rewards.{suffix}', dpi=220)
    plt.close(figure)
    print(selected[['contrast', 'chosen_reward_mean', 'acceptance_at_mean']].to_string(index=False))


def summarize(checkpoint, output):
    model, geometry, record = load_model(checkpoint)
    threshold = float(model.reward_threshold.detach())
    joint = record['config']['model']['joint_contrast']
    rows = []
    pooled = {subset: [] for subset in ('all', 'train', 'validation')}
    for dataset, contrast in zip(joint['datasets'], joint['contrasts']):
        frame = select_trials(joblib.load(DATASET_PATHS[dataset]), dataset,
                              record['config']['data']['yaya_reveal_radius'])
        nodes = np.stack(frame.node_values)
        paths = np.stack(frame.chosen_path).astype(int)
        rewards = np.take_along_axis(nodes, paths - 1, axis=1).sum(axis=1)
        np.testing.assert_array_equal(rewards, frame.chosen_path_value.to_numpy())
        assert np.isin(nodes, model.belief.value_levels.detach().cpu().numpy()).all()
        assert (paths[:, None, :] == geometry.paths[None]).all(-1).any(-1).all()
        for subset in pooled:
            selected = np.ones(len(frame), dtype=bool) if subset == 'all' else (
                frame.trial_uid.isin(record['split'][dataset][subset]).to_numpy())
            values = rewards[selected]
            pooled[subset].append(values)
            rows.append(dict(dataset=dataset, contrast=contrast, subset=subset,
                             **reward_summary(values, threshold)))
    for subset, parts in pooled.items():
        rows.append(dict(dataset='pooled_trials', contrast='all', subset=subset,
                         **reward_summary(np.concatenate(parts), threshold)))
    table = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / 'chosen_reward_summary.csv', index=False)
    plot_acceptance(table, threshold, model.reward_smoothing, output)
    metadata = dict(checkpoint=str(checkpoint), best_epoch=record['best_epoch'],
                    threshold=threshold, definition='Sum of the three chosen node values, range 3..18',
                    reward_smoothing=model.reward_smoothing,
                    plotted_quantity='sigmoid((condition mean chosen reward - A)/delta), not E[f(R)] or posterior q',
                    filtering='Same legal trials and filters as fitting',
                    note='All includes held-out trials for observed descriptive statistics only; no predictions or fitting.',
                    equal_condition_mean={subset: float(table.loc[
                        (table.subset == subset) & (table.dataset != 'pooled_trials'),
                        'chosen_reward_mean'].mean()) for subset in pooled})
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(table.to_string(index=False))
    print(json.dumps(metadata, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path,
                        default=CONFIRMATION_OUTPUT / 'xixi_bhv/forgetting/joint_seed-1234.joblib')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or args.checkpoint.parent / 'diagnosis/chosen_reward'
    summarize(args.checkpoint, output)


if __name__ == '__main__':
    main()
