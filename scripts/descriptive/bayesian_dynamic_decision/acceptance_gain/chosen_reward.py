"""Describe chosen rewards and the learned acceptance function; no fitting."""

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

from scripts.descriptive.bayesian_dynamic_decision.common import DATASET_PATHS, select_trials
from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.common import OUTPUT, load_model
from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.plot import plt, COLORS, style, save


def summarize(checkpoint, output):
    model, geometry, record = load_model(checkpoint)
    smoothing = float(model.reward_smoothing.detach())
    joint = record['config']['model']['joint_contrast']
    rows = []
    for condition, (dataset, contrast) in enumerate(zip(joint['datasets'], joint['contrasts'])):
        frame = select_trials(joblib.load(DATASET_PATHS[dataset]), dataset,
                              record['config']['data']['yaya_reveal_radius'])
        nodes = np.stack(frame.node_values)
        paths = np.stack(frame.chosen_path).astype(int)
        rewards = np.take_along_axis(nodes, paths - 1, axis=1).sum(axis=1)
        np.testing.assert_array_equal(rewards, frame.chosen_path_value.to_numpy())
        threshold = float(model.condition_threshold(condition).detach())
        for subset in ('all', 'train', 'validation'):
            selected = np.ones(len(frame), dtype=bool) if subset == 'all' else (
                frame.trial_uid.isin(record['split'][dataset][subset]).to_numpy())
            values = rewards[selected]
            rows.append(dict(dataset=dataset, contrast=contrast, subset=subset, trials=len(values),
                chosen_reward_mean=float(values.mean()), chosen_reward_sd=float(values.std(ddof=1)),
                threshold=threshold, delta=smoothing,
                acceptance_at_mean=float(expit((values.mean()-threshold)/smoothing)),
                mean_acceptance=float(expit((values-threshold)/smoothing).mean())))
    table = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / 'chosen_reward_summary.csv', index=False)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    reward = np.linspace(3, 18, 501)
    selected = table[table.subset == 'all']
    for row, color in zip(selected.itertuples(), COLORS):
        label = 'Unmasked' if row.contrast == 'reference' else f'c={row.contrast}'
        axes[0].plot(reward, expit((reward-row.threshold)/smoothing), color=color, label=label)
        axes[0].scatter(row.chosen_reward_mean, row.acceptance_at_mean, color=color, s=25)
    axes[0].set(xlabel='Path reward', ylabel='Acceptance', xlim=(3, 18), ylim=(0, 1.05))
    axes[0].legend(loc='lower right', frameon=False, fontsize=9)
    x = np.arange(len(selected))
    axes[1].plot(x, selected.chosen_reward_mean, 'o-', color='#333333', label='Mean chosen reward')
    axes[1].plot(x, selected.threshold, 'o--', color=COLORS[1], label='Reward criterion')
    axes[1].set_xticks(x, selected.contrast)
    axes[1].set(xlabel='Contrast', ylabel='Reward', ylim=(3, 18))
    axes[1].legend(loc='best', frameon=False, fontsize=9)
    style(axes)
    save(figure, output / 'acceptance_function_chosen_rewards.png')
    metadata = dict(checkpoint=str(checkpoint), best_epoch=record['best_epoch'], delta=smoothing,
        definition='Sum of three chosen node values, range 3..18',
        note='Observed descriptive statistics only; no model TEST predictions or fitting. '
             'The marker is f(mean reward), distinct from mean f(reward) and belief-based q.')
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(table.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path,
                        default=OUTPUT / 'xixi_bhv/forgetting/joint_seed-1234.joblib')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    summarize(args.checkpoint, args.output or args.checkpoint.parent / 'chosen_reward')


if __name__ == '__main__':
    main()
