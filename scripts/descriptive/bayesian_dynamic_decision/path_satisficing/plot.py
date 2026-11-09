"""Training and acceptability figures; shared prediction/count figure style."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

from scripts.descriptive.bayesian_dynamic_decision.path_confidence.plot import (
    COLORS, METRICS, TITLES, plot_count_summary, plot_counts, plot_observation_summary,
    plot_predictions, style,
)
from scripts.descriptive.bayesian_dynamic_decision.plot import save


def plot_history(record, output):
    history = record['history']
    epochs = [row['epoch'] for row in history]
    validation = [row for row in history if 'validation' in row]
    valid_epochs = [row['epoch'] for row in validation]
    figure, axes = plt.subplots(2, 4, figsize=(17, 7.5), layout='constrained')
    axes[0, 0].plot(epochs, [row['train_objective'] for row in history], color=COLORS[3])
    axes[0, 0].set(title='Training objective', ylabel='Loss')
    for key, label, color in zip(('selection_score', 'fixation_nll_mean', 'stopping_time_nll_mean', 'choice_nll_mean'),
                                ('Total', 'Fixation', 'STOP', 'Choice'), COLORS):
        axes[0, 1].plot(valid_epochs, [row['validation'][key] for row in validation], color=color, label=label)
    axes[0, 1].set(title='Validation prediction', ylabel='NLL')
    for key, label, color in zip(METRICS, TITLES, COLORS):
        axes[0, 2].plot(valid_epochs, [row['validation'][key] for row in validation], color=color, label=label)
    axes[0, 2].set(title='Validation accuracy', ylabel='Accuracy', ylim=(0, 1))
    axes[0, 2].yaxis.set_major_formatter(PercentFormatter(1))
    for condition, (label, color) in enumerate(zip(record['config']['model']['joint_contrast']['contrasts'], COLORS)):
        axes[0, 3].plot(epochs, [row['gamma'][condition] for row in history], color=color, label=label)
    axes[0, 3].set(title='Observation decay', ylabel='Gamma')
    axes[1, 0].plot(epochs, [row['reward_threshold'] for row in history], color=COLORS[1])
    axes[1, 0].set(title='Reward criterion', ylabel='Reward')
    axes[1, 1].plot(epochs, [row['stop_boundary'] for row in history], color=COLORS[3])
    axes[1, 1].set(title='STOP boundary', ylabel='Log odds')
    for key, color in zip(('stop_temperature', 'choice_temperature'), COLORS[1:3]):
        axes[1, 2].plot(epochs, [row[key] for row in history], color=color, label=key.replace('_', ' ').capitalize())
    axes[1, 2].set(title='Decision parameters', ylabel='Parameter')
    for key, label, color in zip(('q_near', 'a_far', 'memory_retention'), ('q near', 'a far', 'Retention'), COLORS):
        if key in history[0]:
            axes[1, 3].plot(epochs, [row[key] for row in history], color=color, label=label)
    axes[1, 3].set(title='Belief parameters', ylim=(0, 1.05))
    style(axes)
    for axis in axes.flat:
        axis.axvline(record['best_epoch'], color='gray', ls=':', lw=1)
        axis.set_xlabel('Epoch')
        if axis.get_legend_handles_labels()[0]:
            axis.legend(frameon=False, fontsize=8, loc='best')
    save(figure, Path(output) / '1.1_training.png')


def plot_accuracy_summary(table, output):
    figure, axes = plt.subplots(1, 4, figsize=(16, 4), layout='constrained')
    colors = {'Path satisficing': COLORS[1], 'Path confidence': COLORS[3], 'F8-8 DDM': COLORS[2]}
    lines = {'Path satisficing': '-', 'Path confidence': '--', 'F8-8 DDM': ':'}
    for axis, key, title in zip(axes, METRICS, TITLES):
        for name, rows in table.groupby('model', sort=False):
            axis.plot(np.arange(len(rows)), rows[key], marker='o', ms=4, ls=lines[name],
                      color=colors[name], label=name)
        labels = table.drop_duplicates('contrast')['contrast'].tolist()
        axis.set_xticks(np.arange(len(labels)), labels, rotation=30)
        axis.set(title=title, xlabel='Contrast', ylabel='Accuracy')
    style(axes, probability=True)
    axes[0].legend(frameon=False, fontsize=8, loc='lower left')
    save(figure, Path(output) / '1.2_test_accuracy.png')


def plot_evidence(details, trials, geometry, boundary, output):
    order = np.argsort(trials.lengths, kind='stable')
    examples = order[np.linspace(0, len(order) - 1, 6).astype(int)]
    figure, axes = plt.subplots(2, 3, figsize=(13, 7), layout='constrained', sharey=True)
    for axis, index in zip(axes.flat, examples):
        length = int(trials.lengths[index])
        steps = np.arange(length + 1)
        evidence = details['path_evidence'][index, :length + 1]
        chosen = np.flatnonzero(np.all(trials.chosen_paths[index] == geometry.paths, axis=1))[0]
        for path in range(8):
            axis.plot(steps, evidence[:, path], color='#bbbbbb', lw=.8, marker='.', ms=2)
        axis.plot(steps, evidence[:, chosen], 'o-', color=COLORS[3], lw=2, ms=3, label='Chosen path')
        axis.plot(steps, evidence.max(-1), 'o--', color=COLORS[1], lw=1.5, ms=3, label='Highest evidence')
        axis.axhline(boundary, color='black', ls=':', lw=1, label='STOP boundary')
        axis.set(title=f'Trial {trials.trial_ids[index]} · T={length}', xlabel='Completed fixations',
                 ylabel='Path evidence (log odds)')
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        if length == 0:
            axis.set_xlim(-.2, .2)
            axis.set_xticks([0])
    axes[0, 0].legend(frameon=False, fontsize=8, loc='best')
    style(axes)
    save(figure, Path(output) / '4.1_path_evidence.png')
