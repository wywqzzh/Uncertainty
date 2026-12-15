"""Predictive accuracy, STOP components and paired fixation-count figures."""

from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, PercentFormatter

from analysis.prediction.baseline import matrix, observation_accuracy, row_normalized, save

COLORS = ['#333333', '#d55e00', '#009e73', '#0072b2', '#cc79a7']
METRICS = ('fixation_top1', 'stop_top1', 'terminal_stop_top1', 'choice_top1')
TITLES = ('Fixation top1', 'Overall STOP top1', 'Terminal STOP top1', 'Choice top1')


def plot_accuracy_summary(table, output, *, subset='test'):
    figure, axes = plt.subplots(1, 4, figsize=(16, 4), layout='constrained')
    for axis, key, title in zip(axes, METRICS, TITLES):
        axis.plot(np.arange(len(table)), table[key], marker='o', ms=4, color=COLORS[1])
        axis.set_xticks(np.arange(len(table)), table.contrast, rotation=30)
        axis.set(title=title, xlabel='Contrast', ylabel='Accuracy')
    style(axes, probability=True)
    save(figure, Path(output) / f'1.2_{subset}_accuracy.png')


def style(axes, *, probability=False):
    for axis in np.asarray(axes).flat:
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(axis='y', alpha=0.18)
        if probability:
            axis.set_ylim(0, 1)
            axis.yaxis.set_major_formatter(PercentFormatter(1))


def plot_predictions(metrics, dataset, output, *, subset='Test'):
    figure, axes = plt.subplots(2, 3, figsize=(15, 8), layout='constrained')
    figure.suptitle(dataset)
    style(axes[:1], probability=True)
    steps = np.arange(1, len(metrics['fixation_step_count']) + 1)
    axes[0, 0].plot(steps, metrics['fixation_step_top1'], 'o-', label='Top1', color=COLORS[3], ms=4)
    axes[0, 0].plot(steps, metrics['fixation_step_top2'], 'o-', label='Top2', color=COLORS[1], ms=4)
    axes[0, 0].axhline(1 / 14, color='gray', ls=':')
    axes[0, 0].set(title='Fixation prediction', xlabel='Fixation number', ylabel='Accuracy')
    axes[0, 0].legend(frameon=False, fontsize=9, loc='lower left', bbox_to_anchor=(0, 0.18))
    axes[0, 0].xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0, 1].plot(
        np.arange(len(metrics['stop_step_count'])), metrics['stop_step_top1'], 'o-', color=COLORS[2], ms=4
    )
    axes[0, 1].set(title='STOP prediction', xlabel='Completed fixations', ylabel='Accuracy')
    axes[0, 1].xaxis.set_major_locator(MaxNLocator(integer=True))
    values = [metrics[key] for key in METRICS]
    bars = axes[0, 2].bar(np.arange(4), values, color=[COLORS[3], COLORS[2], COLORS[4], COLORS[1]])
    axes[0, 2].bar_label(bars, labels=[f'{100 * v:.1f}' for v in values], padding=3, fontsize=9)
    axes[0, 2].set(title=f'{subset} accuracy', ylabel='Accuracy')
    axes[0, 2].set_xticks(np.arange(4), ['Fixation', 'STOP', 'Terminal\nSTOP', 'Choice'], fontsize=9)
    matrix(
        axes[1, 0],
        row_normalized(metrics['fixation_confusion']),
        'Fixation',
        'Predicted node',
        'Observed node',
    )
    matrix(
        axes[1, 1],
        row_normalized(metrics['stop_confusion']),
        'STOP',
        'Predicted',
        'Observed',
        labels=['Continue', 'STOP'],
    )
    matrix(
        axes[1, 2], row_normalized(metrics['choice_confusion']), 'Choice', 'Predicted path', 'Observed path'
    )
    save(figure, Path(output) / '1.1_prediction_diagnostics.png')


def plot_observation_summary(model, record, geometry, output):
    figure, axis = plt.subplots(figsize=(7, 4.5), layout='constrained')
    distance = np.linspace(0, geometry.distances.max(), 201)
    parameters = model.parameters_summary()
    labels = record['config']['model']['joint_contrast']['contrasts']
    near = np.broadcast_to(parameters['q_near'], (len(labels),))
    gammas = np.broadcast_to(parameters.get('gamma', np.nan), (len(labels),))
    for i, (label, gamma, q_near, color) in enumerate(zip(labels, gammas, near, COLORS)):
        value = observation_accuracy(distance, geometry.distances.max(), q_near, parameters['a_far'], gamma)
        axis.plot(distance, value, color=color, label=label, lw=2)
    axis.axhline(1 / 6, color='gray', ls=':')
    axis.set(title='Observation function', xlabel='Task distance', ylabel='q(d)', ylim=(0, 1.1))
    axis.set_yticks(np.linspace(0, 1, 6))
    axis.legend(frameon=False, fontsize=9)
    style([axis])
    save(figure, Path(output) / '2.1_observation_qd.png')


def count_distribution(counts, size):
    return np.bincount(counts, minlength=size) / len(counts)


def plot_counts(real, simulations, output):
    size = max(int(real.max()), max(int(values.max()) for values in simulations.values())) + 1
    x = np.arange(size)
    p = count_distribution(real, size)
    q = np.stack([count_distribution(values, size) for values in simulations.values()])
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    for axis, observed, predicted, title in (
        (axes[0], p, q, 'Fixation count distribution'),
        (axes[1], np.cumsum(p), np.cumsum(q, axis=1), 'Cumulative distribution'),
    ):
        axis.plot(x, observed, 'o-', color=COLORS[3], label='Real', ms=3)
        axis.plot(x, predicted.mean(0), 'o--', color=COLORS[1], label='Simulation', ms=3)
        axis.fill_between(x, predicted.min(0), predicted.max(0), color=COLORS[1], alpha=0.15)
        axis.set(title=title, xlabel='Fixation count', ylabel='Proportion')
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(frameon=False, fontsize=9)
    style(axes)
    save(figure, Path(output) / '3.1_fixation_count_distribution.png')
    return pd.DataFrame(
        dict(fixations=x, real=p, simulation=q.mean(0), simulation_min=q.min(0), simulation_max=q.max(0))
    )


def plot_count_summary(tables, contrasts, output):
    figure, axes = plt.subplots(
        1,
        len(tables),
        figsize=(max(6.8, 3.4 * len(tables)), 3.7),
        layout='constrained',
        sharex=True,
        sharey=True,
    )
    axes = np.atleast_1d(axes)
    for axis, (dataset, table), label in zip(axes, tables.items(), contrasts):
        axis.plot(table.fixations, table.real, 'o-', color=COLORS[3], ms=3, label='Real')
        axis.plot(table.fixations, table.simulation, 'o--', color=COLORS[1], ms=3, label='Simulation')
        axis.fill_between(
            table.fixations, table.simulation_min, table.simulation_max, color=COLORS[1], alpha=0.15
        )
        axis.set(title=label, xlabel='Fixation count')
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_ylabel('Proportion')
    axes[0].legend(frameon=False, fontsize=8)
    style(axes)
    save(figure, Path(output) / '3.1_fixation_counts.png')


def plot_history(record, output):
    history = record['history']
    valid = [row for row in history if 'validation' in row]
    epochs = [row['epoch'] for row in history]
    times = [row['epoch'] for row in valid]
    figure, axes = plt.subplots(2, 3, figsize=(14, 7), layout='constrained')
    axes[0, 0].plot(epochs, [row['train_objective'] for row in history])
    axes[0, 0].set(ylabel='Loss', title='Training objective')
    for key, label in zip(
        ('selection_score', 'fixation_nll_mean', 'stopping_time_nll_mean', 'choice_nll_mean'),
        ('Total', 'Fixation', 'STOP', 'Choice'),
    ):
        axes[0, 1].plot(times, [row['validation'][key] for row in valid], label=label)
    axes[0, 1].set(ylabel='NLL', title='Validation loss')
    for key, title in zip(METRICS, TITLES):
        axes[0, 2].plot(times, [row['validation'][key] for row in valid], label=title)
    axes[0, 2].set(title='Validation accuracy', ylim=(0, 1))
    for key in (
        'entropy_weight',
        'choice_temperature',
        'stop_bias',
        'policy_confirmation_weight',
        'path_confirmation_weight',
    ):
        if key in history[0]:
            axes[1, 0].plot(epochs, [row[key] for row in history], label=key.replace('_', ' '))
    axes[1, 0].set(title='Decision parameters')
    belief_keys = ['q_near', 'a_far', 'memory_retention']
    for key in belief_keys:
        if key not in history[0]:
            continue
        values = np.asarray([row[key] for row in history])
        if values.ndim == 2:
            for i, contrast in enumerate(record['config']['model']['joint_contrast']['contrasts']):
                label = key.replace('_', ' ')
                axes[1, 1].plot(epochs, values[:, i], label=f'{label} {contrast}')
        else:
            axes[1, 1].plot(epochs, values, label=key.replace('_', ' '))
    axes[1, 1].set(title='Belief parameters', ylim=(0, 1.05))
    if 'gamma' in history[0]:
        gammas = np.asarray([row['gamma'] for row in history])
        if gammas.ndim == 1:
            axes[1, 2].plot(epochs, gammas, label='Shared')
        else:
            for i, contrast in enumerate(record['config']['model']['joint_contrast']['contrasts']):
                axes[1, 2].plot(epochs, gammas[:, i], label=contrast)
        axes[1, 2].set(title='Observation decay', ylabel='Gamma')
    else:
        axes[1, 2].set_visible(False)
    for axis in axes.flat:
        axis.set_xlabel('Epoch')
        axis.axvline(record['best_epoch'], color='gray', lw=0.8, ls=':')
        if axis.get_legend_handles_labels()[0]:
            axis.legend(frameon=False, fontsize=8, loc='best')
    style(axes)
    save(figure, output / '1.1_training.png')
