"""Predictive accuracy, STOP components and paired fixation-count figures."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from scripts.descriptive.bayesian_dynamic_decision.plot import (
    matrix, observation_accuracy, row_normalized, save,
)

COLORS = ['#333333', '#d55e00', '#009e73', '#0072b2', '#cc79a7']
METRICS = ('fixation_top1', 'stop_top1', 'terminal_stop_top1', 'choice_top1')
TITLES = ('Fixation top1', 'Overall STOP top1', 'Terminal STOP top1', 'Choice top1')
CHOICE_COLORS = {'Original acceptance': '#777777', 'Mean - entropy': '#d55e00', 'GRU': '#222222'}


COMPONENTS = (('acceptance_term', 'Acceptance', COLORS[1], '-'),
              ('gain_term', 'Exploration gain', COLORS[3], '-'),
              ('confirmation_term', 'Confirmation', COLORS[4], '-'),
              ('bias_term', 'Bias', '#777777', ':'),
              ('stop_score', 'Total', '#222222', '--'))


def stop_components(details):
    return [item for item in COMPONENTS if item[0] in details]


def model_label(record):
    if 'experiment_label' in record:
        return record['experiment_label']
    return 'Shared A + shared delta'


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
    threshold = np.asarray([row['reward_threshold'] for row in history])
    if threshold.ndim == 2:
        for condition, (label, color) in enumerate(zip(record['config']['model']['joint_contrast']['contrasts'], COLORS)):
            axes[1, 0].plot(epochs, threshold[:, condition], color=color, label=label)
    else:
        axes[1, 0].plot(epochs, threshold, color=COLORS[1])
    axes[1, 0].set(title='Reward criterion', ylabel='Reward')
    axes[1, 1].plot(epochs, [row['stop_bias'] for row in history], color='#777777')
    axes[1, 1].set(title='STOP bias', ylabel='Log odds')
    for key, label, color in zip(('acceptance_weight', 'gain_weight', 'choice_temperature'),
                                ('Acceptance weight', 'Gain weight', 'Choice temperature'), COLORS):
        axes[1, 2].plot(epochs, [row[key] for row in history], color=color, label=label)
    if 'confirmation_weight' in history[0]:
        axes[1, 2].plot(epochs, [row['confirmation_weight'] for row in history],
                        color=COLORS[4], label='Confirmation weight')
    for key, color in (('reward_smoothing', '#8c564b'),):
        if key in history[0]:
            axes[1, 2].plot(epochs, [row[key] for row in history], color=color, label=key.replace('_', ' '))
    if 'choice_weight' in history[0]:
        axes[1, 2].plot(epochs, [row['choice_weight'] for row in history], color='#e377c2', label='Choice weight')
    axes[1, 2].set(title='Decision parameters', ylabel='Parameter', yscale='log')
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
    axes[1, 2].legend(frameon=False, fontsize=8, loc='center right', bbox_to_anchor=(.9, .6))
    save(figure, Path(output)/'1.1_training.png')


def plot_accuracy_summary(table, output, *, subset='test'):
    figure, axes = plt.subplots(1, 4, figsize=(16, 4), layout='constrained')
    for axis, key, title in zip(axes, METRICS, TITLES):
        axis.plot(np.arange(len(table)), table[key], marker='o', ms=4, color=COLORS[1])
        axis.set_xticks(np.arange(len(table)), table.contrast, rotation=30)
        axis.set(title=title, xlabel='Contrast', ylabel='Accuracy')
    style(axes, probability=True)
    save(figure, Path(output)/f'1.2_{subset}_accuracy.png')


def plot_validation_comparison(record, baseline, baseline_hazard, output):
    """Compare saved validation results without refitting or accessing TEST."""
    datasets = record['config']['model']['joint_contrast']['datasets']
    contrasts = record['config']['model']['joint_contrast']['contrasts']
    current_label = f"{model_label(record)} ({record['epochs']} epochs)"
    baseline_label = f"{model_label(baseline)} ({baseline['epochs']} epochs)"
    figure, axes = plt.subplots(1, 5, figsize=(18, 3.8), layout='constrained')
    rows = []
    for result, label, color in ((baseline, baseline_label, COLORS[3]), (record, current_label, COLORS[1])):
        metrics = result['validation']['conditions']
        for axis, key, title in zip(axes, (*METRICS, 'stopping_time_nll_mean'), (*TITLES, 'STOP NLL')):
            axis.plot(np.arange(len(datasets)), [metrics[name][key] for name in datasets],
                      'o-', ms=4, color=color, label=label)
            axis.set(title=title, xlabel='Contrast')
            axis.set_xticks(np.arange(len(datasets)), contrasts, rotation=30)
        for name, contrast in zip(datasets, contrasts):
            rows.append(dict(model=label, dataset=name, contrast=contrast,
                             **{key: value for key, value in metrics[name].items() if np.isscalar(value)}))
    style(axes[:4], probability=True)
    style(axes[4:])
    axes[0].set_ylabel('Accuracy')
    axes[4].set_ylabel('NLL / trial')
    axes[0].legend(frameon=False, fontsize=8, loc='best')
    output = Path(output)
    save(figure, output/'1.3_validation_comparison.png')
    pd.DataFrame(rows).to_csv(output/'validation_comparison.csv', index=False)

    current = pd.read_csv(output/'stop_components.csv')
    previous = pd.read_csv(baseline_hazard)
    figure, axes = plt.subplots(1, len(datasets), figsize=(17, 3.6), layout='constrained', sharey=True)
    for axis, dataset, contrast in zip(axes, datasets, contrasts):
        new = current[current.dataset == dataset]
        old = previous[previous.dataset == dataset]
        axis.plot(new.time, new.observed_stop, 'o-', color='#222222', ms=3, label='Observed')
        axis.plot(old.time, old.predicted_stop, '--', color=COLORS[3], label=baseline_label)
        axis.plot(new.time, new.predicted_stop, '-', color=COLORS[1], label=current_label)
        axis.set(title=contrast, xlabel='Completed fixations')
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].set_ylabel('Conditional STOP probability')
    axes[0].legend(frameon=False, fontsize=8, loc='best')
    style(axes, probability=True)
    save(figure, output/'4.2_stop_comparison.png')


def plot_component_trials(details, trials, output):
    order = np.argsort(trials.lengths, kind='stable')
    examples = order[np.linspace(0, len(order)-1, 6).astype(int)]
    figure, axes = plt.subplots(2, 3, figsize=(13, 7), layout='constrained')
    for axis, index in zip(axes.flat, examples):
        length = int(trials.lengths[index])
        for key, label, color, line in stop_components(details):
            axis.plot(np.arange(length+1), details[key][index, :length+1], color=color,
                      ls=line, lw=1.5, marker='.', ms=3, label=label)
        axis.axhline(0., color='#aaaaaa', lw=.7)
        axis.set(title=f'Trial {trials.trial_ids[index]} · T={length}', xlabel='Completed fixations', ylabel='STOP logit')
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        if length == 0:
            axis.set_xlim(-.2, .2)
            axis.set_xticks([0])
    axes[0, 0].legend(frameon=False, fontsize=8, loc='best')
    style(axes)
    save(figure, Path(output)/'4.1_stop_components.png')


def plot_component_summary(datasets, contrasts, output):
    figure, axes = plt.subplots(2, len(datasets), figsize=(17, 7), layout='constrained')
    rows = []
    for column, ((dataset, (details, trials)), contrast) in enumerate(zip(datasets.items(), contrasts)):
        times = np.arange(min(13, int(trials.lengths.max())+1))
        current = []
        for time in times:
            active = trials.lengths >= time
            row = dict(dataset=dataset, contrast=contrast, time=int(time), trials=int(active.sum()),
                observed_stop=float((trials.lengths[active] == time).mean()),
                predicted_stop=float(details['stop_probability'][active, time].mean()))
            row.update({key: float(details[key][active, time].mean()) for key, *_ in stop_components(details)})
            current.append(row)
        rows.extend(current)
        axis = axes[0, column]
        for key, label, color, line in stop_components(details):
            axis.plot(times, [row[key] for row in current], color=color, ls=line, label=label)
        axis.axhline(0., color='#aaaaaa', lw=.7)
        axis.set(title=contrast, ylabel='Mean STOP logit contribution')
        axis = axes[1, column]
        axis.plot(times, [row['observed_stop'] for row in current], 'o-', color=COLORS[3], ms=3, label='Observed')
        axis.plot(times, [row['predicted_stop'] for row in current], 'o--', color=COLORS[1], ms=3, label='Predicted')
        axis.set(ylabel='Conditional STOP probability', ylim=(0, 1))
        axis.set_yticks(np.linspace(0., 1., 6))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
    for axis in axes.flat:
        axis.set_xlabel('Completed fixations')
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    style(axes)
    axes[0, 0].legend(frameon=False, fontsize=8, loc='best')
    axes[1, 0].legend(frameon=False, fontsize=8, loc='best')
    save(figure, Path(output)/'4.1_stop_components.png')
    pd.DataFrame(rows).to_csv(Path(output)/'stop_components.csv', index=False)



def style(axes, *, probability=False):
    for axis in np.asarray(axes).flat:
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(axis='y', alpha=.18)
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
    axes[0, 0].legend(frameon=False, fontsize=9, loc='lower left', bbox_to_anchor=(0, .18))
    axes[0, 0].xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0, 1].plot(np.arange(len(metrics['stop_step_count'])), metrics['stop_step_top1'], 'o-',
                    color=COLORS[2], ms=4)
    axes[0, 1].set(title='STOP prediction', xlabel='Completed fixations', ylabel='Accuracy')
    axes[0, 1].xaxis.set_major_locator(MaxNLocator(integer=True))
    values = [metrics[key] for key in METRICS]
    bars = axes[0, 2].bar(np.arange(4), values, color=[COLORS[3], COLORS[2], COLORS[4], COLORS[1]])
    axes[0, 2].bar_label(bars, labels=[f'{100 * v:.1f}' for v in values], padding=3, fontsize=9)
    axes[0, 2].set(title=f'{subset} accuracy', ylabel='Accuracy')
    axes[0, 2].set_xticks(np.arange(4), ['Fixation', 'STOP', 'Terminal\nSTOP', 'Choice'], fontsize=9)
    matrix(axes[1, 0], row_normalized(metrics['fixation_confusion']),
           'Fixation', 'Predicted node', 'Observed node')
    matrix(axes[1, 1], row_normalized(metrics['stop_confusion']),
           'STOP', 'Predicted', 'Observed', labels=['Continue', 'STOP'])
    matrix(axes[1, 2], row_normalized(metrics['choice_confusion']),
           'Choice', 'Predicted path', 'Observed path')
    save(figure, Path(output) / '1.1_prediction_diagnostics.png')


def plot_observation_summary(model, record, geometry, output):
    figure, axis = plt.subplots(figsize=(7, 4.5), layout='constrained')
    distance = np.linspace(0, geometry.distances.max(), 201)
    parameters = model.parameters_summary()
    labels = record['config']['model']['joint_contrast']['contrasts']
    for label, gamma, color in zip(labels, parameters['gamma'], COLORS):
        value = observation_accuracy(distance, geometry.distances.max(), parameters['q_near'], parameters['a_far'], gamma)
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
        axis.fill_between(x, predicted.min(0), predicted.max(0), color=COLORS[1], alpha=.15)
        axis.set(title=title, xlabel='Fixation count', ylabel='Proportion')
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(frameon=False, fontsize=9)
    style(axes)
    save(figure, Path(output) / '3.1_fixation_count_distribution.png')
    return pd.DataFrame(dict(fixations=x, real=p, simulation=q.mean(0),
                             simulation_min=q.min(0), simulation_max=q.max(0)))


def plot_count_summary(tables, contrasts, output):
    figure, axes = plt.subplots(1, len(tables), figsize=(17, 3.7), layout='constrained', sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for axis, (dataset, table), label in zip(axes, tables.items(), contrasts):
        axis.plot(table.fixations, table.real, 'o-', color=COLORS[3], ms=3, label='Real')
        axis.plot(table.fixations, table.simulation, 'o--', color=COLORS[1], ms=3, label='Simulation')
        axis.fill_between(table.fixations, table.simulation_min, table.simulation_max, color=COLORS[1], alpha=.15)
        axis.set(title=label, xlabel='Fixation count')
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_ylabel('Proportion')
    axes[0].legend(frameon=False, fontsize=8)
    style(axes)
    save(figure, Path(output) / '3.1_fixation_counts.png')
