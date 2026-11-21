"""Compact prediction, behavioral and state figures for unified-path models."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.plot import COLORS, plt, save, style
from scripts.descriptive.bayesian_dynamic_decision.mechanism.plot_observable import (
    COLORS as SOURCE_COLORS, FULL_ATTENTION_BINS, STYLES, draw_curve, panel_grid, select_curve,
)
from scripts.descriptive.bayesian_dynamic_decision.plot import matrix, row_normalized

SOURCE_LABELS = {'real': 'Real', 'model': 'Simulated'}
COMPONENTS = (('bias_contribution', 'Bias', '#777777', ':'),
              ('policy_confirmation_contribution', r'$\eta_N(C_N^\pi-0.5)$', '#0072b2', '-'),
              ('path_confirmation_contribution', r'$\eta_P(C_P^{\max}-0.5)$', '#cc79a7', '-'),
              ('stop_log_odds', 'Total', '#222222', '--'))


def stop_components(model=None):
    return COMPONENTS


def legend(axis, **kwargs):
    axis.legend(fontsize=8, frameon=True, facecolor='white', edgecolor='none', framealpha=.9, **kwargs)


def source_legend(axis):
    handles = [Line2D([], [], color=SOURCE_COLORS[s], ls=STYLES[s][0], marker=STYLES[s][1],
                      ms=3, label=SOURCE_LABELS[s]) for s in SOURCE_LABELS]
    legend(axis, handles=handles, loc='best')


def finish_panels(figure, panels, output):
    # Keep method definitions in CSV/documentation, leaving room for the data.
    panels[0][0].get_subplotspec().get_topmost_subplotspec().get_gridspec().update(bottom=.17, top=.90)
    for axis, _ in panels:
        for text in list(axis.texts):
            if text.get_text().startswith('Shared strata:'):
                text.remove()
        axis.set_title(axis.get_title(), pad=9)
    source_legend(panels[0][0])
    save(figure, output)


def observable_figures(tables, output, minimum):
    curves = tables['curves']
    figure, panels = panel_grid(1, 5, (18, 4.7), top=.90)
    definitions = [('descend', d, f'Descend · depth {d}') for d in (1, 2)]
    definitions += [('switch_side', d, f'Switch tree · depth {d}') for d in (1, 2, 3)]
    for panel, (metric, depth, title) in zip(panels, definitions):
        draw_curve(panel, select_curve(curves, 'reward_search', metric, f'depth{depth}'),
                   title, 'Matched probability', 'Last-node reward', minimum,
                   order=['low1-2', 'mid3-4', 'high5-6'], labels=['1–2', '3–4', '5–6'], probability=True)
    finish_panels(figure, panels, output / '3.2_reward_guided_search.png')

    figure, panels = panel_grid(1, 3, (14, 5.0), top=.90)
    overall = curves.loc[(curves.analysis == 'overall') & curves.metric.isin(['optimal', 'top2'])].copy()
    overall['x'] = overall.metric
    draw_curve(panels[0], overall, 'Reward-ranked choice', 'Choice probability', 'Path rank', minimum,
               order=['optimal', 'top2'], labels=['Top 1', 'Top 2'], probability=True)
    draw_curve(panels[1], select_curve(curves, 'difficulty', 'optimal'), 'Reward gap',
               'Optimal-choice probability', 'Best − second-best reward', minimum,
               order=['0 (tie)', '1', '2', '3+'], labels=['0', '1', '2', '≥3'], probability=True)
    labels = [str(x).replace('-', '−') for x in FULL_ATTENTION_BINS]
    labels[0], labels[-1] = '≤−8', '≥8'
    draw_curve(panels[2], select_curve(curves, 'gaze_choice', 'choose_left', 'full'), 'Gaze and choice',
               'Matched P(choose left)', 'Left − right fixations', minimum,
               order=list(FULL_ATTENTION_BINS), labels=labels, probability=True)
    panels[2][1].tick_params(axis='x', labelsize=7)
    finish_panels(figure, panels, output / '3.3_choice.png')

    figure, panels = panel_grid(1, 3, (14, 5.0), top=.90)
    draw_curve(panels[0], select_curve(curves, 'hazard', 'stop'), 'Stopping by fixation count',
               'STOP probability', 'Completed fixations', minimum, probability=True)
    draw_curve(panels[1], select_curve(curves, 'complete_hazard', 'stop'), 'Best fully fixated path',
               'Matched STOP probability', 'True path reward', minimum,
               order=['low3-7', 'mid8-10', 'high11-18'], labels=['3–7', '8–10', '11–18'], probability=True)
    draw_curve(panels[2], select_curve(curves, 'complete_status', 'stop'), 'Path coverage',
               'STOP probability', 'Fully fixated paths', minimum,
               order=['0', '1', '2', '3+'], labels=['0', '1', '2', '≥3'], probability=True)
    finish_panels(figure, panels, output / '3.4_conditional_stopping.png')


def trajectory(axis, summary, metric, alignment, minimum, interval=True):
    for source in SOURCE_LABELS:
        data = summary.loc[(summary.source == source) & (summary.metric == metric)
                           & (summary.alignment == alignment)].sort_values('position')
        valid = data.n >= minimum
        axis.plot(data.position, np.where(valid, data['mean'], np.nan), color=SOURCE_COLORS[source],
                  ls=STYLES[source][0], lw=1.7, label=SOURCE_LABELS[source])
        if interval:
            axis.fill_between(data.position, np.where(valid, data.lower, np.nan),
                              np.where(valid, data.upper, np.nan), color=SOURCE_COLORS[source], alpha=.12)
    axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))


def internal_figures(tables, output, minimum, seed, model=None):
    summary, rows = tables['trajectory_summary'], tables['trajectories']
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
    for axis, metric, title, ylabel in zip(axes.flat, ('node_entropy', 'path_entropy', 'information', 'chosen_probability'),
            ('Node uncertainty', 'Path uncertainty', 'Information change', 'Eventually chosen path'),
            ('Mean node entropy / log 6', 'Mean path entropy / log 16', 'Entropy reduction from center', 'Choice probability')):
        trajectory(axis, summary, metric, 'step', minimum)
        axis.set(title=title, xlabel='Completed fixations', ylabel=ylabel)
    for axis in (axes[0, 0], axes[0, 1], axes[1, 1]):
        axis.set_ylim(0, 1)
    legend(axes[0, 0], loc='best')
    style(axes)
    save(figure, output / '4.1_belief_dynamics.png')

    figure, axes = plt.subplots(2, 3, figsize=(14, 7.7), layout='constrained', sharey='col')
    for row, source in enumerate(SOURCE_LABELS):
        data = summary.loc[(summary.source == source) & (summary.alignment == 'step')]
        bias = float(rows.loc[rows.source == source].bias_contribution.iloc[0])
        for key, label, color, line in stop_components(model):
            if key == 'bias_contribution':
                axes[row, 0].axhline(bias, label=label, color=color, ls=line)
            else:
                part = data.loc[data.metric == key]
                axes[row, 0].plot(part.position, np.where(part.n >= minimum, part['mean'], np.nan),
                                  label=label, color=color, ls=line)
        axes[row, 0].axhline(0, color='gray', lw=.7)
        axes[row, 0].set(title=SOURCE_LABELS[source], ylabel='Mean STOP logit contribution')
        certainty_metrics = ((1, 'policy_certainty', r'Policy-weighted node certainty $C_N^\pi$'),
                             (2, 'path_certainty', r'Maximum path certainty $C_P^{\max}$'))
        for column, metric, ylabel in certainty_metrics:
            part = data.loc[data.metric == metric]
            valid = part.n >= minimum
            axes[row, column].plot(part.position, np.where(valid, part['mean'], np.nan), color=SOURCE_COLORS[source])
            axes[row, column].fill_between(part.position, np.where(valid, part.lower, np.nan),
                                           np.where(valid, part.upper, np.nan), color=SOURCE_COLORS[source], alpha=.12)
            axes[row, column].set(title=SOURCE_LABELS[source], ylabel=ylabel)
        axes[row, 1].set_ylim(0, 1.03)
        axes[row, 2].set_ylim(0, 1.03)
    for axis in axes.flat:
        axis.set_xlabel('Completed fixations')
        axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    legend(axes[0, 0], loc='best')
    style(axes)
    save(figure, output / '4.2_stop_components.png')

    diagnostics = tables['stop_diagnostics']
    figure, panels = panel_grid(1, 3, (14, 5.2), top=.9)
    for source, (axis, count) in zip(SOURCE_LABELS, panels[:2]):
        data = diagnostics.loc[diagnostics.source == source]
        for group, line, color in (('stop', '-', '#d55e00'), ('continue', '--', '#0072b2')):
            valid = data[f'n_{group}'] >= minimum
            axis.plot(data.step, np.where(valid, data[f'{group}_mean'], np.nan),
                      color=color, ls=line, label=group.capitalize())
            axis.fill_between(data.step, np.where(valid, data[f'{group}_lower'], np.nan),
                              np.where(valid, data[f'{group}_upper'], np.nan), color=color, alpha=.12)
            count.plot(data.step, data[f'n_{group}'], color=color, ls=line)
        axis.axhline(0, color='gray', lw=.8)
        axis.set(title=SOURCE_LABELS[source], ylabel='STOP log-odds')
        count.set(xlabel='Completed fixations', ylabel='Group n')
        legend(axis, loc='best')
    axis, count = panels[2]
    for source in SOURCE_LABELS:
        data = diagnostics.loc[diagnostics.source == source]
        n = np.minimum(data.n_stop, data.n_continue)
        valid = n >= minimum
        axis.plot(data.step, np.where(valid, data.auc, np.nan), color=SOURCE_COLORS[source], ls=STYLES[source][0])
        axis.fill_between(data.step, np.where(valid, data.auc_lower, np.nan),
                          np.where(valid, data.auc_upper, np.nan), color=SOURCE_COLORS[source], alpha=.12)
        count.plot(data.step, n, color=SOURCE_COLORS[source], ls=STYLES[source][0])
    axis.axhline(.5, color='gray', ls=':', lw=.8)
    axis.set(title='Within-step discrimination', ylabel='STOP AUC', ylim=(0, 1))
    count.set(xlabel='Completed fixations', ylabel='Smaller group n')
    source_legend(axis)
    for _, count in panels:
        count.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        count.set_xlim(-.5, diagnostics.step.max()+.5)
    panels[0][0].get_subplotspec().get_topmost_subplotspec().get_gridspec().update(bottom=.17, top=.90)
    save(figure, output / '4.3_conditional_stop.png')

    # Sample examples by real length alone, never by favorable STOP/choice scores.
    tasks = rows.loc[(rows.source == 'real') & (rows.step == 0)].sort_values(['length', 'trial_uid'])
    rng = np.random.default_rng(seed)
    selected = [rng.choice(group) for group in np.array_split(np.arange(len(tasks)), min(6, len(tasks)))]
    figure, axes = plt.subplots(2, 3, figsize=(13, 7.4), layout='constrained')
    for axis, index in zip(axes.flat, selected):
        task = tasks.iloc[index]
        lengths = []
        for source in SOURCE_LABELS:
            part = rows.loc[(rows.trial_uid == task.trial_uid) & (rows.source == source)].sort_values('step')
            axis.plot(part.step, part.stop_log_odds, ls=STYLES[source][0], color=SOURCE_COLORS[source], marker='.', ms=4)
            axis.plot(part.step.iloc[-1], part.stop_log_odds.iloc[-1], marker='o', ms=6, color=SOURCE_COLORS[source])
            lengths.append(int(part.length.iloc[0]))
        axis.axhline(0, color='gray', lw=.8, ls=':')
        axis.set(title=f'Real T={lengths[0]} · Simulated T={lengths[1]}', xlabel='Completed fixations', ylabel='STOP log-odds')
        axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    source_legend(axes[0, 0])
    style(axes)
    save(figure, output / '4.4_single_trial_stop.png')
    tasks.iloc[selected][['trial_uid', 'session_id', 'length']].to_csv(output / '4.4_example_trials.csv', index=False)


def plot_condition(tables, dataset, output, minimum, seed, model=None):
    output.mkdir(parents=True, exist_ok=True)
    observable_figures(tables, output, minimum)
    internal_figures(tables, output, minimum, seed, model)


def contrast_labels(record):
    return ['Unmasked' if x == 'reference' else f'c={x}' for x in record['config']['model']['joint_contrast']['contrasts']]


def plot_parameters(model, record, output):
    weights = model.fixation_head.weight.detach().numpy()
    figure, axes = plt.subplots(3, 1, figsize=(10, 10), layout='constrained')
    limit = np.max(np.abs(weights))
    for axis, section, title, labels in zip(axes, (slice(0, 14), slice(14, 28), slice(28, 43)),
            ('Node value', 'Node uncertainty', 'Previous fixation'),
            (np.arange(1, 15), np.arange(1, 15), ['Center', *np.arange(1, 15)])):
        im = axis.imshow(weights[:, section], cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto')
        axis.set(title=title, ylabel='Next node')
        axis.set_xticks(np.arange(len(labels)), labels)
        axis.set_yticks(np.arange(14), np.arange(1, 15))
        figure.colorbar(im, ax=axis, shrink=.85, label='Weight')
    save(figure, output / '2.2_fixation_weights.png')

    p = model.parameters_summary()
    stop_parameters = [('stop_bias', 'Bias'), ('policy_confirmation_weight', r'$\eta_N$'),
                       ('path_confirmation_weight', r'$\eta_P$')]
    stop_keys, stop_names = zip(*[(key, label) for key, label in stop_parameters if key in p])
    labels = contrast_labels(record)
    figure, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout='constrained')
    if model.use_acceptance:
        x = np.linspace(3, 18, 201)
        for threshold, label, color in zip(p['reward_threshold'], labels, COLORS):
            axes[0, 0].plot(x, 1/(1+np.exp(-(x-threshold)/p['reward_smoothing'])), label=label, color=color)
        axes[0, 0].set(title='Reward acceptance', xlabel='Path reward R', ylabel='Acceptance kernel', ylim=(0, 1))
        legend(axes[0, 0], loc='best')
    else:
        x = np.linspace(0, 1, 201)
        axes[0, 0].plot(x, p['entropy_weight']*x, color=COLORS[3])
        axes[0, 0].set(title='Path entropy penalty', xlabel='Path entropy / log 16', ylabel=r'$\lambda_H H$')
    steps = np.arange(31)
    axes[0, 1].plot(steps, p['memory_retention']**steps, color=COLORS[3])
    axes[0, 1].set(title='Memory retention', xlabel='Updates without new information', ylabel=r'$r^n$', ylim=(0, 1.05))
    score_keys = ('entropy_weight', 'choice_temperature')
    score_names = [r'$\lambda_H$', r'$\tau_c$']
    if model.use_acceptance:
        score_keys = ('entropy_weight', 'acceptance_weight', 'choice_temperature', 'reward_smoothing')
        score_names = [r'$\lambda_H$', r'$\lambda_A$', r'$\tau_c$', r'$\delta$']
    for axis, keys, names, title in (
        (axes[1, 0], stop_keys, stop_names, 'STOP parameters'),
        (axes[1, 1], score_keys, score_names, 'Path-score parameters')):
        values = [p[key] for key in keys]
        bars = axis.bar(names, values, color=COLORS[3])
        axis.bar_label(bars, labels=[f'{v:.3g}' for v in values], padding=4, fontsize=9)
        axis.margins(y=.22)
        axis.set(title=title, ylabel='Parameter')
    style(axes)
    save(figure, output / '2.3_decision_parameters.png')


def plot_summary(bundles, record, output, minimum):
    datasets = list(bundles)
    labels = contrast_labels(record)
    figure, axes = plt.subplots(1, 3, figsize=(13, 4), layout='constrained')
    for dataset, label, color in zip(datasets, labels, COLORS):
        metrics = record['validation']['conditions'][dataset]
        n = np.asarray(metrics['fixation_step_count'])[:10]
        x = np.arange(1, len(n)+1)
        for axis, key in zip(axes[:2], ('fixation_step_top1', 'fixation_step_top2')):
            axis.plot(x, np.where(n >= minimum, metrics[key][:10], np.nan), color=color, marker='.', label=label)
        axes[2].plot(x, n, color=color, marker='.')
    for axis, title in zip(axes, ('Fixation top1', 'Fixation top2', 'Eligible trials')):
        axis.set(title=title, xlabel='Fixation number', ylabel='Trials' if axis is axes[2] else 'Accuracy')
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    style(axes[:2], probability=True)
    style(axes[2:])
    legend(axes[0], loc='lower right')
    save(figure, output / '1.3_fixation_by_time.png')

    figure, axes = plt.subplots(3, 5, figsize=(18, 11), layout='constrained')
    for column, (dataset, label) in enumerate(zip(datasets, labels)):
        metrics = record['validation']['conditions'][dataset]
        for row, key, name in ((0, 'fixation_confusion', 'Fixation'), (1, 'stop_confusion', 'STOP'), (2, 'choice_confusion', 'Choice')):
            matrix(axes[row, column], row_normalized(metrics[key]), label if row == 0 else '',
                   'Predicted' if row == 2 else '', f'{name}\nObserved' if column == 0 else '',
                   labels=['Continue', 'Stop'] if row == 1 else None)
            if row == 0:
                axes[row, column].tick_params(axis='x', labelsize=8, rotation=45)
                axes[row, column].tick_params(axis='y', labelsize=8)
            if column:
                axes[row, column].tick_params(axis='y', labelleft=False)
    save(figure, output / '1.4_confusion.png')

    figure, axes = plt.subplots(1, 3, figsize=(13, 4.3), layout='constrained')
    entries = [('length', 'Fixation count', 'Mean fixations'), ('optimal', 'Optimal choice', 'Choice probability'),
               ('top2', 'Top-2 choice', 'Choice probability')]
    for axis, (metric, title, ylabel) in zip(axes, entries):
        for source in SOURCE_LABELS:
            records = []
            for tables in bundles.values():
                part = tables['curves']
                records.append(part.loc[(part.source == source) & (part.analysis == 'overall') & (part.metric == metric)].iloc[0])
            data = pd.DataFrame(records)
            # Bootstrap intervals are shown as vertical lines, even if a percentile CI excludes the estimate.
            x = np.arange(len(labels)) + (-.04 if source == 'real' else .04)
            axis.vlines(x, data.lower, data.upper, color=SOURCE_COLORS[source], alpha=.7)
            axis.plot(x, data['mean'], ls=STYLES[source][0], marker=STYLES[source][1], ms=4,
                      color=SOURCE_COLORS[source], label=SOURCE_LABELS[source])
        axis.set(title=title, xlabel='Contrast', ylabel=ylabel)
        axis.set_xticks(np.arange(len(labels)), labels, rotation=25)
    style(axes[:1])
    style(axes[1:], probability=True)
    legend(axes[0], loc='best')
    save(figure, output / '3.2_behavior_summary.png')

    figure, axes = plt.subplots(2, 5, figsize=(18, 7), layout='constrained', sharey='row')
    for column, (dataset, label) in enumerate(zip(datasets, labels)):
        summary = bundles[dataset]['trajectory_summary']
        for row, alignment in enumerate(('step', 'relative_step')):
            trajectory(axes[row, column], summary, 'stop_log_odds', alignment, minimum)
            axes[row, column].axhline(0, color='gray', lw=.7, ls=':')
            axes[row, column].set(title=label if row == 0 else '',
                                  xlabel='Completed fixations' if row == 0 else 'Fixations relative to STOP')
    for axis in axes[:, 0]:
        axis.set_ylabel('Mean STOP log-odds')
    legend(axes[0, 0], loc='best')
    style(axes)
    save(figure, output / '4.2_stop_trajectories.png')

    figure, axes = plt.subplots(2, 5, figsize=(18, 7), layout='constrained', sharey='row')
    use_acceptance = record['config']['model']['unified_path'].get('use_acceptance', True)
    keys = ('chosen_mean', 'chosen_entropy_term')
    names = [r'$\mu$', r'$-\lambda_H H$']
    if use_acceptance:
        keys += ('chosen_acceptance_term',)
        names.append(r'$\lambda_A a$')
    for column, (dataset, label) in enumerate(zip(datasets, labels)):
        rows = bundles[dataset]['trajectories']
        for row, source in enumerate(SOURCE_LABELS):
            selected = rows.loc[(rows.source == source) & rows.terminal]
            axis = axes[row, column]
            values = selected[list(keys)]
            # Trial variability, not SEM: 10th--90th percentiles around component means.
            axis.bar(names, values.mean(), color=[COLORS[2], COLORS[3], COLORS[4]][:len(keys)])
            axis.vlines(np.arange(len(keys)), values.quantile(.1), values.quantile(.9), color='#333333', lw=1.3)
            axis.axhline(0, color='gray', lw=.7)
            axis.set(title=label if row == 0 else '')
        axes[0, column].set_xlabel('Terminal choice components')
        axes[1, column].set_xlabel('Terminal choice components')
    axes[0, 0].set_ylabel('Real\nChosen-path score')
    axes[1, 0].set_ylabel('Simulated\nChosen-path score')
    style(axes)
    save(figure, output / '4.3_choice_components.png')
