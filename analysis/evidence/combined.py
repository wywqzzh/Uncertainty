"""Combine both monkeys for the retained forgetting DDM using saved analyses only."""

import argparse
import hashlib
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

import joblib
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

from analysis.behavior import plot_observable
from analysis.evidence import trajectories as individual
from analysis.evidence.evidence import COLORS, VARIANTS
from analysis.evidence.report import condition_record, plot_training
from analysis.prediction.baseline import (
    matrix,
    plot_observation,
    plot_predictions,
    plot_stop_probabilities,
    row_normalized,
)
from uncertainty.data.datasets import CONTRASTS, DATASET_PATHS, group_datasets
from uncertainty.data.splits import select_trials
from uncertainty.models.diffusion import condition_snapshot
from uncertainty.paths import DIFFUSION_DIR, diffusion_path, simulation_path
from uncertainty.simulation.diffusion import load_state, state_path
from uncertainty.training.diffusion import load_model

GROUP_LABELS = {'xixi_bhv': 'Xixi', 'yaya_mvb': 'Yaya'}
CONDITIONS = ('reference', *CONTRASTS)
MODEL_COLORS = {'Forgetting': '#D55E00'}
SEEDS = (1234, 1235, 1236)


def condition_label(contrast):
    return 'Reference' if contrast == 'reference' else f'c={contrast}'


def condition_folder(contrast):
    return 'reference' if contrast == 'reference' else f'c{contrast}'


def save(fig, path, *, pdf=False, note=''):
    if note:
        fig.supxlabel(note, fontsize=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.parent / (path.name + '.png'), dpi=170, facecolor='white')
    if pdf:
        fig.savefig(path.parent / (path.name + '.pdf'), facecolor='white')
    plt.close(fig)
    print(f"saved {path}.png", flush=True)


def load_contexts(output, condition):
    contexts = {}
    for group in GROUP_LABELS:
        for variant in VARIANTS:
            path = diffusion_path(output, group, variant == 'forgetting')
            model, geometry, record = load_model(path)
            if record['evaluation_stage'] != 'test_finalized':
                raise ValueError(f'Finalize all conditions before plotting: {path}')
            dataset = group_datasets(group)[condition]
            snapshot = condition_snapshot(model, record['config'], geometry, condition)
            view = condition_record(record, snapshot, dataset)
            view['state_dict']['belief.q_near'] = float(snapshot.belief.q_near)
            contexts[group, variant] = dict(
                group=group,
                variant=variant,
                dataset=dataset,
                model=snapshot,
                record=record,
                view=view,
                data=path.parent / 'data' / dataset,
                comparison=output / group / 'comparison',
                geometry=geometry,
            )
    return contexts


def model_blocks(contexts, title, path, draw, *, size=(26, 17), note='', pdf=False):
    """Columns are monkeys; rows are memory variants, consistently across figures."""
    fig = plt.figure(figsize=size, layout='constrained')
    panels = fig.subfigures(len(VARIANTS), 2, squeeze=False, wspace=0.025, hspace=0.025)
    for row, (variant, memory) in enumerate(VARIANTS.items()):
        for col, (group, monkey) in enumerate(GROUP_LABELS.items()):
            panel = panels[row, col]
            draw(panel, contexts[group, variant])
            panel.suptitle(f'{monkey} · {memory}', fontsize=14, fontweight='bold')
    fig.suptitle(title, fontsize=18)
    save(fig, path, note=note, pdf=pdf)


def prediction_comparison(contexts, destination, contrast):
    fig, axes = plt.subplots(2, 4, figsize=(18, 10), sharey=True, layout='constrained')
    for row, (group, monkey) in enumerate(GROUP_LABELS.items()):
        metrics = [contexts[group, variant]['view']['test'] for variant in VARIANTS]
        for ax, key, title in zip(
            axes[row],
            ('fixation_top1', 'stop_top1', 'terminal_stop_top1', 'choice_top1'),
            ('Fixation top1', 'Overall STOP top1', 'Terminal STOP top1', 'Choice top1'),
        ):
            values = [m[key] for m in metrics]
            bars = ax.bar(np.arange(len(VARIANTS)), values, color=list(MODEL_COLORS.values()), width=0.6)
            ax.bar_label(bars, labels=[f'{v*100:.1f}' for v in values], padding=4, fontsize=10)
            ax.set(
                title=f'{monkey} · {title}',
                xticks=np.arange(len(VARIANTS)),
                xticklabels=list(VARIANTS.values()),
                ylim=(0, 1),
            )
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f'Joint DDM prediction · {condition_label(contrast)}', fontsize=17)
    save(
        fig,
        destination / '1.3_prediction_comparison',
        note='Joint models only; identical TEST trials within each monkey; validation-selected checkpoints.',
    )


def terminal_by_length(contexts, destination, contrast):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharey=True, layout='constrained')
    for row, (group, monkey) in enumerate(GROUP_LABELS.items()):
        for variant, name in VARIANTS.items():
            table = pd.read_csv(contexts[group, variant]['data'] / 'terminal_stop_by_length.csv')
            part = table[(table.model == name) & (table.trials >= 10)]
            for ax, key in zip(axes[row], ('terminal_top1', 'mean_stop_probability')):
                ax.plot(part.fixations, part[key], 's--', ms=4, label=name, color=MODEL_COLORS[name])
        for ax, title in zip(axes[row], ('Terminal STOP top1', 'Mean terminal STOP probability')):
            ax.set(title=f'{monkey} · {title}', xlabel='Observed fixation count', ylim=(0, 1))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(alpha=0.15)
        axes[row, 0].legend(frameon=False)
        axes[row, 1].axhline(0.5, color='gray', ls=':')
    fig.suptitle(f'Joint DDM terminal STOP · {condition_label(contrast)}', fontsize=17)
    save(
        fig,
        destination / '1.5_terminal_stop_by_length',
        note='Joint models only; grouped by observed length; at least 10 TEST trials per point.',
    )


def revisits(panel, context):
    table = pd.read_csv(context['data'] / 'revisit_by_lag.csv')
    ax = panel.subplots()
    for name, color in (('Real', '#333333'), ('Joint DDM', '#0072B2')):
        part = table[(table.model == name) & (table.opportunities >= 50)]
        curve = part.groupby('lag').probability.agg(['mean', 'min', 'max'])
        ax.plot(curve.index, curve['mean'], 'o-', color=color, label=name, ms=3)
        if name != 'Real':
            ax.fill_between(curve.index, curve['min'], curve['max'], color=color, alpha=0.15)
    ax.set(xlabel='Fixations since last visit', ylabel='P(next fixation returns to node)')
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(frameon=False)
    ax.grid(alpha=0.15)
    panel.supxlabel(
        'Continue states; ≥50 previously visited node opportunities. Shading: three-seed range.',
        fontsize=8,
    )


def length_evidence(contexts, destination, contrast):
    fig, axes = plt.subplots(
        len(VARIANTS), 4, squeeze=False, figsize=(26, 6.5 * len(VARIANTS)), layout='constrained'
    )
    tables = {}
    for group in GROUP_LABELS:
        context = contexts[group, 'forgetting']
        folder = context['comparison'] / 'evidence_by_length' / context['dataset']
        tables[group] = (
            pd.read_csv(folder / 'trajectory_means.csv'),
            pd.read_csv(folder / 'length_groups.csv'),
        )
    labels = sorted(
        set().union(*(set(t[0].group) for t in tables.values())), key=lambda x: int(x.split('-')[0])
    )
    colors = dict(zip(labels, plt.colormaps['viridis'](np.linspace(0.05, 0.85, len(labels)))))
    for row, (variant, memory) in enumerate(VARIANTS.items()):
        for gi, (group, monkey) in enumerate(GROUP_LABELS.items()):
            table, counts = tables[group]
            for col, source in enumerate(('Observed', 'Simulated')):
                ax = axes[row, gi * 2 + col]
                part = table[
                    (table.model == memory) & (table.source == source) & (table.alignment == 'time')
                ]
                for label in labels:
                    curve = part[part.group == label].groupby('x')[['total', 'n']].sum()
                    n = counts.loc[
                        (counts.model == memory) & (counts.source == source) & (counts.group == label),
                        'trials',
                    ].sum()
                    mean = (curve.total / curve.n.replace(0, np.nan)).where(
                        curve.n >= max(10, math.ceil(0.05 * n))
                    )
                    if mean.notna().any():
                        ax.plot(curve.index, mean, color=colors[label], label=f'T={label}', lw=1.5)
                boundary = float(contexts[group, variant]['model'].boundary)
                ax.axhline(boundary, color='#555555', ls=':', label=f'B={boundary:.2f}')
                ax.set(
                    title=f'{monkey} · {memory} · {source}',
                    xlabel='Decision intervals from onset',
                    ylabel='Chosen-path evidence',
                )
                ax.legend(fontsize=7, ncol=3, frameon=False)
                ax.grid(alpha=0.12)
    fig.suptitle(f'Chosen-path evidence by fixation count · {condition_label(contrast)}')
    fig.supxlabel(
        'Still-running trials only; ≥10 trials and ≥5% of group. Observed: conditional posterior; simulated: three seeds. Time is not seconds.',
        fontsize=10,
    )
    save(fig, destination / '4.2_chosen_evidence_by_time', pdf=True)


def plot_condition(task):
    output, destination, condition = task
    torch.set_num_threads(1)
    contexts = load_contexts(output, condition)
    contrast = CONDITIONS[condition]
    folder = destination / condition_folder(contrast)
    for context in contexts.values():
        frame = select_trials(
            joblib.load(DATASET_PATHS[context['dataset']]),
            context['dataset'],
            context['record']['config']['data']['yaya_reveal_radius'],
        )
        prediction = joblib.load(context['data'] / 'test_prediction.joblib')
        simulations = [
            load_state(state_path(simulation_path(context['data'].parent, context['dataset'], seed=seed), seed))
            for seed in SEEDS
        ]
        context.update(
            frame=frame,
            prediction=prediction,
            simulations=simulations,
            observable=joblib.load(context['data'] / 'observable/observable_metrics.joblib'),
        )
    title_suffix = ' · ' + condition_label(contrast)

    def render(name, title, draw, size=(26, 17), note=''):
        model_blocks(contexts, title + title_suffix, folder / name, draw, size=size, note=note)

    render(
        '1.1_prediction_diagnostics',
        'Prediction diagnostics',
        lambda p, c: plot_predictions(c['view']['test'], c['dataset'], folder, subset='test', figure=p),
        (30, 19),
    )
    # Only lengths are used by this renderer; no need to reconstruct or replay model inputs.
    from types import SimpleNamespace

    render(
        '1.2_stop_probability_diagnostics',
        'STOP probability diagnostics',
        lambda p, c: plot_stop_probabilities(
            c['prediction'],
            SimpleNamespace(lengths=np.asarray(c['view']['test']['trial_fixation_count'])),
            folder,
            subset='test',
            figure=p,
        ),
        (24, 11),
    )
    prediction_comparison(contexts, folder, contrast)
    render(
        '1.4_choice_confusion',
        'Choice confusion',
        lambda p, c: matrix(
            p.subplots(),
            row_normalized(c['view']['test']['choice_confusion']),
            'TEST choice',
            'Predicted path',
            'Observed path',
        ),
        (15, 12),
    )
    terminal_by_length(contexts, folder, contrast)
    render(
        '2.1_observation_diagnostics',
        'Observation function',
        lambda p, c: plot_observation(c['view'], folder, figure=p),
        (24, 17),
    )
    render(
        '3.1_fixation_count_comparison',
        'Fixation count distribution',
        lambda p, c: individual.plot_counts(
            {
                'Real': c['frame'].fixation_seq.map(len).to_numpy(),
                **{f'Simulation {s}': v.lengths for s, v in zip(SEEDS, c['simulations'])},
            },
            folder,
            figure=p,
        ),
        (28, 11),
    )
    render('3.2_revisit_by_lag', 'Revisit probability', revisits, (20, 11))
    for name, title, function, size in (
        ('3.3_stopping', 'Stopping', plot_observable.plot_stop, (28, 14)),
        ('3.4_reward_guided_search', 'Reward-guided search', plot_observable.plot_search, (38, 14)),
        ('3.5_choice', 'Final choice', plot_observable.plot_choice, (30, 14)),
    ):
        render(
            name,
            title,
            lambda p, c: function(c['observable'], c['dataset'], folder, 20, figure=p),
            size,
            note='Black solid: real; blue dashed: simulated (seed 1234). Lower axes show contributing sample sizes.',
        )

    render(
        '4.1_evidence_trajectories',
        'Example evidence trajectories',
        lambda p, c: individual.plot_evidence(
            c['frame'], c['model'], c['simulations'][0], folder, figure=p
        ),
        (30, 18),
    )
    length_evidence(contexts, folder, contrast)


def summary_accuracy(output, destination):
    fig, axes = plt.subplots(2, 4, figsize=(19, 10), sharey=True, layout='constrained')
    for row, (group, monkey) in enumerate(GROUP_LABELS.items()):
        table = pd.read_csv(output / group / 'comparison/test_metrics.csv')
        for ax, key, title in zip(
            axes[row],
            ('fixation_top1', 'stop_top1', 'terminal_stop_top1', 'choice_top1'),
            ('Fixation top1', 'Overall STOP top1', 'Terminal STOP top1', 'Choice top1'),
        ):
            for memory, color in MODEL_COLORS.items():
                part = table[table.model == memory].set_index('dataset').loc[group_datasets(group)]
                ax.plot(np.arange(5), part[key], 's--', color=color, label=memory)
            ax.set(
                title=f'{monkey} · {title}',
                xticks=np.arange(5),
                xticklabels=[condition_label(c) for c in CONDITIONS],
                ylim=(0, 1),
            )
            ax.tick_params(axis='x', rotation=30)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(alpha=0.15)
        axes[row, 0].legend(frameon=False)
    save(
        fig,
        destination / '1.1_prediction_accuracy',
        note='TEST; equal condition display. Reference is a distinct task condition, not c=1.',
    )


def summary_counts(output, destination):
    fig, axes = plt.subplots(
        2 * len(VARIANTS),
        5,
        figsize=(23, 8 * len(VARIANTS)),
        sharex=True,
        sharey=True,
        layout='constrained',
    )
    for group_index, (group, monkey) in enumerate(GROUP_LABELS.items()):
        table = pd.read_csv(output / group / 'comparison/fixation_count_probabilities.csv')
        for variant_index, memory in enumerate(VARIANTS.values()):
            row = group_index * len(VARIANTS) + variant_index
            for col, dataset in enumerate(group_datasets(group)):
                part = table[(table.dataset == dataset) & (table.model == memory)]
                ax = axes[row, col]
                ax.plot(part['count'], part.real, 'o-', ms=3, color='#333333', label='Real')
                ax.plot(part['count'], part.simulated, 'o--', ms=3, color='#0072B2', label='Simulated')
                ax.fill_between(part['count'], part.minimum, part.maximum, color='#0072B2', alpha=0.15)
                ax.set(title=condition_label(CONDITIONS[col]), xlabel='Fixation count')
                ax.yaxis.set_major_formatter(PercentFormatter(1))
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                if col == 0:
                    ax.set_ylabel(f'{monkey} · {memory}\nTrial proportion')
    axes[0, 0].legend(frameon=False)
    save(
        fig,
        destination / '3.1_fixation_count_distributions',
        note='All paired legal tasks; mean and range across three simulation seeds. Range is not a confidence interval.',
    )


def summary_observation(output, destination):
    contexts = {(g, v): (g, v) for g in GROUP_LABELS for v in VARIANTS}

    def draw(panel, context):
        group, variant = context
        table = pd.read_csv(output / group / 'comparison/observation_function.csv')
        ax = panel.subplots()
        for contrast, color in COLORS.items():
            part = table[(table.model == VARIANTS[variant]) & (table.contrast == contrast)]
            ax.plot(part.distance, part.q, color=color, label=condition_label(contrast))
        ax.set(
            xlabel='Task distance',
            ylabel='Observation accuracy q(d)',
            ylim=(0, 1.1),
            yticks=np.linspace(0, 1, 6),
        )
        ax.legend(frameon=False)
        ax.grid(alpha=0.15)

    model_blocks(
        contexts, 'Observation function', destination / '2.1_observation_function', draw, size=(16, 12)
    )


def summary_weights(contexts, destination):
    # All blocks use the same color scale for a given weight type.
    def weights(context, name):
        model = context['model']
        return {
            'drift': model.drift_encoder[0].weight.detach().numpy(),
            'path': model.drift_head.weight.detach().numpy(),
            'hidden': model.drift_encoder[2].weight.detach().numpy(),
            'fixation': model.fixation_head.weight.detach().numpy(),
        }[name]

    limits = {
        name: max(float(abs(weights(c, name)).max()) for c in contexts.values())
        for name in ('drift', 'path', 'hidden', 'fixation')
    }

    def heatmap(panel, ax, values, limit, title):
        handle = ax.imshow(values, cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto')
        ax.set(title=title, xlabel='Input unit', ylabel='Output unit')
        panel.colorbar(handle, ax=ax, shrink=0.8)

    def drift(panel, context):
        axes = panel.subplots(2, 2)
        for ax, values, name, title in (
            (axes[0, 0], weights(context, 'drift')[:, :14], 'drift', 'Node value → hidden'),
            (axes[0, 1], weights(context, 'drift')[:, 14:], 'drift', 'Node entropy → hidden'),
            (axes[1, 0], weights(context, 'path'), 'path', 'Hidden → path score'),
        ):
            heatmap(panel, ax, values, limits[name], title)
        axes[1, 1].bar(np.arange(1, 9), context['model'].drift_head.bias.detach().numpy())
        axes[1, 1].set(title='Path score bias', xlabel='Path', ylabel='Bias')

    def fixation(panel, context):
        axes = panel.subplots(3, 1)
        for ax, (name, block) in zip(
            axes,
            (
                ('Node value', slice(0, 14)),
                ('Node entropy', slice(14, 28)),
                ('Previous location', slice(28, 43)),
            ),
        ):
            heatmap(panel, ax, weights(context, 'fixation')[:, block].T, limits['fixation'], name)
            ax.set(xlabel='Target node', ylabel='Input node / location')
            ax.set_xticks(np.arange(14), np.arange(1, 15))
            n = 15 if block.start == 28 else 14
            ax.set_yticks(np.arange(n), np.arange(n) if n == 15 else np.arange(1, 15), fontsize=7)

    note = 'Shared across all five conditions; a common color scale is used across monkeys and variants for each matrix type.'
    model_blocks(
        contexts,
        'Drift readout weights',
        destination / '2.3_drift_readout_weights',
        drift,
        size=(24, 17),
        note=note,
    )
    model_blocks(
        contexts,
        'Fixation readout weights',
        destination / '2.4_fixation_weights',
        fixation,
        size=(18, 21),
        note=note,
    )
    model_blocks(
        contexts,
        'Hidden layer transition',
        destination / '2.6_hidden_layer_transition',
        lambda p, c: heatmap(
            p, p.subplots(), weights(c, 'hidden'), limits['hidden'], 'First → second hidden layer'
        ),
        size=(16, 12),
        note=note,
    )


def summary_memory(contexts, destination):
    fig = plt.figure(figsize=(23, 6), layout='constrained')
    panels = fig.subfigures(1, 2, wspace=0.03)
    for panel, (group, monkey) in zip(panels, GROUP_LABELS.items()):
        context = contexts[group, 'forgetting']
        individual.plot_memory(context['record'], context['model'], destination, figure=panel)
        panel.suptitle(monkey, fontsize=14, fontweight='bold')
    fig.suptitle('Memory retention', fontsize=18)
    save(fig, destination / '2.7_memory_retention')


def contrast_evidence(output, destination):
    """Separate population progress, drift speed and survivor-conditioned diagnostics."""
    tables = {
        group: pd.read_csv(output / group / 'comparison/stopped_evidence.csv') for group in GROUP_LABELS
    }
    windows = {}
    for group, table in tables.items():
        completed = table[(table.signal == 'Chosen') & (table.completed_fraction >= 1.0 - 1e-12)]
        end = completed.groupby(['variant', 'source', 'contrast']).x.min().max()
        windows[group] = (0.0, float(np.ceil(end)))
    markers = dict(zip(COLORS, ('o', 's', '^', 'D', 'v')))
    fig = plt.figure(figsize=(24, 21), layout='constrained')
    body, footer = fig.subfigures(2, 1, height_ratios=(1, 0.08))
    axes = body.subplots(2 * len(VARIANTS), 4, sharey=True)
    for source_index, (source, source_label) in enumerate(
        [('Simulated', 'Simulated'), ('Inferred', 'Observed-history posterior')]
    ):
        for variant_index, (variant, memory) in enumerate(VARIANTS.items()):
            row = source_index * len(VARIANTS) + variant_index
            for group_index, (group, monkey) in enumerate(GROUP_LABELS.items()):
                for column, signal in enumerate(('Chosen', 'Unchosen')):
                    ax = axes[row, group_index * 2 + column]
                    part = tables[group]
                    part = part[
                        (part.source == source) & (part.variant == variant) & (part.signal == signal)
                    ]
                    for contrast, color in COLORS.items():
                        curve = part[part.contrast == contrast].sort_values('x')
                        x = np.arange(int(windows[group][1] * 10) + 1) / 10.0
                        mean = np.interp(x, curve.x, curve['mean'])
                        sem = np.interp(x, curve.x, curve['sem'])
                        ax.plot(
                            x,
                            mean,
                            color=color,
                            lw=2,
                            marker=markers[contrast],
                            markevery=(list(COLORS).index(contrast) * 3, 30),
                            ms=3.5,
                        )
                        ax.fill_between(x, mean - sem, mean + sem, color=color, alpha=0.1, lw=0)
                    ax.axhline(1.0, color='#555555', ls=':', lw=1)
                    ax.axhline(0.0, color='#bbbbbb', lw=0.7)
                    ax.set(
                        title=f'{monkey} · {memory} · {source_label}\n'
                        + ('Chosen path' if column == 0 else 'Other seven paths: mean'),
                        xlim=windows[group],
                        xlabel='Decision intervals from onset',
                        ylabel='Evidence / boundary' if group_index == column == 0 else '',
                    )
                    ax.spines[['top', 'right']].set_visible(False)
                    ax.grid(alpha=0.12)
    fig.suptitle('Contrast evidence · simulated and observed histories', fontsize=18)
    legend = footer.subplots()
    legend.set_axis_off()
    handles = [
        Line2D([], [], color=color, marker=markers[c], lw=2, label=condition_label(c))
        for c, color in COLORS.items()
    ]
    legend.legend(handles=handles, loc='upper center', ncol=5, frameon=False)
    note = (
        'Same completed-trial cohort at every time; evidence held at its terminal value after STOP. Truncated runs excluded.\n'
        'Shading: task-clustered ±1 SEM. Population progress is not drift rate; time is not seconds.\n'
        'Observed-history posterior conditions on T and choice; endpoint hits are imposed, not measured.'
    )
    legend.text(0.5, 0.02, note, ha='center', va='bottom', fontsize=9, transform=legend.transAxes)
    save(fig, destination / '4.1_contrast_evidence', pdf=True)
    drift_speed(output, destination)
    from analysis.evidence.drift_distribution import run as plot_distribution

    plot_distribution(output, destination)
    return dict(stopped_process=windows)


def drift_speed(output, destination):
    tables = {
        group: pd.read_csv(output / group / 'comparison/drift_speed.csv') for group in GROUP_LABELS
    }
    fig = plt.figure(figsize=(24, 11), layout='constrained')
    body, footer = fig.subfigures(2, 1, height_ratios=(1, 0.10))
    axes = body.subplots(len(VARIANTS), 4, squeeze=False)
    for row, (variant, memory) in enumerate(VARIANTS.items()):
        for group_index, (group, monkey) in enumerate(GROUP_LABELS.items()):
            for column, signal in enumerate(('Chosen', 'Unchosen')):
                ax = axes[row, group_index * 2 + column]
                part = tables[group]
                part = part[(part.variant == variant) & (part.signal == signal)]
                for index, (contrast, color) in enumerate(COLORS.items()):
                    for source, offset, marker in [('Inferred', -0.12, 'o'), ('Simulated', 0.12, 's')]:
                        record = part[(part.contrast == contrast) & (part.source == source)].iloc[0]
                        error = np.array(
                            [[record['mean'] - record.ci_low], [record.ci_high - record['mean']]]
                        )
                        ax.errorbar(
                            index + offset,
                            record['mean'],
                            yerr=error,
                            color=color,
                            fmt=marker,
                            mfc='white' if source == 'Inferred' else color,
                            capsize=3,
                            ms=6,
                        )
                ax.axhline(0.0, color='#999999', lw=0.8)
                ax.set(
                    title=f'{monkey} · {memory}\n'
                    + ('Chosen path' if column == 0 else 'Other seven paths: mean'),
                    xticks=range(5),
                    xticklabels=['Ref.', '1', '0.25', '0.125', '0.0625'],
                    xlabel='Contrast',
                    ylabel='Mean drift / decision interval' if column == 0 else '',
                )
                ax.grid(axis='y', alpha=0.15)
                ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Evidence accumulation speed', fontsize=18)
    legend = footer.subplots()
    legend.set_axis_off()
    legend.legend(
        handles=[
            Line2D([], [], color='#333333', marker='o', mfc='white', ls='', label='Observed histories'),
            Line2D([], [], color='#333333', marker='s', ls='', label='Simulated histories'),
        ],
        loc='upper center',
        ncol=2,
        frameon=False,
    )
    legend.text(
        0.5,
        0.04,
        'Per-trial time-averaged drift v = s − ρ s(previous), including the partial terminal interval; completed runs only.\n'
        'Bars: task-bootstrap 95% CI; three simulation seeds clustered by task. Within-model contrast comparisons; not a causal contrast effect.',
        ha='center',
        va='bottom',
        fontsize=9,
        transform=legend.transAxes,
    )
    save(fig, destination / '4.2_drift_speed', pdf=True)


def plot_summaries(output, destination):
    destination = destination / 'summary'
    contexts = load_contexts(output, 0)
    summary_accuracy(output, destination)
    model_blocks(
        contexts,
        'Training history',
        destination / '1.2_training_history',
        lambda p, c: plot_training(c['record'], destination, figure=p),
        size=(28, 18),
    )
    summary_observation(output, destination)
    summary_weights(contexts, destination)
    summary_memory(contexts, destination)
    summary_counts(output, destination)
    return contrast_evidence(output, destination)


def update_status(output, status):
    """Existing completion markers now refer to the shared figure set."""
    paths = [output / 'batch/analysis_status.json']
    for group in GROUP_LABELS:
        paths.append(output / group / 'comparison/status.json')
        paths.extend(output / group / variant / 'analysis_status.json' for variant in VARIANTS)
    for path in paths:
        if path.exists():
            saved = json.loads(path.read_text())
            saved.update(
                figure_layout=status['layout'],
                figure_root=str(output / 'figs'),
                png_files=status['figures'],
                pdf_files=status['pdfs'],
                shared_figure_set=True,
                model_scope='joint_forgetting_only',
            )
            if 'figures' in saved:
                saved['figures'] = status['figures']
            path.write_text(json.dumps(saved, indent=2) + '\n')


def run(output, workers=3):
    """Render in staging; replace only figure files after all plots succeed."""
    torch.set_num_threads(1)
    output = Path(output)
    with TemporaryDirectory(prefix='joint-combined-') as folder:
        staging = Path(folder)
        tasks = [(output, staging, i) for i in range(len(CONDITIONS))]
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
            list(pool.map(plot_condition, tasks))
        windows = plot_summaries(output, staging)
        from analysis.evidence.length_stopped import run as plot_exact_length

        plot_exact_length(output, 4, workers, staging)
        images = sorted(staging.rglob('*.png'))
        pdfs = sorted(staging.rglob('*.pdf'))
        if len(images) != 77 or len(pdfs) != 9:
            raise ValueError(f'Incomplete figures: {len(images)} PNG, {len(pdfs)} PDF')
        destination = output / 'figs'
        old = [p for p in destination.rglob('*') if p.suffix in ('.png', '.pdf')]
        new = {destination / p.relative_to(staging) for p in images + pdfs}
        for path in images + pdfs:
            target = destination / path.relative_to(staging)
            target.parent.mkdir(parents=True, exist_ok=True)
            # Same-filesystem atomic replace is not guaranteed for /tmp; copy then rename locally.
            temporary = target.with_suffix(target.suffix + '.tmp')
            temporary.write_bytes(path.read_bytes())
            temporary.replace(target)
        for path in old:
            if path not in new:
                path.unlink()
        for path in sorted(destination.rglob('*'), key=lambda p: len(p.parts), reverse=True):
            if path.is_dir() and not any(path.iterdir()):
                path.rmdir()
    status = dict(
        stage='complete',
        layout='paired-contrast-panels-v4',
        figures=77,
        pdfs=9,
        groups=GROUP_LABELS,
        variants=VARIANTS,
        conditions=CONDITIONS,
        analysis_categories=[
            'prediction',
            'parameters',
            'observable_behavior',
            'evidence_trajectories',
            'cross_contrast_summary',
        ],
        model_result_roots=[
            str((output / group / variant).resolve()) for group in GROUP_LABELS for variant in VARIANTS
        ],
        contrast_evidence_windows=windows,
        condition_datasets={
            c: {g: group_datasets(g)[i] for g in GROUP_LABELS} for i, c in enumerate(CONDITIONS)
        },
        checkpoints={
            str(diffusion_path(output, g, v == 'forgetting').relative_to(output)): hashlib.sha256(
                diffusion_path(output, g, v == 'forgetting').read_bytes()
            ).hexdigest()
            for g in GROUP_LABELS
            for v in VARIANTS
        },
        figure_files=[str(p.relative_to(staging)) for p in images + pdfs],
        model_scope='Joint DDM: forgetting only',
        note='Saved joint analyses only; no refitting, prediction evaluation or simulation.',
    )
    (output / 'batch/combined_figures.json').write_text(json.dumps(status, indent=2) + '\n')
    update_status(output, status)
    print(json.dumps(status), flush=True)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DIFFUSION_DIR)
    parser.add_argument('--max-workers', type=int, default=3)
    args = parser.parse_args()
    run(args.output, args.max_workers)


if __name__ == '__main__':
    main()
