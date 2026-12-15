"""Shared diagnostics, numerical audit and simulation for joint diffusion fits."""

from copy import deepcopy
from dataclasses import fields

import joblib
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import MaxNLocator, PercentFormatter
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance

from analysis.prediction.baseline import GLOBAL_BLOCKS, heatmap_weights, save, subplots
from uncertainty.data.datasets import make_tensors
from uncertainty.evaluation.prediction import predict
from uncertainty.experiments.artifacts import simulation_path
from uncertainty.models.race_snapshot import build_model
from uncertainty.simulation.diffusion import BoundarySimulation, simulate_adaptive_race

COLORS = ['#315b8a', '#a66e29', '#397c5b']


def plot_drift_weights(model, output, note=None):
    hidden = model.drift_encoder[0]
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), layout='constrained')
    arrays = [
        hidden.weight.detach().cpu().numpy()[:, :14],
        hidden.weight.detach().cpu().numpy()[:, 14:],
        model.drift_head.weight.detach().cpu().numpy(),
    ]
    for ax, values, title in zip(
        [axes[0, 0], axes[0, 1], axes[1, 0]],
        arrays,
        ['Node value to hidden', 'Node entropy to hidden', 'Hidden to path score'],
    ):
        limit = max(float(abs(values).max()), 1e-12)
        handle = ax.imshow(values, cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto')
        ax.set(title=title, xlabel='Input unit', ylabel='Output unit')
        figure.colorbar(handle, ax=ax, shrink=0.8)
    axes[1, 1].bar(np.arange(1, 9), model.drift_head.bias.detach().cpu().numpy())
    axes[1, 1].set(title='Path score bias', xlabel='Path', ylabel='Bias')
    save(figure, output / '2.3_drift_readout_weights.png', note)
    figure, ax = plt.subplots(figsize=(8, 5), layout='constrained')
    weights = model.drift_encoder[2].weight.detach().cpu().numpy()
    limit = max(float(abs(weights).max()), 1e-12)
    handle = ax.imshow(weights, cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto')
    ax.set(title='Hidden layer transition', xlabel='First hidden unit', ylabel='Second hidden unit')
    figure.colorbar(handle, ax=ax, shrink=0.8)
    save(figure, output / '2.6_hidden_layer_transition.png')


def plot_prediction_comparison(
    records,
    output,
    note='Identical TEST trials; validation-selected checkpoint; first-passage STOP and choice.',
):
    rows = []
    for name, record in records.items():
        for subset in ('train', 'validation', 'test'):
            rows.append(
                dict(
                    model=name,
                    subset=subset,
                    parameters=record['parameter_count'],
                    epochs=record['epochs'],
                    best_epoch=record['best_epoch'],
                    **{
                        key: record[subset][key]
                        for key in (
                            'fixation_top1',
                            'stop_top1',
                            'terminal_stop_top1',
                            'choice_top1',
                            'selection_score',
                            'stopping_time_nll_mean',
                        )
                    },
                )
            )
    table = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), layout='constrained')
    test = table[table.subset == 'test']
    for ax, key, title in zip(
        axes,
        ['fixation_top1', 'stop_top1', 'terminal_stop_top1', 'choice_top1'],
        ['Fixation top1', 'Overall STOP/continue top1', 'Terminal STOP top1', 'Choice top1'],
    ):
        bars = ax.bar(np.arange(len(test)), test[key], color=COLORS[: len(test)])
        ax.bar_label(bars, labels=[f'{v * 100:.1f}' for v in test[key]], padding=4, fontsize=9)
        ax.set(
            xticks=np.arange(len(test)),
            xticklabels=[name.replace(' ', '\n') for name in test.model],
            ylim=(0, 1),
            title=title,
        )
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[['top', 'right']].set_visible(False)
    save(fig, output / '1.3_prediction_comparison.png', note)
    return table


def plot_counts(
    counts, output, note='All paired legal tasks; stochastic simulation; max_fixations=30.', *, figure=None
):
    x = np.arange(max(int(v.max()) for v in counts.values()) + 1)
    fig, axes = subplots(1, 3, figsize=(15, 4.5), layout='constrained', figure=figure)
    rows = []
    for (name, values), color in zip(counts.items(), ['#333333'] + COLORS):
        probability = np.bincount(values, minlength=len(x)) / len(values)
        for ax, y in zip(axes, [probability, [(values >= t).mean() for t in x], np.cumsum(probability)]):
            ax.plot(x, y, 'o-' if name == 'Real' else 'o--', color=color, ms=3, label=name)
        rows.append(
            dict(
                model=name,
                mean=float(values.mean()),
                sd=float(values.std()),
                short_le_4=float((values <= 4).mean()),
                tail_ge_10=float((values >= 10).mean()),
                **distribution_distances(counts['Real'], values),
                trials=len(values),
            )
        )
    for ax, title in zip(axes, ['Fixation count distribution', 'Survival', 'Cumulative distribution']):
        ax.set(title=title, xlabel='Fixation count', ylabel='Proportion')
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].legend(frameon=False, fontsize=9)
    save(fig, output / '3.1_fixation_count_comparison.png', note)
    return pd.DataFrame(rows)


def distribution_distances(real, simulated):
    size = max(int(real.max()), int(simulated.max())) + 1
    p = np.bincount(real, minlength=size) / len(real)
    q = np.bincount(simulated, minlength=size) / len(simulated)
    return dict(
        wasserstein=float(wasserstein_distance(real, simulated)),
        total_variation=float(abs(p - q).sum() / 2),
        jensen_shannon=float(jensenshannon(p, q) ** 2),
    )


@torch.no_grad()
def numerical_audit(model, record, prepared, device):
    batch = make_tensors(prepared, record['config'], device)['validation']
    coarse = predict(model, batch, 64)
    config = deepcopy(record['config'])
    config['model']['adaptive_race'].update(grid_size=769, max_distance=80.0, quadrature_order=96)
    fine = build_model(config, prepared['geometry']).to(device).eval()
    state = fine.state_dict()
    state.update({k: v for k, v in model.state_dict().items() if not k.startswith('race.')})
    fine.load_state_dict(state)
    reference = predict(fine, batch, 16)
    active = np.arange(coarse.stop_probabilities.shape[1])[None] <= batch.lengths.cpu().numpy()[:, None]
    stop_error = float(abs(coarse.stop_probabilities - reference.stop_probabilities)[active].max())
    choice_error = float(abs(coarse.choice_probabilities - reference.choice_probabilities).max())
    solver, tail = model.race, 0.0
    for start in range(0, len(batch.lengths), 64):
        part = batch.select(slice(start, start + 64))
        belief = model.belief(part.value_indices, part.fixations, part.lengths)
        drift = model.race_drifts(belief)
        a, v = model.boundary, drift[:, 0]
        omitted = torch.special.ndtr(a - v - solver.max_distance)
        omitted = omitted - (2 * v * a + torch.special.log_ndtr(-solver.max_distance - a - v)).exp()
        conditional = omitted.clamp_min(0.0) / solver.survival(a, v, v.new_tensor(1.0))
        tail = max(tail, float(conditional.max()))
        mass, _, _ = solver.start(v, model.boundary)
        lengths = part.lengths.cpu()
        for step in range(1, drift.shape[1]):
            index = (lengths >= step).nonzero().flatten().to(device)
            if len(index):
                tail = max(tail, float(solver.tail_mass(mass[index], drift[index, step]).max()))
                mass = mass.index_copy(0, index, solver.propagate(mass[index], drift[index, step]))
    return dict(
        validation_trials=len(batch.lengths),
        max_stop_error=stop_error,
        max_choice_error=choice_error,
        max_tail_fraction=tail,
        reference=config['model']['adaptive_race'],
        passed=bool(stop_error < 0.005 and choice_error < 0.005 and tail < 1e-6),
    )


def plot_weights(record, output):
    weights = record['state_dict']['fixation_head.weight'].T
    fig, axes = plt.subplots(3, 1, figsize=(7, 11), layout='constrained')
    for ax, (name, block, labels) in zip(axes, GLOBAL_BLOCKS):
        handle = heatmap_weights(
            ax, weights[block], name, np.arange(1, 15), labels, float(abs(weights).max())
        )
        fig.colorbar(handle, ax=ax, shrink=0.8)
    save(fig, output / '2.4_fixation_weights.png')


def plot_memory(record, model, output, *, figure=None):
    history = pd.DataFrame(record['history'])
    retention = float(model.belief.memory_retention.detach())
    fig, axes = subplots(1, 2, figsize=(11, 4.5), layout='constrained', figure=figure)
    axes[0].plot(history.epoch, history.memory_retention, color=COLORS[1])
    axes[0].axvline(record['best_epoch'], color='gray', ls=':')
    axes[0].set(title='Learned memory retention', xlabel='Epoch', ylabel='Retention per fixation')
    age = np.arange(31)
    axes[1].plot(age, np.ones_like(age), '--', color=COLORS[0], label='No forgetting')
    axes[1].plot(age, retention**age, color=COLORS[1], label=f'Fitted retention: {retention:.6f}')
    axes[1].set(
        title='Memory decay without new observations',
        xlabel='Fixations elapsed',
        ylabel='Remaining deviation from prior',
        ylim=(0, 1.05),
    )
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.grid(alpha=0.15)
    save(
        fig,
        output / '2.7_memory_retention.png',
        'Forgetting precedes each observation; this curve excludes refresh from central or peripheral vision.',
    )


def revisit_opportunities(sequences):
    """Among continue states, count each previously visited node as an opportunity."""
    size = max(map(len, sequences), default=0) + 1
    hits, opportunities = np.zeros(size), np.zeros(size)
    for sequence in sequences:
        last_seen = {}
        for step, target in enumerate(sequence):
            for node, previous in last_seen.items():
                lag = step - previous
                opportunities[lag] += 1
                hits[lag] += target == node
            last_seen[target] = step
    probability = np.divide(hits, opportunities, out=np.full(size, np.nan), where=opportunities > 0)
    return pd.DataFrame(
        dict(lag=np.arange(size), returns=hits, opportunities=opportunities, probability=probability)
    ).iloc[1:]


def plot_revisits(frame, sources, seeds, output, destination, dataset):
    tables = [revisit_opportunities(frame.fixation_seq).assign(model='Real', seed=-1)]
    for name, source in sources.items():
        for seed in seeds:
            generated = joblib.load(simulation_path(source, dataset, seed=seed))
            np.testing.assert_array_equal(frame.trial_uid, generated.trial_uid)
            tables.append(revisit_opportunities(generated.fixation_seq).assign(model=name, seed=seed))
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(destination / 'revisit_by_lag.csv', index=False)
    fig, ax = plt.subplots(figsize=(9, 5), layout='constrained')
    for name, color in zip(['Real', *sources], ['#333333', *COLORS]):
        part = table[(table.model == name) & (table.opportunities >= 50)]
        curve = part.groupby('lag').probability.agg(['mean', 'min', 'max'])
        ax.plot(curve.index, curve['mean'], 'o-', color=color, ms=4, label=name)
        if name != 'Real':
            ax.fill_between(curve.index, curve['min'], curve['max'], color=color, alpha=0.12)
    ax.set(
        title='Return probability by memory age',
        xlabel='Fixations since last visit',
        ylabel='P(next fixation returns to node)',
    )
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=0.15)
    ax.legend(frameon=False)
    save(
        fig,
        output / '3.2_revisit_by_lag.png',
        'Continue states; denominator: previously visited node opportunities; bins need 50 opportunities.\n'
        'Shading: simulation-seed range. Lag also covaries with search history.',
    )


def simulate_frame(frame, model, geometry, seed):
    device = next(model.parameters()).device
    values = torch.tensor(np.stack(frame.node_values), dtype=torch.long, device=device) - 1
    parts = [
        simulate_adaptive_race(model, values[start : start + 256], max_fixations=30, seed=seed + start)
        for start in range(0, len(frame), 256)
    ]
    simulation = BoundarySimulation(
        **{
            f.name: np.concatenate([getattr(part, f.name) for part in parts])
            for f in fields(BoundarySimulation)
        }
    )
    rows = frame.copy(deep=True)
    rows['fixation_seq'] = [tuple(seq[:n]) for seq, n in zip(simulation.fixations, simulation.lengths)]
    rows['chosen_path'] = [tuple(geometry.paths[index]) for index in simulation.choices]
    rewards = np.stack(frame.node_values)[:, geometry.paths - 1].sum(-1)
    rows['chosen_path_value'] = rewards[np.arange(len(rows)), simulation.choices]
    rows['optimal_path_value'] = rewards.max(-1)
    rows['optimal_path'] = [tuple(geometry.paths[index]) for index in rewards.argmax(-1)]
    rows['is_optimal'] = rows.chosen_path_value == rows.optimal_path_value
    rows['choice_valid'], rows['trial_error'] = True, 0
    return rows, simulation


def plot_evidence(frame, model, simulation, output, *, figure=None):
    fig, axes = subplots(2, 3, figsize=(15, 8), layout='constrained', figure=figure)
    for ax, count in zip(axes.flat, [3, 4, 6, 8, 10, 12]):
        indices = np.flatnonzero((simulation.lengths == count) & ~simulation.truncated)
        if not len(indices):
            ax.set_axis_off()
            continue
        index = indices[len(indices) // 2]
        times = np.r_[0.0, simulation.decision_times[index, : count + 1]]
        evidence = np.vstack((np.zeros(8), simulation.evidence[index, : count + 1]))
        boundary = np.r_[float(model.boundary.detach()), simulation.boundaries[index, : count + 1]]
        for path in range(8):
            winner = path == simulation.choices[index]
            ax.plot(
                times,
                evidence[:, path],
                color=plt.cm.tab10(path),
                alpha=1 if winner else 0.35,
                lw=2.5 if winner else 1.0,
                label=f'Path {path + 1}',
            )
        ax.plot(times, boundary, 'k--', lw=2, label='Boundary')
        ax.set(
            title=f'Trial {int(frame.iloc[index].trial_uid)}: {count} fixations',
            xlabel='Decision interval time',
            ylabel='Evidence',
        )
    axes[0, 0].legend(ncol=3, fontsize=7, frameon=False)
    save(
        fig,
        output / '4.1_evidence_trajectories.png',
        'Sampled latent endpoints; first crossings are continuous; evidence lines join snapshots.',
    )


def plot_stop_by_length(records, output, destination):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    rows = []
    for name, record in records.items():
        metrics = record['test']
        lengths = np.asarray(metrics['trial_fixation_count'])
        hits = np.asarray(metrics['trial_terminal_stop_hits1'])
        probability = np.exp(-np.asarray(metrics['trial_terminal_stop_nll']))
        x, accuracy, mean_probability = [], [], []
        for count in np.unique(lengths):
            select = lengths == count
            row = dict(
                model=name,
                fixations=int(count),
                trials=int(select.sum()),
                terminal_top1=float(hits[select].mean()),
                mean_stop_probability=float(probability[select].mean()),
            )
            rows.append(row)
            if row['trials'] >= 10:
                x.append(count)
                accuracy.append(row['terminal_top1'])
                mean_probability.append(row['mean_stop_probability'])
        axes[0].plot(x, accuracy, 'o-', ms=4, label=name)
        axes[1].plot(x, mean_probability, 'o-', ms=4, label=name)
    for ax, title in zip(axes, ['Terminal STOP top1', 'Mean terminal STOP probability']):
        ax.set(title=title, xlabel='Observed fixation count', ylabel='Proportion', ylim=(0, 1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=0.15)
    axes[0].legend(frameon=False)
    axes[1].axhline(0.5, color='gray', ls=':', lw=1)
    save(
        fig,
        output / '1.5_terminal_stop_by_length.png',
        'Post-hoc grouping by observed length; bins with fewer than 10 TEST trials omitted from curves, retained in CSV.',
    )
    pd.DataFrame(rows).to_csv(destination / 'terminal_stop_by_length.csv', index=False)
