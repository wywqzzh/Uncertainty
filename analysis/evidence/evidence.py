"""Contrast trajectories with first-passage bridges and posterior stopping times.

This is analysis only. Observed histories condition on T and choice; simulations
retain their saved endpoints and decisions. Neither is a neural recording.
"""

import argparse
import hashlib
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

import joblib
import matplotlib

matplotlib.use('Agg')
import numpy as np
import pandas as pd
import torch
from scipy.special import erf

from uncertainty.data.datasets import (
    DATASET_PATHS,
    GROUPS,
    group_datasets,
    load_dataset,
    make_tensors,
)
from uncertainty.data.splits import select_trials
from uncertainty.models.diffusion import condition_snapshot
from uncertainty.paths import DIFFUSION_DIR, diffusion_path, simulation_path
from uncertainty.simulation.diffusion import load_state, state_path
from uncertainty.training.checkpoint import save_result
from uncertainty.training.diffusion import load_model

METHOD = 'first-passage-bridge-v1'
STOPPED_METHOD = 'fixed-cohort-stopped-process-v1'
SEEDS = (1234, 1235, 1236)
VARIANTS = {'forgetting': 'Forgetting'}
COLORS = dict(
    zip(
        ('reference', '1', '0.25', '0.125', '0.0625'),
        ('#666666', '#0072B2', '#D55E00', '#009E73', '#CC79A7'),
    )
)
GRIDS = {'onset': np.arange(101) / 10.0, 'stop': np.arange(-40, 1) / 10.0}


def bridge_distance(a, b, duration, elapsed):
    """Mean distance of a killed Brownian bridge; b=0 is a first-hit bridge.

    Drift cancels conditional on endpoints. The b=0 limit is a 3D Bessel
    bridge, not an ordinary Brownian bridge ending on the boundary.
    """
    fraction = np.clip(elapsed / duration, 0.0, 1.0)
    variance = duration * fraction * (1.0 - fraction)
    sigma = np.sqrt(np.maximum(variance, 1e-30))
    plus = a * (1.0 - fraction) + b * fraction
    minus = a * (1.0 - fraction) - b * fraction

    def folded_mean(mean):
        return sigma * np.sqrt(2.0 / np.pi) * np.exp(-0.5 * (mean / sigma) ** 2) + mean * erf(
            mean / (np.sqrt(2.0) * sigma)
        )

    denominator = -np.expm1(-2.0 * a * b / duration)
    value = folded_mean(minus) + (folded_mean(plus) - folded_mean(minus)) / np.maximum(denominator, 1e-30)
    # The analytic boundary limit avoids subtracting two nearly equal terms.
    hit = folded_mean(plus) + (elapsed / np.maximum(a, 1e-30)) * erf(plus / (np.sqrt(2.0) * sigma))
    value = np.where(b == 0.0, hit, value)
    value = np.where(elapsed <= 0.0, a, value)
    return np.where(elapsed >= duration, b, value)


def sample_categories(log_weights, generator):
    shape = log_weights.shape[:-1]
    weights = log_weights.reshape(-1, log_weights.shape[-1]).softmax(-1)
    return torch.multinomial(weights, 1, generator=generator).reshape(shape)


def hit_log_density(a, drift, time):
    return (
        a.clamp_min(1e-300).log()
        - 0.5 * math.log(2.0 * math.pi)
        - 1.5 * time.log()
        - 0.5 * (a - drift * time).square() / time
    )


def terminal_samples(solver, mass, drift, distance, choices, draws, generator):
    """Sample the joint posterior of hit time and the terminal interval endpoints."""
    n = len(choices)
    rows = torch.arange(n)
    a = distance[None, None, None, :]
    v = drift[:, :, None, None]
    time = solver.times[None, None, :, None]
    log_mass = mass.clamp_min(1e-300).log()
    log_q = torch.logsumexp(log_mass[:, :, None, :] + solver.survival(a, v, time).log(), -1)
    log_f = torch.logsumexp(log_mass[rows, choices, None] + hit_log_density(a, v, time)[rows, choices], -1)
    probability = (log_f + log_q.sum(1) - log_q[rows, choices] + solver.weights.log()).softmax(-1)
    # Stratification reduces integration noise without replacing the time distribution by its mean.
    uniform = (
        torch.arange(draws)[None] + torch.rand((n, draws), dtype=mass.dtype, generator=generator)
    ) / draws
    time_index = torch.searchsorted(probability.cumsum(-1).contiguous(), uniform.contiguous()).clamp_max(
        len(solver.times) - 1
    )
    duration = solver.times[time_index]
    u = duration[:, :, None, None]
    a = distance[None, None, None, :]
    v = drift[:, None, :, None]
    log_message = solver.survival(a, v, u).log()
    selected = torch.arange(8)[None, None, :, None] == choices[:, None, None, None]
    log_message = torch.where(selected, hit_log_density(a, v, u), log_message)
    start_index = sample_categories(log_mass[:, None] + log_message, generator)
    start = distance[start_index]
    end_grid = solver.grid
    log_kernel = (
        -0.5 * (end_grid - start[..., None] + v * u).square() / u
        + (-torch.expm1(-2.0 * start[..., None] * end_grid / u)).clamp_min(1e-300).log()
        + solver.spatial_weights.log()
    )
    end = end_grid[sample_categories(log_kernel, generator)]
    end[rows[:, None], torch.arange(draws)[None], choices[:, None]] = 0.0
    return duration, start_index, start, end


@torch.no_grad()
def posterior_paths(model, batch, draws=64, seed=2026):
    """Forward-filter/backward-sample endpoint distances and conditional hit times."""
    generator = torch.Generator().manual_seed(seed)
    belief = model.belief(batch.value_indices, batch.fixations, batch.lengths)
    drift = model.race_drifts(belief)
    solver, boundary = model.race, model.boundary
    n, steps = batch.fixations.shape
    forward = drift.new_zeros((n, steps, 8, len(solver.grid)))
    mass, _, _ = solver.start(drift[:, 0], boundary)
    if steps:
        forward[:, 0] = mass
    for step in range(1, steps):
        index = (batch.lengths > step).nonzero().flatten()
        if len(index):
            mass[index] = solver.propagate(mass[index], drift[index, step])
            forward[index, step] = mass[index]
    distances = drift.new_full((n, draws, steps + 2, 8), torch.nan)
    distances[:, :, 0] = boundary
    duration = drift.new_empty((n, draws))
    state_index = torch.zeros((n, draws, 8), dtype=torch.long)
    for zero in (False, True):
        index = ((batch.lengths == 0) == zero).nonzero().flatten()
        if not len(index):
            continue
        prior = mass.new_ones((len(index), 8, 1)) if zero else mass[index]
        grid = boundary.reshape(1) if zero else solver.grid
        part = terminal_samples(
            solver, prior, drift[index, batch.lengths[index]], grid, batch.choices[index], draws, generator
        )
        duration[index], state_index[index] = part[:2]
        rows, samples = index[:, None], torch.arange(draws)[None]
        distances[rows, samples, batch.lengths[index, None]] = part[2]
        distances[rows, samples, batch.lengths[index, None] + 1] = part[3]
    for step in range(steps, 1, -1):
        index = (batch.lengths >= step).nonzero().flatten()
        if not len(index):
            continue
        v = drift[index, step - 1]
        # The row correction matches the fitted solver's normalized killed transition.
        tilt = (-v[..., None] * (solver.grid - solver.max_distance / 2.0)).exp()
        row_sum = tilt @ solver.zero_drift_kernel.T
        correction = (
            solver.survival(solver.grid, v[..., None], v.new_tensor(1.0)).log()
            - row_sum.clamp_min(1e-300).log()
        )
        kernel = solver.zero_drift_kernel[:, state_index[index]].movedim(0, -1)
        log_weights = (forward[index, step - 2].clamp_min(1e-300).log() + correction)[:, None]
        state_index[index] = sample_categories(log_weights + kernel.clamp_min(1e-300).log(), generator)
        distances[index, :, step - 1] = solver.grid[state_index[index]]
    return dict(
        distance=distances.numpy(),
        duration=duration.numpy(),
        drift=drift.numpy(),
        lengths=batch.lengths.numpy(),
        choices=batch.choices.numpy(),
        truncated=np.zeros(n, dtype=bool),
    )


def simulation_paths(simulation, boundary):
    n = len(simulation.lengths)
    distance = np.concatenate((np.full((n, 1, 8), boundary), boundary - simulation.evidence), 1)
    duration = simulation.decision_times[np.arange(n), simulation.lengths] - simulation.lengths
    return dict(
        distance=distance[:, None],
        duration=duration[:, None],
        lengths=simulation.lengths,
        choices=simulation.choices,
        truncated=simulation.truncated,
    )


def aligned_terms(paths, boundary, grid, alignment):
    """Per-task first moments and survival weights, averaged over posterior draws."""
    n, draws = paths['duration'].shape
    end = paths['lengths'][:, None] + paths['duration']
    if alignment == 'stopped':
        count = min(np.searchsorted(grid, end.max()) + 1, len(grid))
        if count < len(grid):
            # Beyond the last hit, reuse terminal values instead of evaluating
            # identical bridges over a long flat tail.
            numerator, weight = aligned_terms(paths, boundary, grid[:count], alignment)
            extra = len(grid) - count
            return (
                np.pad(numerator, ((0, 0), (0, extra), (0, 0)), mode='edge'),
                np.pad(weight, ((0, 0), (0, extra)), mode='edge'),
            )
    absolute = np.broadcast_to(grid, (n, draws, len(grid))).copy()
    if alignment == 'stop':
        absolute += end[..., None]
    if alignment == 'stopped':
        # Keep completed trials in the original cohort, frozen at their terminal
        # evidence. This is a stopped process, not post-decision accumulation.
        absolute = np.minimum(absolute, end[..., None])
    valid = (absolute >= 0.0) & (absolute <= end[..., None]) & ~paths['truncated'][:, None, None]
    interval = np.clip(np.floor(absolute).astype(int), 0, paths['lengths'][:, None, None])
    a = np.take_along_axis(paths['distance'], interval[..., None], axis=2)
    b = np.take_along_axis(paths['distance'], interval[..., None] + 1, axis=2)
    duration = np.where(interval == paths['lengths'][:, None, None], paths['duration'][..., None], 1.0)
    mean = bridge_distance(a, b, duration[..., None], (absolute - interval)[..., None])
    evidence = 1.0 - mean / boundary
    chosen = np.take_along_axis(evidence, paths['choices'][:, None, None, None], axis=-1)[..., 0]
    other = (evidence.sum(-1) - chosen) / 7.0
    values = np.stack((chosen, other), -1)
    return np.where(valid[..., None], values, 0.0).mean(1), valid.mean(1)


def mean_trial_drift(drift, lengths, duration, choices):
    """Time-average each trial's drift, then integrate over its hit-time draws."""
    rows = np.arange(len(lengths))
    active = np.arange(drift.shape[1])[None] < lengths[:, None]
    before = np.where(active[..., None], drift, 0.0).sum(1)
    integral = before[:, None] + duration[..., None] * drift[rows, lengths, None]
    average = (integral / (lengths[:, None] + duration)[..., None]).mean(1)
    chosen = average[rows, choices]
    return np.stack((chosen, (average.sum(-1) - chosen) / 7.0), -1)


def summarize_drift(numerator, weight, source, boundary, seed):
    """Task-cluster bootstrap: repeated simulation seeds stay within a task."""
    rng = np.random.default_rng(seed)
    estimate = numerator.sum(0) / weight.sum()
    samples = []
    for _ in range(20):
        index = rng.integers(len(weight), size=(50, len(weight)))
        samples.append(numerator[index].sum(1) / weight[index].sum(1)[:, None])
    low, high = np.quantile(np.concatenate(samples), [0.025, 0.975], axis=0)
    return pd.DataFrame(
        [
            dict(
                source=source,
                signal=signal,
                mean=estimate[j],
                ci_low=low[j],
                ci_high=high[j],
                mean_per_boundary=estimate[j] / boundary,
                tasks=int((weight > 0).sum()),
                effective_tasks=float(weight.sum()),
                bootstrap_samples=1000,
            )
            for j, signal in enumerate(('Chosen', 'Unchosen'))
        ]
    )


def analyze_stopped_condition(
    task,
    *,
    loader=load_model,
    snapshot_factory=condition_snapshot,
    retain_trials=False,
):
    """New analysis cache; preserve checkpoints, simulations and old alignments."""
    output, group, variant, dataset, draws, seed = task
    torch.set_num_threads(2)
    checkpoint = diffusion_path(output, group, variant == 'forgetting')
    model, geometry, record = loader(checkpoint, 'cpu')
    if record['evaluation_stage'] != 'test_finalized':
        raise ValueError('Evidence analysis requires finalized joint results.')
    data = checkpoint.parent / 'data' / dataset
    cache = data / 'stopped_evidence.joblib'
    metadata = dict(
        method=STOPPED_METHOD,
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        draws=draws,
        seed=seed,
        simulation_seeds=SEEDS,
    )
    if retain_trials:
        metadata['retain_trials'] = True
    if cache.exists():
        saved = joblib.load(cache)
        if saved['metadata'] == metadata:
            return saved
    condition = record['config']['model']['joint_contrast']['datasets'].index(dataset)
    snapshot = snapshot_factory(model, record['config'], geometry, condition)
    frame = select_trials(
        joblib.load(DATASET_PATHS[dataset]), dataset, record['config']['data']['yaya_reveal_radius']
    )
    prepared = load_dataset(dataset, record['config'], split={'analysis': frame.trial_uid.to_list()})
    batch = make_tensors(prepared, record['config'], 'cpu')['analysis']
    boundary = float(snapshot.boundary)
    grid = np.arange(10 * max(int(batch.lengths.max()) + 1, 31) + 1) / 10.0
    moments, completions, speeds, half_moments = [], [], [], [[], []]
    for start in range(0, len(frame), 16):
        part = batch.select(slice(start, start + 16))
        part.fixations = part.fixations[:, : int(part.lengths.max())]
        paths = posterior_paths(snapshot, part, draws, seed + start)
        moments.append(aligned_terms(paths, boundary, grid, 'stopped'))
        end = paths['lengths'][:, None] + paths['duration']
        completions.append((end[..., None] <= grid).mean(1))
        speeds.append(
            mean_trial_drift(paths['drift'], paths['lengths'], paths['duration'], paths['choices'])
        )
        for half in range(2):
            subset = dict(
                paths, distance=paths['distance'][:, half::2], duration=paths['duration'][:, half::2]
            )
            half_moments[half].append(aligned_terms(subset, boundary, grid, 'stopped')[0])
        if start % 800 == 0:
            print(
                json.dumps(
                    dict(
                        stage='stopped_evidence',
                        group=group,
                        variant=variant,
                        dataset=dataset,
                        trials_done=start + len(part.lengths),
                        trials=len(frame),
                    )
                ),
                flush=True,
            )
    num, weight = (np.concatenate([p[j] for p in moments]) for j in (0, 1))
    table = summarize(num, weight, grid, 'stopped', 'Inferred')
    table['completed_fraction'] = np.tile(np.concatenate(completions).mean(0), 2)
    half_means = [np.concatenate(parts).mean(0) for parts in half_moments]
    error = float(np.abs(half_means[0] - half_means[1]).max())
    speed = np.concatenate(speeds)
    tables = [table]
    speed_tables = [summarize_drift(speed, np.ones(len(frame)), 'Inferred', boundary, seed)]
    trial_tables = [
        pd.DataFrame(
            dict(
                trial_uid=frame.trial_uid.to_numpy(),
                source='Inferred',
                chosen_drift=speed[:, 0],
                other_drift=speed[:, 1],
                weight=1.0,
            )
        )
    ]
    trial_trajectories = None
    if retain_trials:
        trial_trajectories = dict(
            observed=num[:, :, 0] / weight,
            observed_lengths=batch.lengths.numpy(),
            grid=grid,
            simulations=[],
        )
    del moments, completions, half_moments, half_means
    sim_num, sim_weight = np.zeros_like(num), np.zeros_like(weight)
    sim_completed, sim_speed, sim_valid = np.zeros_like(weight), np.zeros_like(speed), np.zeros(len(frame))
    truncations = {}
    for sim_seed in SEEDS:
        source = simulation_path(checkpoint.parent / 'data', dataset, seed=sim_seed)
        generated = joblib.load(source)
        np.testing.assert_array_equal(generated.trial_uid, frame.trial_uid)
        simulation = load_state(state_path(source, sim_seed))
        paths = simulation_paths(simulation, boundary)
        if retain_trials:
            seed_values, seed_weights, seed_speed = [], [], []
        truncations[sim_seed] = int(paths['truncated'].sum())
        for start in range(0, len(frame), 128):
            section = slice(start, start + 128)
            part = {key: value[section] for key, value in paths.items()}
            values, valid = aligned_terms(part, boundary, grid, 'stopped')
            sim_num[section] += values / len(SEEDS)
            sim_weight[section] += valid / len(SEEDS)
            keep = ~part['truncated']
            end = part['lengths'] + part['duration'][:, 0]
            sim_completed[section] += ((end[:, None] <= grid) & keep[:, None]) / len(SEEDS)
            with torch.no_grad():
                drift = snapshot.race_drifts(torch.from_numpy(simulation.beliefs[section])).numpy()
            speed = mean_trial_drift(drift, part['lengths'], part['duration'], part['choices'])
            if retain_trials:
                seed_values.append(values[:, :, 0])
                seed_weights.append(valid)
                seed_speed.append(speed)
            sim_speed[section] += np.where(keep[:, None], speed, 0.0) / len(SEEDS)
            sim_valid[section] += keep / len(SEEDS)
        if retain_trials:
            trial_trajectories['simulations'].append(
                dict(
                    seed=sim_seed,
                    lengths=paths['lengths'],
                    truncated=paths['truncated'],
                    values=np.concatenate(seed_values),
                    weights=np.concatenate(seed_weights),
                    speed=np.concatenate(seed_speed),
                )
            )
        del paths, simulation
    table = summarize(sim_num, sim_weight, grid, 'stopped', 'Simulated')
    table['completed_fraction'] = np.tile(sim_completed.sum(0) / sim_weight.sum(0), 2)
    tables.append(table)
    speed_tables.append(summarize_drift(sim_speed, sim_valid, 'Simulated', boundary, seed))
    trial_tables.append(
        pd.DataFrame(
            dict(
                trial_uid=frame.trial_uid.to_numpy(),
                source='Simulated',
                chosen_drift=sim_speed[:, 0] / np.maximum(sim_valid, 1e-300),
                other_drift=sim_speed[:, 1] / np.maximum(sim_valid, 1e-300),
                weight=sim_valid,
            )
        )
    )
    table = pd.concat(tables, ignore_index=True).assign(variant=variant, dataset=dataset, boundary=boundary)
    speed_table = pd.concat(speed_tables, ignore_index=True).assign(
        variant=variant, dataset=dataset, boundary=boundary
    )
    saved = dict(
        metadata=metadata,
        table=table,
        speed=speed_table,
        trial_speed=pd.concat(trial_tables, ignore_index=True),
        trials=len(frame),
        truncated_simulations=truncations,
        half_sample_max_difference=error,
    )
    if retain_trials:
        saved['trial_trajectories'] = trial_trajectories
    save_result(cache, saved)
    print(
        json.dumps(
            dict(
                stage='stopped_evidence_complete',
                group=group,
                variant=variant,
                dataset=dataset,
                half_sample_max_difference=error,
            )
        ),
        flush=True,
    )
    return saved


def run_stopped(output, groups, workers=5, draws=64, seed=2026):
    tasks = [
        (output, group, variant, dataset, draws, seed)
        for group in groups
        for variant in VARIANTS
        for dataset in group_datasets(group)
    ]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        results = list(pool.map(analyze_stopped_condition, tasks))
    for group in groups:
        datasets = group_datasets(group)
        contrasts = dict(zip(datasets, ('reference', '1', '0.25', '0.125', '0.0625')))
        selected = [saved for task, saved in zip(tasks, results) if task[1] == group]
        folder = output / group / 'comparison'
        for key, name in (('table', 'stopped_evidence'), ('speed', 'drift_speed')):
            table = pd.concat([saved[key] for saved in selected], ignore_index=True)
            table['contrast'] = table.dataset.map(contrasts)
            table.to_csv(folder / f'{name}.csv', index=False)
        (folder / 'stopped_evidence.json').write_text(
            json.dumps(
                dict(
                    method=STOPPED_METHOD,
                    draws=draws,
                    seed=seed,
                    simulation_seeds=SEEDS,
                    bootstrap_samples=1000,
                    note='Fixed completed-trial cohort, evidence frozen at STOP; truncated simulations excluded and counted. '
                    'Trajectory bands: task-cluster SEM. Drift: per-trial time average with task-bootstrap 95% CI. '
                    'Inferred evidence conditions on observed T and choice; model time is not seconds.',
                    diagnostics=[
                        dict(
                            dataset=task[3],
                            variant=task[2],
                            half_sample_max_difference=saved['half_sample_max_difference'],
                            truncated_simulations=saved['truncated_simulations'],
                        )
                        for task, saved in zip(tasks, results)
                        if task[1] == group
                    ],
                ),
                indent=2,
            )
            + '\n'
        )


def summarize(numerator, weight, grid, alignment, source):
    count = weight.sum(0)
    tasks = (weight > 0.0).sum(0)
    mean = numerator.sum(0) / np.maximum(count[:, None], 1e-300)
    residual = numerator - weight[..., None] * mean
    sem = np.sqrt((residual**2).sum(0) * tasks[:, None] / np.maximum(tasks[:, None] - 1, 1)) / np.maximum(
        count[:, None], 1e-300
    )
    rows = []
    for col, signal in enumerate(('Chosen', 'Unchosen')):
        for j, x in enumerate(grid):
            rows.append(
                dict(
                    source=source,
                    alignment=alignment,
                    signal=signal,
                    x=float(x),
                    mean=float(mean[j, col]) if count[j] else np.nan,
                    sem=float(sem[j, col]) if count[j] else np.nan,
                    tasks=int(tasks[j]),
                    expected_tasks=float(count[j]),
                    support=float(count[j] / len(weight)),
                )
            )
    return pd.DataFrame(rows)


def run(output, group, workers=5, draws=64, seed=2026):
    run_stopped(output, [group], workers, draws, seed)
    if all((output / g / 'comparison/stopped_evidence.csv').exists() for g in GROUPS):
        from analysis.evidence.combined import contrast_evidence

        contrast_evidence(output, output / 'figs/summary')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=GROUPS)
    parser.add_argument(
        '--stopped-process',
        action='store_true',
        help='Compute fixed-cohort evidence and drift summaries; keep previous alignment caches.',
    )
    parser.add_argument('--output', type=Path, default=DIFFUSION_DIR)
    parser.add_argument('--max-workers', type=int, default=5)
    parser.add_argument('--draws', type=int, default=64)
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()
    if args.stopped_process:
        groups = [args.group] if args.group else list(GROUPS)
        run_stopped(args.output, groups, args.max_workers, args.draws, args.seed)
        if all((args.output / g / 'comparison/stopped_evidence.csv').exists() for g in GROUPS):
            from analysis.evidence.combined import contrast_evidence

            contrast_evidence(args.output, args.output / 'figs/summary')
    else:
        for group in [args.group] if args.group else GROUPS:
            run(args.output, group, args.max_workers, args.draws, args.seed)


if __name__ == '__main__':
    main()
