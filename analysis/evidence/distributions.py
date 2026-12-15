"""Posterior path trajectories and summaries shared by joint DDM analyses."""

import math

import numpy as np
import pandas as pd
import torch

GROUP_WIDTH = 2


def length_groups(lengths):
    return np.asarray(lengths) // GROUP_WIDTH


def group_labels(maximum):
    return [f'{start}-{start + GROUP_WIDTH - 1}' for start in range(0, int(maximum) + 1, GROUP_WIDTH)]


def terminal_message(solver, mass, drift, distance, choices):
    """Winner likelihood conditional on its starting distance, integrating hit time."""
    time = solver.times[None, None, :, None]
    a = distance[None, None, None, :]
    v = drift[:, :, None, None]
    survival = (mass[:, :, None, :] * solver.survival(a, v, time)).sum(-1)
    log_survival = survival.clamp_min(1e-300).log()
    rows = torch.arange(len(choices), device=choices.device)
    other = log_survival.sum(1) - log_survival[rows, choices]
    a = distance[None, None, :]
    time = solver.times[None, :, None]
    v = drift[rows, choices, None, None]
    log_density = a.clamp_min(1e-300).log() - 0.5 * math.log(2 * math.pi)
    log_density = log_density - 1.5 * time.log() - 0.5 * (a - v * time).square() / time
    log_joint = log_density + other[:, :, None] + solver.weights.log()[None, :, None]
    log_message = torch.logsumexp(log_joint, 1)
    message = (log_message - log_message.max(-1, keepdim=True).values).exp()
    chosen_mass = mass[rows, choices]
    log_time_mass = torch.logsumexp(log_joint + chosen_mass.clamp_min(1e-300).log()[:, None, :], -1)
    mean_time = (log_time_mass.softmax(-1) * solver.times).sum(-1)
    return message, mean_time


def backward_step(solver, drift, message):
    """Adjoint killed transition, using the filter's shared Gaussian kernel."""
    survival = solver.survival(solver.grid, drift[:, None], drift.new_tensor(1.0))
    if float(drift.abs().max()) * solver.max_distance > 600.0:
        kernel = solver.transition(drift)
        kernel *= (survival / kernel.sum(-1).clamp_min(1e-300))[:, :, None]
        return (kernel @ message[:, :, None]).squeeze(-1)
    tilt = (-drift[:, None] * (solver.grid - solver.max_distance / 2.0)).exp()
    row_sum = tilt @ solver.zero_drift_kernel.T
    return ((tilt * message) @ solver.zero_drift_kernel.T) * survival / row_sum.clamp_min(1e-300)


@torch.no_grad()
def inferred_evidence(model, batch):
    """Smooth the chosen diffusion at interval endpoints given observed T and winner.

    Forward masses condition on survival. The backward message conditions on
    the observed winner in the terminal interval. These are latent posterior
    means, not measured evidence. A terminal hit equals B by construction.
    """
    beliefs = model.belief(batch.value_indices, batch.fixations, batch.lengths)
    drift = model.race_drifts(beliefs)
    n, steps = len(batch.lengths), batch.fixations.shape[1]
    rows = torch.arange(n)
    solver, boundary = model.race, model.boundary
    selected = drift.new_full((n, steps + 2), torch.nan)
    times = torch.full_like(selected, torch.nan)
    selected[:, 0], times[:, 0] = 0.0, 0.0
    forward = drift.new_zeros((n, steps, len(solver.grid)))
    mass, _, _ = solver.start(drift[:, 0], boundary)
    if steps:
        forward[:, 0] = mass[rows, batch.choices]
    for step in range(1, steps):
        index = (batch.lengths > step).nonzero().flatten()
        if len(index):
            mass[index] = solver.propagate(mass[index], drift[index, step])
            forward[index, step] = mass[index, batch.choices[index]]
    terminal_drift = drift[rows, batch.lengths]
    message, duration = terminal_message(solver, mass, terminal_drift, solver.grid, batch.choices)
    zero = batch.lengths == 0
    if zero.any():
        _, duration[zero] = terminal_message(
            solver,
            mass.new_ones((int(zero.sum()), 8, 1)),
            terminal_drift[zero],
            boundary.reshape(1),
            batch.choices[zero],
        )
    for step in range(steps, 0, -1):
        index = (batch.lengths >= step).nonzero().flatten()
        if not len(index):
            continue
        posterior = forward[index, step - 1] * message[index]
        posterior = posterior / posterior.sum(-1, keepdim=True)
        selected[index, step] = boundary - (posterior * solver.grid).sum(-1)
        times[index, step] = step
        if step > 1:
            v = drift[index, step - 1, batch.choices[index]]
            previous = backward_step(solver, v, message[index])
            message[index] = previous / previous.max(-1, keepdim=True).values.clamp_min(1e-300)
    selected[rows, batch.lengths + 1] = boundary
    times[rows, batch.lengths + 1] = batch.lengths + duration
    return dict(
        evidence=selected.numpy(),
        times=times.numpy(),
        lengths=batch.lengths.numpy(),
        choices=batch.choices.numpy(),
        truncated=np.zeros(n, dtype=bool),
    )


def chosen_simulation(simulation):
    n, steps = simulation.evidence.shape[:2]
    evidence = simulation.evidence[
        np.arange(n)[:, None], np.arange(steps)[None], simulation.choices[:, None]
    ]
    evidence = np.column_stack((np.zeros(n), evidence))
    times = np.column_stack((np.zeros(n), simulation.decision_times))
    return dict(
        evidence=evidence,
        times=times,
        lengths=simulation.lengths,
        choices=simulation.choices,
        truncated=simulation.truncated,
    )


def trajectory_means(trajectories, labels, *, progress, seed):
    groups = length_groups(trajectories['lengths'])
    valid = ~trajectories['truncated']
    end = np.array([t[n + 1] for t, n in zip(trajectories['times'], trajectories['lengths'])])
    grid = (
        np.linspace(0.0, 1.0, 101)
        if progress
        else np.arange(0.0, math.ceil(end.max() * 4) / 4 + 0.01, 0.25)
    )
    values = np.full((len(groups), len(grid)), np.nan)
    for i in np.flatnonzero(valid):
        size = trajectories['lengths'][i] + 2
        time = trajectories['times'][i, :size]
        if progress:
            time = time / time[-1]
        values[i] = np.interp(grid, time, trajectories['evidence'][i, :size], right=np.nan)
    rows = []
    for group, name in enumerate(labels):
        part = values[(groups == group) & valid]
        count = np.isfinite(part).sum(0)
        total = np.nansum(part, 0)
        mean = np.divide(total, count, out=np.full(len(grid), np.nan), where=count > 0)
        rows.extend(
            dict(
                group=name,
                seed=seed,
                x=float(x),
                n=int(n),
                total=float(s),
                mean=float(m),
                group_trials=len(part),
            )
            for x, n, s, m in zip(grid, count, total, mean)
        )
    return pd.DataFrame(rows)


def terminal_statistics(solver, mass, drift, distance, choices):
    """Backward messages and end evidence conditional on the winner and interval.

    For an unchosen path, its terminal message is its survival to the winner's
    hit time, integrated over that time. Its endpoint uses the first moment of
    the same absorbing Brownian kernel, rather than an unconstrained Gaussian.
    """
    a = distance[None, None, None, :]
    v = drift[:, :, None, None]
    u = solver.times[None, None, :, None]
    root = u.sqrt()
    first = torch.special.ndtr((a - v * u) / root)
    image = (2.0 * v * a + torch.special.log_ndtr(-(a + v * u) / root)).exp()
    survival = (first - image).clamp_min(1e-300)
    log_survival = survival.log()
    log_mass = mass.clamp_min(1e-300).log()[:, :, None, :]
    log_q = torch.logsumexp(log_mass + log_survival, -1)
    log_f = a.clamp_min(1e-300).log() - 0.5 * math.log(2.0 * math.pi)
    log_f = log_f - 1.5 * u.log() - 0.5 * (a - v * u).square() / u
    rows = torch.arange(len(choices))
    log_winner = torch.logsumexp(log_mass[rows, choices] + log_f[rows, choices], -1)
    log_others = log_q.sum(1) - log_q[rows, choices]
    log_hit = log_winner + log_others + solver.weights.log()
    hit_probability = log_hit.softmax(-1)

    log_message = torch.logsumexp(log_survival + log_hit[:, None, :, None] - log_q[:, :, :, None], 2)
    log_message[rows, choices] = torch.logsumexp(
        log_f[rows, choices] + log_others[:, :, None] + solver.weights.log()[None, :, None], 1
    )
    message = (log_message - log_message.max(-1, keepdim=True).values).exp()

    # Integrating b*K(a,b,u) over b>0 cancels the two Gaussian-density terms.
    distance_moment = ((a - v * u) * first + (a + v * u) * image).clamp_min(0.0)
    mean_distance = (mass[:, :, None, :] * distance_moment).sum(-1) / log_q.exp()
    endpoint = -(mean_distance * hit_probability[:, None]).sum(-1)
    endpoint[rows, choices] = 0.0
    return message, (hit_probability * solver.times).sum(-1), endpoint


@torch.no_grad()
def inferred_paths(model, batch):
    """Posterior endpoint means of all eight diffusions given real T and choice."""
    belief = model.belief(batch.value_indices, batch.fixations, batch.lengths)
    drift = model.race_drifts(belief)
    n, steps = batch.fixations.shape
    rows = torch.arange(n)
    solver, boundary = model.race, model.boundary
    evidence = drift.new_full((n, steps + 2, 8), torch.nan)
    times = drift.new_full((n, steps + 2), torch.nan)
    evidence[:, 0], times[:, 0] = 0.0, 0.0
    forward = drift.new_zeros((n, steps, 8, len(solver.grid)))
    mass, _, _ = solver.start(drift[:, 0], boundary)
    if steps:
        forward[:, 0] = mass
    for step in range(1, steps):
        index = (batch.lengths > step).nonzero().flatten()
        if len(index):
            mass[index] = solver.propagate(mass[index], drift[index, step])
            forward[index, step] = mass[index]
    terminal_drift = drift[rows, batch.lengths]
    message, duration, endpoint = terminal_statistics(
        solver, mass, terminal_drift, solver.grid, batch.choices
    )
    zero = batch.lengths == 0
    if zero.any():
        _, duration[zero], endpoint[zero] = terminal_statistics(
            solver,
            mass.new_ones((int(zero.sum()), 8, 1)),
            terminal_drift[zero],
            boundary.reshape(1),
            batch.choices[zero],
        )
    for step in range(steps, 0, -1):
        index = (batch.lengths >= step).nonzero().flatten()
        if not len(index):
            continue
        posterior = forward[index, step - 1] * message[index]
        posterior = posterior / posterior.sum(-1, keepdim=True)
        evidence[index, step] = boundary - (posterior * solver.grid).sum(-1)
        times[index, step] = step
        if step > 1:
            previous = backward_step(
                solver, drift[index, step - 1].reshape(-1), message[index].reshape(-1, len(solver.grid))
            ).reshape_as(message[index])
            message[index] = previous / previous.max(-1, keepdim=True).values.clamp_min(1e-300)
    evidence[rows, batch.lengths + 1] = boundary + endpoint
    times[rows, batch.lengths + 1] = batch.lengths + duration
    return dict(
        evidence=evidence.numpy(),
        times=times.numpy(),
        lengths=batch.lengths.numpy(),
        choices=batch.choices.numpy(),
        truncated=np.zeros(n, dtype=bool),
    )


def simulation_paths(simulation):
    return dict(
        evidence=np.concatenate((np.zeros((len(simulation.lengths), 1, 8)), simulation.evidence), 1),
        times=np.column_stack((np.zeros(len(simulation.lengths)), simulation.decision_times)),
        lengths=simulation.lengths,
        choices=simulation.choices,
        truncated=simulation.truncated,
    )


def path_signals(evidence, choices):
    chosen = evidence[
        np.arange(len(choices))[:, None], np.arange(evidence.shape[1])[None], choices[:, None]
    ]
    unchosen = (evidence.sum(-1) - chosen) / (evidence.shape[-1] - 1)
    return np.stack((chosen, unchosen), -1)


def aligned_summary(runs, boundary, grid, alignment, group=None):
    """Pool seed replicates, clustering the descriptive SEM by paired task."""
    totals = np.zeros((len(runs[0]['lengths']), len(grid), 2))
    counts = np.zeros(totals.shape[:2], dtype=int)
    for part in runs:
        valid = ~part['truncated']
        if group is not None:
            valid &= part['lengths'] // GROUP_WIDTH == group
        signals = path_signals(part['evidence'], part['choices']) / boundary
        for index in np.flatnonzero(valid):
            size = part['lengths'][index] + 2
            time = part['times'][index, :size].copy()
            if alignment == 'stop':
                time -= time[-1]
            values = np.column_stack(
                [
                    np.interp(grid, time, signals[index, :size, column], left=np.nan, right=np.nan)
                    for column in range(2)
                ]
            )
            use = np.isfinite(values[:, 0])
            totals[index, use] += values[use]
            counts[index, use] += 1
    count = counts.sum(0)
    tasks = (counts > 0).sum(0)
    mean = np.divide(
        totals.sum(0), count[:, None], out=np.full((len(grid), 2), np.nan), where=count[:, None] > 0
    )
    residual = totals - counts[:, :, None] * np.nan_to_num(mean)
    correction = np.divide(tasks, tasks - 1, out=np.zeros(len(grid)), where=tasks > 1)
    sem = np.divide(
        np.sqrt((residual**2).sum(0) * correction[:, None]),
        count[:, None],
        out=np.full_like(mean, np.nan),
        where=(tasks[:, None] > 1) & (count[:, None] > 0),
    )
    rows = []
    for column, signal in enumerate(['Chosen', 'Unchosen']):
        rows.extend(
            dict(x=float(x), signal=signal, mean=float(m), sem=float(s), samples=int(n), tasks=int(k))
            for x, m, s, n, k in zip(grid, mean[:, column], sem[:, column], count, tasks)
        )
    return pd.DataFrame(rows)
