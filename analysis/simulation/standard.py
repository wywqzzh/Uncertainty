"""Paired simulation and count-distribution metrics for distribution readouts."""

import hashlib
from dataclasses import fields

import numpy as np
import torch
from scipy.stats import wasserstein_distance

from uncertainty.simulation.bayesian import simulate_batch
from uncertainty.simulation.results import BatchSimulation


def parameter_hash(model):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode())
        digest.update(parameter.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def simulate_frame(frame, model, geometry, *, seed, batch_size, max_fixations, condition=None):
    device = next(model.parameters()).device
    values = torch.tensor(np.stack(frame.node_values), dtype=torch.long, device=device) - 1
    parts = []
    for start in range(0, len(frame), batch_size):
        parts.append(
            simulate_batch(
                model,
                values[start : start + batch_size],
                seed=seed + start,
                max_fixations=max_fixations,
                condition=condition,
            )
        )
    joined = {}
    for field in fields(BatchSimulation):
        joined[field.name] = np.concatenate([getattr(part, field.name) for part in parts])
    state = BatchSimulation(**joined)
    generated = frame.copy(deep=True)
    generated['fixation_seq'] = [tuple(row[:length]) for row, length in zip(state.fixations, state.lengths)]
    generated['chosen_path'] = [tuple(geometry.paths[index]) for index in state.choices]
    rewards = np.stack(frame.node_values)[:, geometry.paths - 1].sum(-1)
    generated['chosen_path_value'] = rewards[np.arange(len(frame)), state.choices]
    generated['optimal_path_value'] = rewards.max(-1)
    generated['optimal_path'] = [tuple(geometry.paths[index]) for index in rewards.argmax(-1)]
    generated['is_optimal'] = generated.chosen_path_value == generated.optimal_path_value
    generated['choice_valid'] = True
    if 'trial_error' in generated:
        generated['trial_error'] = 0
    return generated, state


def distribution_metrics(real, simulation, truncated):
    size = max(int(real.max()), int(simulation.max())) + 1
    p = np.bincount(real, minlength=size) / len(real)
    q = np.bincount(simulation, minlength=size) / len(simulation)
    return dict(
        real_mean=float(real.mean()),
        simulated_mean=float(simulation.mean()),
        real_sd=float(real.std()),
        simulated_sd=float(simulation.std()),
        real_tail_ge10=float((real >= 10).mean()),
        simulated_tail_ge10=float((simulation >= 10).mean()),
        truncation_fraction=float(truncated.mean()),
        wasserstein=float(wasserstein_distance(real, simulation)),
        total_variation=float(np.abs(p - q).sum() / 2),
        trials=len(real),
    )
