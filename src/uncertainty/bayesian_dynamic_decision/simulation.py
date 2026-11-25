"""Closed-loop simulation for fitted Bayesian dynamic decision models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class SimulationResult:
    fixations: np.ndarray
    stopped: bool
    stop_reason: str
    choice_index: int
    chosen_path: np.ndarray
    beliefs: np.ndarray
    fixation_probabilities: np.ndarray
    stop_probabilities: np.ndarray
    choice_probabilities: np.ndarray


@dataclass(frozen=True)
class BatchSimulation:
    fixations: np.ndarray
    lengths: np.ndarray
    choices: np.ndarray
    truncated: np.ndarray


def _device(model) -> torch.device:
    return next(model.parameters()).device


def _value_indices(node_values, value_levels, device: torch.device) -> torch.Tensor:
    values = torch.as_tensor(np.asarray(node_values, dtype=np.float64).copy(), dtype=torch.float64, device=device)
    levels = value_levels.to(device)
    matches = values[..., None] == levels
    if values.shape != (14,) or not torch.all(matches.sum(-1) == 1):
        raise ValueError("node_values must contain 14 values from the model value levels.")
    return matches.to(torch.int64).argmax(-1).unsqueeze(0)


def _probabilities(logits: torch.Tensor) -> np.ndarray:
    return logits.softmax(-1).detach().cpu().numpy()


def _select(probabilities: np.ndarray, policy: str, rng) -> int:
    if policy == "deterministic":
        return int(probabilities.argmax())
    if policy == "stochastic":
        return int(rng.choice(len(probabilities), p=probabilities / probabilities.sum()))
    raise ValueError("policy must be 'deterministic' or 'stochastic'.")


@torch.no_grad()
def simulate_trial(model, node_values, geometry, *, max_fixations: int, policy: str = "deterministic",
                   seed: int | None = None) -> SimulationResult:
    """Run one trial using model-generated fixations, stopping and choice."""
    if max_fixations < 0:
        raise ValueError("max_fixations must be nonnegative.")
    if policy not in ("deterministic", "stochastic"):
        raise ValueError("policy must be 'deterministic' or 'stochastic'.")

    model.eval()
    device = _device(model)
    rng = np.random.default_rng(seed)
    value_indices = _value_indices(node_values, model.belief.value_levels, device)
    kernels = model.belief.observation_kernels()
    belief = model.belief.prior.expand(1, 14, 6)
    belief = model.belief.step(belief, value_indices, kernels[0].expand(1, -1, -1, -1))

    fixations: list[int] = []
    beliefs = [belief[0].detach().cpu().numpy()]
    fixation_probabilities = []
    stop_probabilities = []
    stopped = False
    stop_reason = "max_fixations"

    while True:
        previous = 0 if not fixations else fixations[-1]
        fixation_logits, stop_logits, choice_logits = model.decision_logits(
            belief[0], previous, completed_fixations=len(fixations))
        fixation_probability = _probabilities(fixation_logits)
        stop_probability = _probabilities(stop_logits)
        choice_probability = _probabilities(choice_logits)
        stop_probabilities.append(stop_probability)

        if len(fixations) >= max_fixations:
            break
        if _select(stop_probability, policy, rng) == 1:
            stopped = True
            stop_reason = "policy_stop"
            break

        fixation = _select(fixation_probability, policy, rng) + 1
        fixations.append(fixation)
        fixation_probabilities.append(fixation_probability)
        belief = model.belief.step(belief, value_indices, kernels[fixation].expand(1, -1, -1, -1))
        beliefs.append(belief[0].detach().cpu().numpy())

    choice_index = _select(choice_probability, policy, rng)
    return SimulationResult(
        fixations=np.asarray(fixations, dtype=np.int64),
        stopped=stopped,
        stop_reason=stop_reason,
        choice_index=choice_index,
        chosen_path=np.asarray(geometry.paths[choice_index], dtype=np.int64),
        beliefs=np.asarray(beliefs, dtype=np.float64),
        fixation_probabilities=np.asarray(fixation_probabilities, dtype=np.float64).reshape(len(fixations), 14),
        stop_probabilities=np.asarray(stop_probabilities, dtype=np.float64),
        choice_probabilities=np.asarray(choice_probability, dtype=np.float64),
    )


@torch.no_grad()
def simulate_batch(model, value_indices, *, max_fixations=30, seed=1234, condition=None) -> BatchSimulation:
    """Batched stochastic simulation from the evolving belief state.

    Random draws are repeatable for the same seed, input order and batch size.
    Belief carries history; this is not a diffusion race.
    As in simulate_trial, reaching the cap forces choice before a STOP draw.
    """
    if max_fixations < 0:
        raise ValueError('max_fixations must be nonnegative.')
    model.eval()
    device = value_indices.device
    generator = torch.Generator(device=device).manual_seed(seed)
    count = len(value_indices)
    fixations = torch.full((count, max_fixations), -1, dtype=torch.long, device=device)
    lengths = torch.zeros(count, dtype=torch.long, device=device)
    choices = torch.zeros_like(lengths)
    truncated = torch.zeros(count, dtype=torch.bool, device=device)
    active = torch.arange(count, device=device)
    previous = torch.zeros_like(active)
    kernels = model.belief.observation_kernels() if condition is None else model.belief.observation_kernels(condition)
    belief = model.belief.step(model.belief.prior.expand(count, 14, 6), value_indices,
                               kernels[0].expand(count, -1, -1, -1))

    for step in range(max_fixations + 1):
        fixation, stop, choice = model.decision_logits(belief, previous, completed_fixations=step)
        if step == max_fixations:
            stopped = torch.ones(len(active), dtype=torch.bool, device=device)
            truncated[active] = True
        else:
            draw = torch.rand(len(active), dtype=belief.dtype, device=device, generator=generator)
            stopped = draw < stop.softmax(-1)[:, 1]
        ended = active[stopped]
        if len(ended):
            lengths[ended] = step
            choices[ended] = torch.multinomial(choice[stopped].softmax(-1), 1, generator=generator).flatten()
        keep = ~stopped
        active = active[keep]
        if not len(active):
            break
        previous = torch.multinomial(fixation[keep].softmax(-1), 1, generator=generator).flatten() + 1
        fixations[active, step] = previous
        belief = model.belief.step(belief[keep], value_indices[active], kernels[previous])
    return BatchSimulation(*(x.cpu().numpy() for x in (fixations, lengths, choices, truncated)))
