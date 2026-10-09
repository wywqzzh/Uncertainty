"""Closed-loop simulation for fitted Bayesian dynamic decision models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .model import JointCommitmentModel
from .planning import ObservationValueModel
from .utility import PathUtilityModel
from .memory import RecurrentCommitmentModel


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
    stop_evidence: np.ndarray
    choice_probabilities: np.ndarray
    path_evidence: np.ndarray | None = None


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
def simulate_batch(model, value_indices, *, max_fixations=30, policy="stochastic", seed=1234):
    """Vectorized closed-loop simulation with common random numbers across models.

    Input contains task rewards only, encoded 0..5. Uniform draws are indexed by
    state, trial and decision, so an early stop does not shift another trial's RNG.
    Returned padding is -1; lengths count only model-generated fixations.
    """
    if policy not in ("stochastic", "deterministic"):
        raise ValueError("policy must be 'deterministic' or 'stochastic'.")
    if max_fixations < 0:
        raise ValueError("max_fixations must be nonnegative.")
    model.eval()
    device = _device(model)
    values = value_indices.to(device)
    count = len(values)
    uniforms = torch.as_tensor(np.random.default_rng(seed).random((max_fixations + 1, count, 3)),
                               dtype=torch.float64, device=device)

    def select(logits, draws):
        if policy == "deterministic":
            return logits.argmax(-1)
        probability = logits.softmax(-1)
        size = probability.shape[-1]
        cumulative = probability @ probability.new_ones(size, size).triu()
        return (draws[:, None] > cumulative).sum(-1).clamp_max(size - 1)

    kernels = model.belief.observation_kernels()
    belief = model.belief.step(model.belief.initial_prior().expand(count, 14, 6), values,
                              kernels[0].expand(count, -1, -1, -1))
    fixations = torch.full((count, max_fixations), -1, dtype=torch.long, device=device)
    lengths = torch.zeros(count, dtype=torch.long, device=device)
    previous = torch.zeros_like(lengths)
    choices = torch.zeros_like(lengths)
    alive = torch.ones(count, dtype=torch.bool, device=device)
    truncated = torch.zeros_like(alive)
    probabilities = belief.new_full((count, max_fixations + 1), float("nan"))
    joint = isinstance(model, (JointCommitmentModel, ObservationValueModel, PathUtilityModel))
    state = None if joint else belief.new_zeros(count)
    for t in range(max_fixations + 1):
        fixation, stop, choice, state = model.decision_step(belief, previous, state)
        hazard = stop.softmax(-1)[:, 1]
        probabilities[:, t] = torch.where(alive, hazard, probabilities[:, t])
        stops = hazard >= .5 if policy == "deterministic" else uniforms[t, :, 0] < hazard
        finished = alive & stops
        if t == max_fixations:
            truncated = alive & ~stops
            finished = alive
        selected = select(choice, uniforms[t, :, 2])
        choices = torch.where(finished, selected, choices)
        alive = alive & ~finished
        if t == max_fixations or not alive.any():
            break
        target = select(fixation, uniforms[t, :, 1]) + 1
        fixations[:, t] = torch.where(alive, target, -1)
        lengths += alive.long()
        previous = torch.where(alive, target, previous)
        updated = model.belief.step(belief, values, kernels[previous])
        belief = torch.where(alive[:, None, None], updated, belief)
    return {name: tensor.cpu().numpy() for name, tensor in dict(
        fixations=fixations, lengths=lengths, choices=choices, truncated=truncated,
        stop_probabilities=probabilities,
    ).items()}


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
    belief = model.belief.initial_prior().expand(1, 14, 6)
    belief = model.belief.step(belief, value_indices, kernels[0].expand(1, -1, -1, -1))

    fixations: list[int] = []
    beliefs = [belief[0].detach().cpu().numpy()]
    fixation_probabilities = []
    stop_probabilities = []
    stop_evidence_values = []
    path_evidence_values = []
    stop_evidence = torch.zeros((), dtype=torch.float64, device=device)
    joint = isinstance(model, (JointCommitmentModel, ObservationValueModel, PathUtilityModel))
    decision_state = None
    stopped = False
    stop_reason = "max_fixations"

    while True:
        previous = 0 if not fixations else fixations[-1]
        if joint:
            fixation_logits, stop_logits, choice_logits, decision_state = model.decision_step(
                belief[0], previous, decision_state
            )
            stop_evidence = choice_logits.max()
            if isinstance(model, (ObservationValueModel, PathUtilityModel)):
                # Planning has no accumulator: record the scaled stop advantage.
                stop_evidence = stop_logits[1] - stop_logits[0]
            if isinstance(model, RecurrentCommitmentModel) and model.independent_stop:
                stop_evidence = stop_logits[1] - stop_logits[0]
            path_evidence_values.append(choice_logits.detach().cpu().numpy())
        else:
            fixation_logits, stop_logits, choice_logits, stop_evidence = model.decision_step(
                belief[0], previous, stop_evidence
            )
        fixation_probability = _probabilities(fixation_logits)
        stop_probability = _probabilities(stop_logits)
        choice_probability = _probabilities(choice_logits)
        stop_probabilities.append(stop_probability)
        stop_evidence_values.append(float(stop_evidence.detach().cpu()))

        if policy == "deterministic":
            should_stop = bool(stop_probability[1] >= .5)
        else:
            should_stop = _select(stop_probability, policy, rng) == 1
        if should_stop:
            stopped = True
            stop_reason = "policy_stop"
            break
        if len(fixations) >= max_fixations:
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
        stop_evidence=np.asarray(stop_evidence_values, dtype=np.float64),
        choice_probabilities=np.asarray(choice_probability, dtype=np.float64),
        path_evidence=np.asarray(path_evidence_values, dtype=np.float64) if joint else None,
    )
