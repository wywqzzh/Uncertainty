"""Closed-loop simulation for fitted Bayesian dynamic decision models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .model import JointCommitmentModel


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
    stop_evidence_values = []
    path_evidence_values = []
    stop_evidence = torch.zeros((), dtype=torch.float64, device=device)
    joint = isinstance(model, JointCommitmentModel)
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
