"""Closed-loop simulation for fitted Bayesian dynamic decision models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from uncertainty.data.datasets import DATASET_PATHS
from uncertainty.data.splits import select_trials
from uncertainty.paths import fit_path, simulation_path
from uncertainty.simulation import behavior
from uncertainty.training.checkpoint import load_fitted_model, save_result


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


def _device(model) -> torch.device:
    return next(model.parameters()).device


def _value_indices(node_values, value_levels, device: torch.device) -> torch.Tensor:
    values = torch.as_tensor(
        np.asarray(node_values, dtype=np.float64).copy(), dtype=torch.float64, device=device
    )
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
def simulate_trial(
    model,
    node_values,
    geometry,
    *,
    max_fixations: int,
    policy: str = "deterministic",
    seed: int | None = None,
) -> SimulationResult:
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
            belief[0], previous, completed_fixations=len(fixations)
        )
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
        fixation_probabilities=np.asarray(fixation_probabilities, dtype=np.float64).reshape(
            len(fixations), 14
        ),
        stop_probabilities=np.asarray(stop_probabilities, dtype=np.float64),
        choice_probabilities=np.asarray(choice_probability, dtype=np.float64),
    )


@torch.no_grad()
def simulate_batch(model, value_indices, *, max_fixations=30, seed=1234):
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
    kernels = model.belief.observation_kernels()
    belief = model.belief.step(
        model.belief.prior.expand(count, 14, 6), value_indices, kernels[0].expand(count, -1, -1, -1)
    )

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
            choices[ended] = torch.multinomial(
                choice[stopped].softmax(-1), 1, generator=generator
            ).flatten()
        keep = ~stopped
        active = active[keep]
        if not len(active):
            break
        previous = (
            torch.multinomial(fixation[keep].softmax(-1), 1, generator=generator).flatten() + 1
        )
        fixations[active, step] = previous
        belief = model.belief.step(belief[keep], value_indices[active], kernels[previous])
    return behavior(fixations, lengths, choices, truncated)


def path_value(node_values, path) -> float:
    values = np.asarray(node_values, dtype=float)
    return float(sum(values[int(node) - 1] for node in path))


def optimal_path(node_values, geometry) -> tuple[int, int, int]:
    values = np.asarray(node_values, dtype=float)
    scores = [path_value(values, path) for path in geometry.paths]
    return tuple(int(node) for node in geometry.paths[int(np.argmax(scores))])


def simulation_seed(base_seed: int, row_index: int, policy: str) -> int | None:
    if policy == "deterministic":
        return None
    return int(base_seed + row_index)


def simulate_frame(
    frame: pd.DataFrame, model, geometry, *, max_fixations: int, policy: str, seed: int
) -> pd.DataFrame:
    rows = frame.copy(deep=True)
    for index, row in enumerate(rows.itertuples()):
        sim = simulate_trial(
            model,
            node_values=row.node_values,
            geometry=geometry,
            max_fixations=max_fixations,
            policy=policy,
            seed=simulation_seed(seed, index, policy),
        )
        chosen_path = tuple(int(node) for node in sim.chosen_path)
        best_path = optimal_path(row.node_values, geometry)
        rows.at[row.Index, "fixation_seq"] = tuple(int(node) for node in sim.fixations)
        rows.at[row.Index, "chosen_path"] = chosen_path
        rows.at[row.Index, "optimal_path"] = best_path
        rows.at[row.Index, "chosen_path_value"] = path_value(row.node_values, chosen_path)
        rows.at[row.Index, "optimal_path_value"] = path_value(row.node_values, best_path)
        rows.at[row.Index, "is_optimal"] = chosen_path == best_path
        rows.at[row.Index, "choice_valid"] = True
        if "trial_error" in rows.columns:
            rows.at[row.Index, "trial_error"] = 0
    return rows


def simulate_dataset(
    dataset: str,
    result_dir: Path,
    output_dir: Path,
    *,
    fit_seed: int,
    seed: int,
    device: str,
    policy: str,
    max_fixations: int,
    overwrite: bool,
) -> dict:
    checkpoint = fit_path(result_dir, dataset, fit_seed)
    data_path = DATASET_PATHS[dataset]
    save_path = simulation_path(output_dir, dataset, policy, max_fixations, seed)
    if save_path.exists() and not overwrite:
        return {"dataset": dataset, "status": "skipped", "path": str(save_path)}
    model, geometry, result = load_fitted_model(checkpoint, device=device)
    radius = result["config"].get("data", {}).get("yaya_reveal_radius")
    frame = select_trials(joblib.load(data_path), dataset, radius)
    simulated = simulate_frame(
        frame, model, geometry, max_fixations=max_fixations, policy=policy, seed=seed
    )
    save_result(save_path, simulated)
    return {"dataset": dataset, "status": "saved", "rows": len(simulated), "path": str(save_path)}
