"""Sample a first-passage race and its fixation policy in closed loop."""

import math
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch

from uncertainty.paths import DIFFUSION_DIR, ROOT
from uncertainty.simulation import behavior


@dataclass
class BoundarySimulation:
    """Full diffusion traces for evidence analysis and the eight-array NPZ format."""

    fixations: np.ndarray
    lengths: np.ndarray
    choices: np.ndarray
    truncated: np.ndarray
    evidence: np.ndarray
    decision_times: np.ndarray
    beliefs: np.ndarray
    boundaries: np.ndarray


@torch.no_grad()
def diffusion_interval(solver, distance, drift, generator):
    """Sample first hitting times, then surviving end points using a killed kernel.

    Inverting the analytical first-passage CDF avoids missed crossings and ties
    from a coarse Euler simulation. Only surviving end points use the same
    spatial quadrature as the likelihood solver.
    """
    uniform = torch.rand(
        distance.shape, dtype=distance.dtype, device=distance.device, generator=generator
    )
    crosses = uniform < 1.0 - solver.survival(distance, drift, distance.new_tensor(1.0))
    lower, upper = torch.zeros_like(distance), torch.ones_like(distance)
    for _ in range(32):
        middle = (lower + upper) / 2.0
        cdf = 1.0 - solver.survival(distance, drift, middle)
        earlier = cdf >= uniform
        upper = torch.where(earlier, middle, upper)
        lower = torch.where(earlier, lower, middle)
    hitting_time = ((lower + upper) / 2.0).masked_fill(~crosses, torch.inf)
    earliest, winner = hitting_time.min(-1)
    stopped = earliest.isfinite()
    duration = earliest.clamp_max(1.0)
    dt = duration[:, None, None]
    a = distance[..., None]
    b = solver.grid
    bridge = -torch.expm1(-2.0 * a * b / dt)
    kernel = (-0.5 * (b - a + drift[..., None] * dt).square() / dt).exp() * bridge
    kernel = kernel * solver.spatial_weights / (2.0 * math.pi * dt).sqrt()
    # Tiny terminal intervals affect only plotted nonwinning evidence. Positive
    # floors here keep multinomial defined; ongoing intervals have duration 1.
    sampled = torch.multinomial(kernel.flatten(0, 1).clamp_min(1e-300), 1, generator=generator)
    updated_distance = solver.grid[sampled.reshape_as(distance)]
    rows = torch.arange(len(distance), device=distance.device)[stopped]
    updated_distance[rows, winner[stopped]] = 0.0
    return updated_distance, stopped, winner, duration


def state_path(source, seed):
    """Keep the numerical copies of archived simulations outside the frozen archive."""
    path = Path(source).resolve().with_name(f"adaptive_state_seed-{seed}.npz")
    if path.is_relative_to(DIFFUSION_DIR):
        return ROOT / "data/simulation/diffusion" / path.relative_to(DIFFUSION_DIR)
    return path


def save_state(path, simulation):
    arrays = {f.name: getattr(simulation, f.name) for f in fields(BoundarySimulation)}
    if any(not isinstance(a, np.ndarray) or a.dtype.hasobject for a in arrays.values()):
        raise ValueError("Expected numeric simulation arrays")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, schema=1, **arrays)


def load_state(path):
    with np.load(path, allow_pickle=False) as arrays:
        if arrays["schema"].item() != 1:
            raise ValueError(f"Unsupported simulation schema in {path}")
        return BoundarySimulation(**{f.name: arrays[f.name] for f in fields(BoundarySimulation)})


@torch.no_grad()
def simulate_adaptive_race(
    model, value_indices, *, max_fixations=30, seed=1234, record_states=True
):
    """Return full evidence traces or just the four behavioral arrays."""
    model.eval()
    device = value_indices.device
    generator = torch.Generator(device=device).manual_seed(seed)
    n = len(value_indices)
    dtype = model.belief.value_levels.dtype
    fixations = torch.full((n, max_fixations), -1, dtype=torch.long, device=device)
    lengths = torch.zeros(n, dtype=torch.long, device=device)
    choices = torch.zeros_like(lengths)
    truncated = torch.zeros(n, dtype=torch.bool, device=device)
    if record_states:
        shape = (n, max_fixations + 1)
        evidence = torch.full((*shape, 8), torch.nan, dtype=dtype, device=device)
        times = torch.full(shape, torch.nan, dtype=dtype, device=device)
        boundaries = torch.full_like(times, torch.nan)
        beliefs = torch.full((*shape, 14, 6), torch.nan, dtype=dtype, device=device)
    kernels = model.belief.observation_kernels()
    active = torch.arange(n, device=device)
    previous = torch.zeros(n, dtype=torch.long, device=device)
    belief = model.belief.step(
        model.belief.prior.expand(n, 14, 6), value_indices, kernels[0].expand(n, -1, -1, -1)
    )
    distance = model.boundary.expand(n, 8).clone()
    previous_scores = torch.zeros_like(distance)
    for step in range(max_fixations + 1):
        scores = model.drifts(belief)
        drift = model.drift_from_scores(scores, previous_scores)
        distance, stopped, winner, duration = diffusion_interval(
            model.race, distance, drift, generator
        )
        if record_states:
            beliefs[active, step] = belief
            at_end = model.boundary.expand_as(duration)
            boundaries[active, step] = at_end
            evidence[active, step] = at_end[:, None] - distance
            times[active, step] = step + duration
        lengths[active] = step
        choices[active[stopped]] = winner[stopped]
        if step == max_fixations:
            capped = active[~stopped]
            truncated[capped] = True
            choices[capped] = distance[~stopped].argmin(-1)
            break
        keep = ~stopped
        active = active[keep]
        if not len(active):
            break
        belief, distance = belief[keep], distance[keep]
        previous = previous[keep]
        previous_scores = scores[keep]
        logits = model.fixation_head(model.belief.state_features(belief, previous))
        previous = torch.multinomial(logits.softmax(-1), 1, generator=generator).flatten() + 1
        fixations[active, step] = previous
        belief = model.belief.step(belief, value_indices[active], kernels[previous])
    if not record_states:
        return behavior(fixations, lengths, choices, truncated)
    return BoundarySimulation(
        *(
            x.cpu().numpy()
            for x in (fixations, lengths, choices, truncated, evidence, times, beliefs, boundaries)
        )
    )
