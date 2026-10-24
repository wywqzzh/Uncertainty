"""Sample a first-passage race and its fixation policy in closed loop."""

from dataclasses import dataclass
import math

import numpy as np
import torch


@dataclass
class RaceSimulation:
    fixations: np.ndarray
    lengths: np.ndarray
    choices: np.ndarray
    truncated: np.ndarray
    evidence: np.ndarray
    decision_times: np.ndarray
    beliefs: np.ndarray


@torch.no_grad()
def diffusion_interval(solver, distance, drift, generator):
    """Sample first hitting times, then surviving end points using a killed kernel.

    Inverting the analytical first-passage CDF avoids missed crossings and ties
    from a coarse Euler simulation. Only surviving end points use the same
    spatial quadrature as the likelihood solver.
    """
    uniform = torch.rand(distance.shape, dtype=distance.dtype, device=distance.device, generator=generator)
    crosses = uniform < 1. - solver.survival(distance, drift, distance.new_tensor(1.))
    lower, upper = torch.zeros_like(distance), torch.ones_like(distance)
    for _ in range(32):
        middle = (lower + upper) / 2.
        cdf = 1. - solver.survival(distance, drift, middle)
        earlier = cdf >= uniform
        upper = torch.where(earlier, middle, upper)
        lower = torch.where(earlier, lower, middle)
    hitting_time = ((lower + upper) / 2.).masked_fill(~crosses, torch.inf)
    earliest, winner = hitting_time.min(-1)
    stopped = earliest.isfinite()
    duration = earliest.clamp_max(1.)
    dt = duration[:, None, None]
    a = distance[..., None]
    b = solver.grid
    bridge = -torch.expm1(-2. * a * b / dt)
    kernel = (-.5 * (b - a + drift[..., None] * dt).square() / dt).exp() * bridge
    kernel = kernel * solver.spatial_weights / (2. * math.pi * dt).sqrt()
    # Tiny terminal intervals affect only plotted nonwinning evidence. Positive
    # floors here keep multinomial defined; ongoing intervals have duration 1.
    sampled = torch.multinomial(kernel.flatten(0, 1).clamp_min(1e-300), 1, generator=generator)
    updated_distance = solver.grid[sampled.reshape_as(distance)]
    rows = torch.arange(len(distance), device=distance.device)[stopped]
    updated_distance[rows, winner[stopped]] = 0.
    return updated_distance, stopped, winner, duration
