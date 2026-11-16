"""Closed-loop GRU agents use their own fixation history, never observed lengths."""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class SimulationResult:
    fixations: np.ndarray
    lengths: np.ndarray
    choices: np.ndarray
    truncated: np.ndarray
    stop_probabilities: np.ndarray  # padding after stopping is NaN


@torch.no_grad()
def simulate_batch(model, value_indices, conditions, *, max_fixations=30,
                   policy="stochastic", seed=1234):
    """Check STOP before the cap; an agent continuing at the cap is truncated.

    Reproducible for a fixed seed, device, input order and batch partition.
    """
    if max_fixations < 0 or policy not in ("stochastic", "deterministic"):
        raise ValueError("Use a nonnegative cap and stochastic/deterministic policy.")
    model.eval()
    device = value_indices.device
    generator = torch.Generator(device=device).manual_seed(seed)
    count = len(value_indices)
    fixations = torch.full((count, max_fixations), -1, dtype=torch.long, device=device)
    lengths = torch.zeros(count, dtype=torch.long, device=device)
    choices = torch.zeros_like(lengths)
    truncated = torch.zeros(count, dtype=torch.bool, device=device)
    probabilities = torch.full((count, max_fixations + 1), float("nan"),
                               device=device, dtype=next(model.parameters()).dtype)
    active = torch.arange(count, device=device)
    previous = torch.zeros_like(active)
    hidden = None

    def choose(logits):
        if policy == "deterministic":
            return logits.argmax(-1)
        return torch.multinomial(logits.softmax(-1), 1, generator=generator).squeeze(-1)

    for time in range(max_fixations + 1):
        fixation, stop, choice, hidden = model.step(
            value_indices[active], previous, conditions[active], hidden)
        stop_probability = stop.softmax(-1)[:, 1]
        probabilities[active, time] = stop_probability
        if policy == "deterministic":
            stopped = stop_probability >= .5
        else:
            stopped = torch.rand(len(active), device=device, generator=generator) < stop_probability
        ended = stopped.clone()
        if time == max_fixations:
            truncated[active] = ~stopped
            ended[:] = True
        lengths[active[ended]] = time
        choices[active[ended]] = choose(choice[ended])
        keep = ~ended
        active = active[keep]
        if not len(active):
            break
        previous = choose(fixation[keep]) + 1
        fixations[active, time] = previous
        hidden = hidden[:, keep].contiguous()

    return SimulationResult(*(x.cpu().numpy() for x in
                              (fixations, lengths, choices, truncated, probabilities)))
