"""Belief-driven F8-8 diffusion race with one learned fixed boundary."""

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .model import CategoricalModel
from .race import FirstPassageRace
from .race_simulation import RaceSimulation, diffusion_interval

class BoundedProbability(nn.Module):
    """Smooth coordinates for an observation probability, with identical bounds."""

    def __init__(self, lower, upper):
        super().__init__()
        self.register_buffer('lower', lower.detach().clone())
        self.register_buffer('upper', upper.detach().clone())

    def forward(self, raw):
        return self.lower + (self.upper - self.lower) * raw.sigmoid()

    def right_inverse(self, value):
        return torch.logit((value - self.lower) / (self.upper - self.lower))


class AdaptiveBoundaryRace(CategoricalModel):
    """28→8(tanh)→8(tanh)→8 scores, history-corrected drift and fixed bound."""

    def __init__(self, belief, paths, *, grid_size=193, max_distance=40.,
                 quadrature_order=48, gamma_lambda=.01):
        nn.Module.__init__(self)
        self.belief = belief
        self.gamma_lambda = gamma_lambda
        self.fixation_head = nn.Linear(43, 14, dtype=torch.float64)
        self.register_buffer('paths', torch.tensor(np.array(paths) - 1, dtype=torch.long))
        self.drift_encoder = nn.Sequential(
            nn.Linear(28, 8, dtype=torch.float64), nn.Tanh(),
            nn.Linear(8, 8, dtype=torch.float64), nn.Tanh())
        self.drift_head = nn.Linear(8, 8, dtype=torch.float64)
        nn.init.zeros_(self.drift_head.weight)
        nn.init.constant_(self.drift_head.bias, .25)
        self.raw_boundary = nn.Parameter(torch.tensor(math.log(math.expm1(4.)), dtype=torch.float64))
        self.race = FirstPassageRace(grid_size, max_distance, quadrature_order)
        self.raw_history_weight = nn.Parameter(torch.zeros((), dtype=torch.float64))

    @property
    def boundary(self):
        return F.softplus(self.raw_boundary)

    def drifts(self, beliefs):
        means, entropy = self.belief.statistics(beliefs)
        return self.drift_head(self.drift_encoder(torch.cat((means, entropy), dim=-1)))

    @property
    def history_weight(self):
        return self.raw_history_weight.sigmoid()

    def drift_from_scores(self, scores, previous):
        return scores - self.history_weight * previous

    def race_drifts(self, beliefs):
        scores = self.drifts(beliefs)
        previous = torch.cat((torch.zeros_like(scores[:, :1]), scores[:, :-1]), 1)
        return self.drift_from_scores(scores, previous)

    def forward(self, value_indices, fixations, lengths):
        beliefs = self.belief(value_indices, fixations, lengths)
        return self.forward_beliefs(beliefs, fixations, lengths)

    def forward_beliefs(self, beliefs, fixations, lengths):
        """Shared fixation and diffusion computation after belief filtering."""
        features = self.features(beliefs, fixations, lengths)
        drift = self.race_drifts(beliefs)
        mass, stop, choice = self.race.start(drift[:, 0], self.boundary)
        stop_states = [stop]
        terminal_masses, terminal_indices = [], []
        lengths_cpu = lengths.cpu()
        for step in range(1, beliefs.shape[1]):
            index_cpu = (lengths_cpu >= step).nonzero().flatten()
            if not len(index_cpu):
                break
            index = index_cpu.to(lengths.device)
            terminal = (lengths_cpu[index_cpu] == step).nonzero().flatten().to(lengths.device)
            # Winning probabilities use the density BEFORE the terminal interval.
            terminal_indices.append(index[terminal])
            terminal_masses.append(mass[index[terminal]])
            stop = self.race.stop_logits(mass[index], drift[index, step], self.race.grid)
            updated = self.race.propagate(mass[index], drift[index, step])
            mass = mass.index_copy(0, index, updated)
            stop_states.append(stop.new_zeros((len(lengths), 2)).index_copy(0, index, stop))
        if terminal_indices:
            index = torch.cat(terminal_indices)
            terminal_choice = self.race.choice_logits(
                torch.cat(terminal_masses), drift[index, lengths[index]], self.race.grid)
            choice = choice.index_copy(0, index, terminal_choice)
        stop_sequence = torch.stack(stop_states, 1)
        stop_sequence = F.pad(stop_sequence, (0, 0, 0, beliefs.shape[1] - stop_sequence.shape[1]))
        active = torch.arange(fixations.shape[1], device=lengths.device)[None] < lengths[:, None]
        fixation = self.fixation_head(features[:, :-1]).masked_fill(~active[..., None], 0.)
        return fixation, stop_sequence, choice, beliefs

    @torch.no_grad()
    def parameters_summary(self):
        summary = dict(boundary=float(self.boundary), q_near=float(self.belief.q_near),
                    a_far=float(self.belief.a_far), gamma=float(self.belief.gamma),
                    drift_weight_norm=float(self.drift_head.weight.norm()),
                    drift_bias_mean=float(self.drift_head.bias.mean()),
                    history_weight=float(self.history_weight))
        if hasattr(self.belief, 'memory_retention'):
            summary['memory_retention'] = float(self.belief.memory_retention)
        return summary


@dataclass
class BoundarySimulation(RaceSimulation):
    boundaries: np.ndarray


@torch.no_grad()
def simulate_adaptive_race(model, value_indices, *, max_fixations=30, seed=1234):
    """Sample continuous first crossings of the fitted fixed boundary."""
    model.eval()
    device = value_indices.device
    generator = torch.Generator(device=device).manual_seed(seed)
    n = len(value_indices)
    dtype = model.belief.value_levels.dtype
    fixations = torch.full((n, max_fixations), -1, dtype=torch.long, device=device)
    lengths = torch.zeros(n, dtype=torch.long, device=device)
    choices = torch.zeros_like(lengths)
    truncated = torch.zeros(n, dtype=torch.bool, device=device)
    evidence = torch.full((n, max_fixations + 1, 8), torch.nan, dtype=dtype, device=device)
    times = torch.full((n, max_fixations + 1), torch.nan, dtype=dtype, device=device)
    boundaries = torch.full_like(times, torch.nan)
    beliefs = torch.full((n, max_fixations + 1, 14, 6), torch.nan, dtype=dtype, device=device)
    kernels = model.belief.observation_kernels()
    active = torch.arange(n, device=device)
    previous = torch.zeros(n, dtype=torch.long, device=device)
    belief = model.belief.step(model.belief.prior.expand(n, 14, 6), value_indices,
                               kernels[0].expand(n, -1, -1, -1))
    distance = model.boundary.expand(n, 8).clone()
    previous_scores = torch.zeros_like(distance)
    for step in range(max_fixations + 1):
        beliefs[active, step] = belief
        scores = model.drifts(belief)
        drift = model.drift_from_scores(scores, previous_scores)
        distance, stopped, winner, duration = diffusion_interval(model.race, distance, drift, generator)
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
        logits = model.fixation_head(model.state_features(belief, previous))
        previous = torch.multinomial(logits.softmax(-1), 1, generator=generator).flatten() + 1
        fixations[active, step] = previous
        belief = model.belief.step(belief, value_indices[active], kernels[previous])
    return BoundarySimulation(*(x.cpu().numpy() for x in
        (fixations, lengths, choices, truncated, evidence, times, beliefs, boundaries)))
