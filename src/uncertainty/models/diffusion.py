"""Belief-driven F8-8 diffusion race with one learned fixed boundary."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from uncertainty.models.baseline import CategoricalModel
from uncertainty.models.first_passage import FirstPassageRace


class AdaptiveBoundaryRace(CategoricalModel):
    """28→8(tanh)→8(tanh)→8 scores, history-corrected drift and fixed bound."""

    def __init__(
        self, belief, paths, *, grid_size=193, max_distance=40.0, quadrature_order=48, gamma_lambda=0.01
    ):
        nn.Module.__init__(self)
        self.belief = belief
        self.gamma_lambda = gamma_lambda
        self.fixation_head = nn.Linear(43, 14, dtype=torch.float64)
        self.register_buffer('paths', torch.tensor(np.array(paths) - 1, dtype=torch.long))
        self.drift_encoder = nn.Sequential(
            nn.Linear(28, 8, dtype=torch.float64),
            nn.Tanh(),
            nn.Linear(8, 8, dtype=torch.float64),
            nn.Tanh(),
        )
        self.drift_head = nn.Linear(8, 8, dtype=torch.float64)
        nn.init.zeros_(self.drift_head.weight)
        nn.init.constant_(self.drift_head.bias, 0.25)
        self.raw_boundary = nn.Parameter(torch.tensor(math.log(math.expm1(4.0)), dtype=torch.float64))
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
                torch.cat(terminal_masses), drift[index, lengths[index]], self.race.grid
            )
            choice = choice.index_copy(0, index, terminal_choice)
        stop_sequence = torch.stack(stop_states, 1)
        stop_sequence = F.pad(stop_sequence, (0, 0, 0, beliefs.shape[1] - stop_sequence.shape[1]))
        active = torch.arange(fixations.shape[1], device=lengths.device)[None] < lengths[:, None]
        fixation = self.fixation_head(features[:, :-1]).masked_fill(~active[..., None], 0.0)
        return fixation, stop_sequence, choice, beliefs

    @torch.no_grad()
    def parameters_summary(self):
        summary = dict(
            boundary=float(self.boundary),
            q_near=float(self.belief.q_near),
            a_far=float(self.belief.a_far),
            gamma=float(self.belief.gamma),
            drift_weight_norm=float(self.drift_head.weight.norm()),
            drift_bias_mean=float(self.drift_head.bias.mean()),
            history_weight=float(self.history_weight),
        )
        if hasattr(self.belief, 'memory_retention'):
            summary['memory_retention'] = float(self.belief.memory_retention)
        return summary
