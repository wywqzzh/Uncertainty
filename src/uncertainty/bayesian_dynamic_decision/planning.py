"""Finite-horizon observation planning from the current Bayesian belief.

Planning enumerates the six foveal observations exactly. Peripheral information
is retained in actual belief updates, but omitted in hypothetical lookahead.
The two-step horizon includes adaptive second targets. Consecutive fixations at
the same node are excluded because the fitted sequences are deduplicated events.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .model import JointCommitmentModel


class ObservationValueModel(nn.Module):
    def __init__(self, belief, geometry, *, horizon=1, fixation_mlp=False,
                 hidden_size=16, gamma_lambda=.01):
        super().__init__()
        self.belief = belief
        self.horizon = horizon
        self.fixation_mlp = fixation_mlp
        self.gamma_lambda = gamma_lambda
        paths = torch.as_tensor(geometry.paths - 1)
        self.register_buffer("path_mask", F.one_hot(paths, 14).sum(1).bool())
        distances = torch.tensor(geometry.distances, dtype=torch.float64)
        self.register_buffer("distances", distances[:, 1:] / distances.max())
        self.register_buffer("same_node", torch.eye(14, dtype=torch.bool))
        self.path_bias = nn.Parameter(torch.zeros(8, dtype=torch.float64))
        self.raw_cost = nn.Parameter(torch.tensor(math.log(math.expm1(.1)), dtype=torch.float64))
        self.raw_distance_cost = nn.Parameter(torch.tensor(math.log(math.expm1(.05)), dtype=torch.float64))
        self.log_stop_temperature = nn.Parameter(torch.tensor(math.log(.1), dtype=torch.float64))
        self.log_fixation_temperature = nn.Parameter(torch.tensor(math.log(.1), dtype=torch.float64))
        self.log_choice_temperature = nn.Parameter(torch.zeros((), dtype=torch.float64))
        if fixation_mlp:
            # 43 state features + 14 visited + 14 allocation + log(1 + count).
            self.fixation_network = nn.Sequential(
                nn.Linear(72, hidden_size, dtype=torch.float64), nn.Tanh(),
                nn.Linear(hidden_size, 14, dtype=torch.float64))

    def costs(self):
        return F.softplus(self.raw_cost) + F.softplus(self.raw_distance_cost) * self.distances

    def action_values(self, beliefs, previous):
        """Return path utilities and net values of fourteen next observations.

        The inside/outside maximum avoids materializing all 8 path scores for
        every pair of observations. No task reward or future fixation is read.
        """
        kernel = self.belief.foveal_kernel()
        levels = self.belief.value_levels
        means = beliefs @ levels
        path_values = means @ self.path_mask.to(means.dtype).T
        path_values = path_values + self.path_bias - self.path_bias.mean()
        probability = beliefs @ kernel.T
        moment = (beliefs * levels) @ kernel.T
        safe = probability.masked_fill(probability == 0, 1.)
        after_means = moment / safe
        # First target j, observation o, path p.
        after_paths = path_values[:, None, None, :] + (
            after_means - means[..., None])[..., None] * self.path_mask.T[None, :, None, :]
        after_best = after_paths.max(-1).values
        if self.horizon == 2:
            # Second target k differs from first target j, so its belief is
            # unchanged under the foveal-only planning approximation.
            p2 = probability[:, None, None, :, :]
            m2 = moment[:, None, None, :, :]
            expanded = after_paths[..., :, None].expand(-1, -1, -1, -1, 14)
            inside = expanded.masked_fill(~self.path_mask, -torch.inf).max(-2).values - means[:, None, None, :]
            outside = expanded.masked_fill(self.path_mask, -torch.inf).max(-2).values
            second_value = torch.maximum(p2 * inside[..., None] + m2,
                                         p2 * outside[..., None]).sum(-1)
            second_value = second_value - self.costs()[1:][None, :, None, :]
            second_value = second_value.masked_fill(self.same_node[None, :, None, :], -torch.inf)
            after_best = torch.maximum(after_best, second_value.max(-1).values)
        look_values = (probability * after_best).sum(-1) - self.costs()[previous]
        repeated = torch.arange(1, 15, device=beliefs.device)[None] == previous[:, None]
        look_values = look_values.masked_fill(repeated, -torch.inf)
        return path_values, look_values

    def readout(self, beliefs, previous, counts):
        paths, looks = self.action_values(beliefs, previous)
        stop_score = (paths.max(-1).values - looks.max(-1).values) / self.log_stop_temperature.exp()
        stops = torch.stack((torch.zeros_like(stop_score), stop_score), -1)
        repeated = torch.arange(1, 15, device=beliefs.device)[None] == previous[:, None]
        fixations = looks.masked_fill(repeated, 0.) / self.log_fixation_temperature.exp()
        if self.fixation_mlp:
            means, entropy = self.belief.statistics(beliefs)
            elapsed = counts.sum(-1, keepdim=True)
            features = torch.cat(((means - 3.5) / 2.5, entropy,
                                  F.one_hot(previous, 15).to(means.dtype),
                                  (counts > 0).to(means.dtype), counts / (1 + elapsed),
                                  elapsed.log1p()), -1)
            fixations = fixations + self.fixation_network(features)
        fixations = fixations.masked_fill(repeated, -1e9)
        return fixations, stops, paths / self.log_choice_temperature.exp()

    def forward(self, value_indices, fixations, lengths):
        beliefs = self.belief(value_indices, fixations, lengths)
        times = torch.arange(beliefs.shape[1], device=beliefs.device)[None]
        active = times <= lengths[:, None]
        previous = torch.cat((fixations.new_zeros((len(lengths), 1)), fixations), 1).masked_fill(~active, 0)
        counts = F.one_hot(previous, 15)[..., 1:].cumsum(1).to(beliefs.dtype)
        # Only valid states enter planning; chunks bound large two-step tensors.
        valid_beliefs, valid_previous, valid_counts = beliefs[active], previous[active], counts[active]
        chunks = [self.readout(b, p, c) for b, p, c in zip(
            valid_beliefs.split(256), valid_previous.split(256), valid_counts.split(256))]
        outputs = []
        for i, size in enumerate((14, 2, 8)):
            output = beliefs.new_zeros((*active.shape, size))
            output[active] = torch.cat([chunk[i] for chunk in chunks])
            outputs.append(output)
        fixation = outputs[0][:, :-1].masked_fill(~(times[:, :-1] < lengths[:, None])[..., None], 0.)
        choice = outputs[2][torch.arange(len(lengths), device=beliefs.device), lengths]
        return fixation, outputs[1], choice, beliefs

    def decision_step(self, beliefs, previous_fixation, state=None):
        single = beliefs.ndim == 2
        if single:
            beliefs = beliefs[None]
        previous = torch.as_tensor(previous_fixation, device=beliefs.device).long().reshape(-1)
        previous = previous.expand(len(beliefs))
        counts = beliefs.new_zeros((len(beliefs), 14)) if state is None else state
        counts = counts + F.one_hot(previous, 15)[..., 1:]
        outputs = self.readout(beliefs, previous, counts)
        if single:
            outputs = tuple(output[0] for output in outputs)
        return *outputs, counts

    # Same full stopping-time + terminal choice likelihood, no endpoint weighting.
    loss = JointCommitmentModel.loss
