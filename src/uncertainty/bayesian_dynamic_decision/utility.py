"""Risk-sensitive path satisficing with an explicit shared aspiration level."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .model import JointCommitmentModel


class PathUtilityModel(nn.Module):
    """Stop when a path's certainty equivalent is sufficient; no extra accumulator."""

    def __init__(self, belief, geometry, *, attention=False, hidden_size=16, gamma_lambda=.01):
        super().__init__()
        self.belief = belief
        self.gamma_lambda = gamma_lambda
        self.attention = attention
        paths = torch.as_tensor(geometry.paths - 1)
        self.register_buffer("path_mask", F.one_hot(paths, 14).sum(1).double())
        self.raw_risk = nn.Parameter(torch.tensor(math.log(math.expm1(.2)), dtype=torch.float64))
        self.aspiration = nn.Parameter(torch.tensor(11., dtype=torch.float64))
        self.log_stop_temperature = nn.Parameter(torch.tensor(math.log(.5), dtype=torch.float64))
        self.log_choice_temperature = nn.Parameter(torch.zeros((), dtype=torch.float64))
        self.path_bias = nn.Parameter(torch.zeros(8, dtype=torch.float64))
        if attention:
            self.raw_attention = nn.Parameter(torch.full((2,), math.log(math.expm1(.5)), dtype=torch.float64))
        self.fixation_network = nn.Sequential(
            nn.Linear(72, hidden_size, dtype=torch.float64), nn.Tanh(),
            nn.Linear(hidden_size, 14, dtype=torch.float64))

    def utilities(self, beliefs, previous=None, counts=None):
        # CARA certainty equivalent of a sum of independent categorical rewards.
        # Subtract the known minimum reward before exponentiating for stability.
        risk = F.softplus(self.raw_risk)
        levels = self.belief.value_levels
        moment = (beliefs * (-risk * (levels-levels[0])).exp()).sum(-1)
        node_value = levels[0] - moment.clamp_min(torch.finfo(moment.dtype).tiny).log() / risk
        utilities = node_value @ self.path_mask.T + self.path_bias - self.path_bias.mean()
        if self.attention:
            inspected = (counts > 0).to(beliefs.dtype) @ self.path_mask.T / 3.
            current = F.one_hot(previous, 15)[..., 1:].to(beliefs.dtype) @ self.path_mask.T
            weights = F.softplus(self.raw_attention)
            utilities = utilities + weights[0] * inspected + weights[1] * current
        return utilities

    def readout(self, beliefs, previous, counts):
        means, entropy = self.belief.statistics(beliefs)
        elapsed = counts.sum(-1, keepdim=True)
        features = torch.cat(((means-3.5)/2.5, entropy,
                              F.one_hot(previous, 15).to(means.dtype),
                              (counts > 0).to(means.dtype), counts/(1+elapsed), elapsed.log1p()), -1)
        fixation = self.fixation_network(features)
        repeated = torch.arange(1, 15, device=beliefs.device)[None] == previous[:, None]
        fixation = fixation.masked_fill(repeated, -1e9)
        utilities = self.utilities(beliefs, previous, counts)
        score = (utilities.max(-1).values - self.aspiration) / self.log_stop_temperature.exp()
        stop = torch.stack((torch.zeros_like(score), score), -1)
        return fixation, stop, utilities / self.log_choice_temperature.exp()

    def forward(self, value_indices, fixations, lengths):
        beliefs = self.belief(value_indices, fixations, lengths)
        times = torch.arange(beliefs.shape[1], device=beliefs.device)[None]
        active = times <= lengths[:, None]
        previous = torch.cat((fixations.new_zeros((len(lengths), 1)), fixations), 1).masked_fill(~active, 0)
        counts = F.one_hot(previous, 15)[..., 1:].cumsum(1).to(beliefs.dtype)
        outputs = []
        for values in self.readout(beliefs[active], previous[active], counts[active]):
            output = values.new_zeros((*active.shape, values.shape[-1]))
            output[active] = values
            outputs.append(output)
        fixation = outputs[0][:, :-1].masked_fill(~(times[:, :-1] < lengths[:, None])[..., None], 0.)
        choice = outputs[2][torch.arange(len(lengths), device=beliefs.device), lengths]
        return fixation, outputs[1], choice, beliefs

    def decision_step(self, beliefs, previous_fixation, state=None):
        single = beliefs.ndim == 2
        if single:
            beliefs = beliefs[None]
        previous = torch.as_tensor(previous_fixation, device=beliefs.device).long().reshape(-1).expand(len(beliefs))
        counts = beliefs.new_zeros((len(beliefs), 14)) if state is None else state
        counts = counts + F.one_hot(previous, 15)[..., 1:]
        outputs = self.readout(beliefs, previous, counts)
        if single:
            outputs = tuple(output[0] for output in outputs)
        return *outputs, counts

    loss = JointCommitmentModel.loss
