"""Posterior-shape and causal sequence-memory commitment candidates."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .history import HistoryCommitmentModel
from .model import JointCommitmentModel


class PosteriorCommitmentModel(HistoryCommitmentModel):
    """Expose categorical posterior shape beyond node means and entropies."""

    def __init__(self, belief, paths, *, hidden_size=16, gamma_lambda=.01):
        super().__init__(belief, paths, leaky=True, exclude_repeats=True,
                         hidden_size=hidden_size, gamma_lambda=gamma_lambda)
        # Five probabilities per node suffice because the sixth is one minus their sum.
        self.fixation_encoder = nn.Sequential(nn.Linear(150, hidden_size, dtype=torch.float64), nn.Tanh())
        self.initial_encoder = nn.Sequential(nn.Linear(150, hidden_size, dtype=torch.float64), nn.Tanh())

    def state_features(self, beliefs, previous_fixation):
        base = super().state_features(beliefs, previous_fixation)
        return torch.cat((base, beliefs[..., :5].reshape(-1, 70)), -1)

    def features(self, beliefs, fixations, lengths):
        base = JointCommitmentModel.features(self, beliefs, fixations, lengths)
        active = torch.arange(beliefs.shape[1], device=beliefs.device)[None] <= lengths[:, None]
        previous = torch.cat((fixations.new_zeros((len(lengths), 1)), fixations), 1).masked_fill(~active, 0)
        counts = F.one_hot(previous, 15)[..., 1:].cumsum(1).to(beliefs.dtype)
        base = torch.cat((base, beliefs[..., :5].flatten(-2)), -1)
        return self.memory_features(base, counts).masked_fill(~active[..., None], 0.)


class RecurrentCommitmentModel(HistoryCommitmentModel):
    """Remember fixation order; optionally use path evidence to guide gaze."""

    def __init__(self, belief, paths, *, plan_attention=False, residual=False, independent_stop=False,
                 hidden_size=16, gamma_lambda=.01):
        super().__init__(belief, paths, leaky=residual, exclude_repeats=True,
                         hidden_size=hidden_size, gamma_lambda=gamma_lambda)
        self.residual = residual
        self.independent_stop = independent_stop
        if residual:
            self.memory_head = nn.Linear(hidden_size, 8, dtype=torch.float64)
            nn.init.zeros_(self.memory_head.weight)
            nn.init.zeros_(self.memory_head.bias)
        else:
            del self.initial_encoder
        self.memory = nn.GRU(80, hidden_size, batch_first=True, dtype=torch.float64)
        current_encoder = self.fixation_encoder[0]
        self.fixation_encoder = nn.Sequential(nn.Linear(80+hidden_size, hidden_size, dtype=torch.float64), nn.Tanh())
        if residual:
            with torch.no_grad():
                self.fixation_encoder[0].weight[:, :80].copy_(current_encoder.weight)
                self.fixation_encoder[0].weight[:, 80:].zero_()
                self.fixation_encoder[0].bias.copy_(current_encoder.bias)
        if independent_stop:
            self.stop_head = nn.Sequential(nn.Linear(80+hidden_size, hidden_size, dtype=torch.float64),
                                           nn.Tanh(), nn.Linear(hidden_size, 1, dtype=torch.float64))
        self.plan_attention = plan_attention
        if plan_attention:
            self.raw_plan_weight = nn.Parameter(torch.tensor(math.log(.2/.8), dtype=torch.float64))
            paths = torch.as_tensor(paths - 1)
            self.register_buffer("path_mask", F.one_hot(paths, 14).sum(1).bool())

    def hidden_sequence(self, features, lengths):
        hidden = self.memory(features)[0]
        times = torch.arange(features.shape[1], device=features.device)[None].expand(len(lengths), -1)
        indices = torch.minimum(times, lengths[:, None])
        return hidden.gather(1, indices[..., None].expand(-1, -1, hidden.shape[-1]))

    def evidence_sequence(self, beliefs, fixations, lengths, features=None):
        if features is None:
            features = self.features(beliefs, fixations, lengths)
        hidden = self.hidden_sequence(features, lengths)
        return self.path_evidence(beliefs, fixations, lengths, features, hidden)

    def path_evidence(self, beliefs, fixations, lengths, features, hidden):
        if self.residual:
            base = HistoryCommitmentModel.evidence_sequence(self, beliefs, fixations, lengths, features)
            return base + self.memory_head(hidden)
        return self.initial_head(hidden)

    def stopping_logits(self, features, hidden, evidence):
        if self.independent_stop:
            score = self.stop_head(torch.cat((features, hidden), -1)).squeeze(-1)
            return torch.stack((torch.zeros_like(score), score), -1)
        return self.stop_logits(evidence)

    def fixation_logits(self, features, hidden, evidence, previous):
        logits = self.fixation_head(self.fixation_encoder(torch.cat((features, hidden), -1)))
        logits = self.mask_repeats(logits, previous)
        if self.plan_attention:
            # A shared global policy and a mixture of eight within-path policies.
            # Both use current evidence; no eventual choice enters this calculation.
            within_path = logits[..., None, :].masked_fill(~self.path_mask, -1e9).log_softmax(-1)
            planned = (within_path + evidence.log_softmax(-1)[..., :, None]).logsumexp(-2)
            logits = torch.logaddexp(logits.log_softmax(-1)+F.logsigmoid(-self.raw_plan_weight),
                                    planned+F.logsigmoid(self.raw_plan_weight))
            logits = self.mask_repeats(logits, previous)
        return logits

    def forward(self, value_indices, fixations, lengths):
        beliefs = self.belief(value_indices, fixations, lengths)
        features = self.features(beliefs, fixations, lengths)
        hidden = self.hidden_sequence(features, lengths)
        evidence = self.path_evidence(beliefs, fixations, lengths, features, hidden)
        previous = torch.cat((fixations.new_zeros((len(lengths), 1)), fixations), 1)
        times = torch.arange(features.shape[1], device=features.device)[None]
        previous = previous.masked_fill(times > lengths[:, None], 0)
        fixation = self.fixation_logits(features[:, :-1], hidden[:, :-1], evidence[:, :-1], previous[:, :-1])
        fixation = fixation.masked_fill(~(times[:, :-1] < lengths[:, None])[..., None], 0.)
        stop = self.stopping_logits(features, hidden, evidence).masked_fill(~(times <= lengths[:, None])[..., None], 0.)
        choice = evidence[torch.arange(len(lengths), device=features.device), lengths]
        return fixation, stop, choice, beliefs

    def decision_step(self, beliefs, previous_fixation, state=None):
        single = beliefs.ndim == 2
        base = self.state_features(beliefs, previous_fixation)
        previous = torch.as_tensor(previous_fixation, device=base.device).long().reshape(-1).expand(len(base))
        counts = base.new_zeros((len(base), 14)) if state is None else state[0]
        counts = counts + F.one_hot(previous, 15)[..., 1:]
        features = self.memory_features(base, counts)
        hidden = None if state is None else state[1]
        output, hidden = self.memory(features[:, None], hidden)
        if self.residual:
            base = self.initial_evidence(features)
            if state is not None:
                base = self.accumulate(base, state[2])
            evidence = base + self.memory_head(output[:, 0])
            next_state = (counts, hidden, base)
        else:
            evidence = self.initial_head(output[:, 0])
            next_state = (counts, hidden)
        fixation = self.fixation_logits(features, output[:, 0], evidence, previous)
        stop = self.stopping_logits(features, output[:, 0], evidence)
        if single:
            fixation, stop, evidence = fixation[0], stop[0], evidence[0]
        return fixation, stop, evidence, next_state
