"""Causal fixation memory and leaky path commitment, with unchanged belief."""

import torch
from torch import nn
from torch.nn import functional as F

from .model import JointCommitmentModel


class HistoryCommitmentModel(JointCommitmentModel):
    """Joint commitment informed by visited nodes and allocation of attention.

    Memory counts completed fixations only. The optional leak acts on decision
    evidence, never on the Bayesian posterior. No trial endpoint enters features.
    """

    def __init__(self, belief, paths, *, leaky=True, adaptive=False, exclude_repeats=False,
                 hidden_size=16, gamma_lambda=.01):
        super().__init__(belief, paths, 11, "state", hidden_size=hidden_size,
                         gamma_lambda=gamma_lambda, trainable_threshold=True)
        self.fixation_encoder = nn.Sequential(
            nn.Linear(80, hidden_size, dtype=torch.float64), nn.Tanh())
        self.initial_encoder = nn.Sequential(
            nn.Linear(80, hidden_size, dtype=torch.float64), nn.Tanh())
        self.leaky = leaky
        self.adaptive = adaptive
        self.exclude_repeats = exclude_repeats
        if leaky:
            self.raw_retention = nn.Parameter(torch.zeros((), dtype=torch.float64))
        if adaptive:
            self.retention_gate = nn.Linear(88, 8, bias=False, dtype=torch.float64)
            nn.init.zeros_(self.retention_gate.weight)

    def memory_features(self, base, counts):
        # Normalize known reward bounds; fit no transform on held-out data.
        base = torch.cat(((base[..., :14] - 3.5) / 2.5, base[..., 14:]), -1)
        elapsed = counts.sum(-1, keepdim=True)
        return torch.cat((base, (counts > 0).to(base.dtype),
                          counts / (elapsed + 1), elapsed.log1p()), -1)

    def accumulate(self, current, previous, features=None):
        if not self.leaky:
            return current
        logit = self.raw_retention
        if self.adaptive:
            logit = logit + self.retention_gate(torch.cat((features, previous), -1))
        retention = logit.sigmoid()
        return retention * previous + (1 - retention) * current

    def mask_repeats(self, logits, previous):
        targets = torch.arange(1, 15, device=logits.device)
        return logits.masked_fill(targets == previous[..., None], -1e9)

    def forward(self, value_indices, fixations, lengths):
        fixation, stop, choice, beliefs = super().forward(value_indices, fixations, lengths)
        if self.exclude_repeats:
            previous = torch.cat((fixations.new_zeros((len(lengths), 1)), fixations), 1)[:, :-1]
            active = torch.arange(fixations.shape[1], device=fixations.device)[None] < lengths[:, None]
            fixation = self.mask_repeats(fixation, previous.masked_fill(~active, 0))
        return fixation, stop, choice, beliefs

    def features(self, beliefs, fixations, lengths):
        base = super().features(beliefs, fixations, lengths)
        active = torch.arange(beliefs.shape[1], device=beliefs.device)[None] <= lengths[:, None]
        previous = torch.cat((fixations.new_zeros((len(lengths), 1)), fixations), 1)
        visits = F.one_hot(previous.masked_fill(~active, 0), 15)[..., 1:].to(base.dtype)
        # Integer cumsum is deterministic on CUDA, unlike float cumsum in torch 2.1.
        counts = visits.long().cumsum(1).to(base.dtype)
        return self.memory_features(base, counts).masked_fill(~active[..., None], 0.)

    def evidence_sequence(self, beliefs, fixations, lengths, features=None):
        if features is None:
            features = self.features(beliefs, fixations, lengths)
        current = self.initial_evidence(features)
        if not self.leaky:
            return current
        evidence = [current[:, 0]]
        for t in range(1, current.shape[1]):
            updated = self.accumulate(current[:, t], evidence[-1], features[:, t])
            evidence.append(torch.where((t <= lengths)[:, None], updated, evidence[-1]))
        return torch.stack(evidence, 1)

    def decision_step(self, beliefs, previous_fixation, state=None):
        single = beliefs.ndim == 2
        base = self.state_features(beliefs, previous_fixation)
        counts = base.new_zeros((base.shape[0], 14)) if state is None else state[0]
        previous = torch.as_tensor(previous_fixation, device=base.device).long().reshape(-1)
        counts = counts + F.one_hot(previous, 15)[..., 1:].to(base.dtype)
        features = self.memory_features(base, counts)
        evidence = self.initial_evidence(features)
        if state is not None:
            evidence = self.accumulate(evidence, state[1], features)
        fixation = self.fixation_head(self.fixation_encoder(features))
        if self.exclude_repeats:
            fixation = self.mask_repeats(fixation, previous)
        stop = self.stop_logits(evidence)
        if single:
            return fixation[0], stop[0], evidence[0], (counts, evidence)
        return fixation, stop, evidence, (counts, evidence)
