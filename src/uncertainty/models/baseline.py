"""One categorical model owns the decision layers and joint training objective."""

import torch
from torch import nn

from uncertainty.belief.observation import BeliefFilter
from uncertainty.decision import fixation
from uncertainty.training.loss import joint_loss


class CategoricalModel(nn.Module):
    def __init__(self, belief: BeliefFilter, *, gamma_lambda=0.01):
        super().__init__()
        self.belief = belief
        self.gamma_lambda = gamma_lambda
        self.fixation_head = nn.Linear(43, 14, dtype=torch.float64)
        self.choice_head = nn.Linear(28, 8, bias=False, dtype=torch.float64)
        self.stop_encoder = nn.Sequential(nn.Linear(28, 16, dtype=torch.float64), nn.Tanh())
        self.stop_head = nn.Linear(16, 2, bias=False, dtype=torch.float64)
        nn.init.zeros_(self.choice_head.weight)
        nn.init.zeros_(self.stop_head.weight)

    def choice_logits(self, features):
        return self.choice_head(features[..., :28])

    def stop_logits(self, features):
        """Continue/STOP depends only on node means and normalized entropies."""
        return self.stop_head(self.stop_encoder(features[..., :28]))

    def features(self, beliefs, fixations, lengths):
        return fixation.features(self.belief, beliefs, fixations, lengths)

    def state_features(self, beliefs, previous_fixations):
        return fixation.state_features(self.belief, beliefs, previous_fixations)

    def decision_logits(self, beliefs, previous_fixations, *, completed_fixations=None):
        """Read current belief; this baseline does not use fixation count."""
        single = beliefs.ndim == 2
        if single:
            beliefs = beliefs.unsqueeze(0)
        features = self.state_features(beliefs, previous_fixations)
        fixation = self.fixation_head(features)
        stop = self.stop_logits(features)
        choice = self.choice_logits(features)
        if single:
            return fixation[0], stop[0], choice[0]
        return fixation, stop, choice

    def forward(self, value_indices, fixations, lengths):
        """Return fixation, STOP and terminal choice logits, ignoring padding."""
        beliefs = self.belief(value_indices, fixations, lengths)
        features = self.features(beliefs, fixations, lengths)
        steps = torch.arange(beliefs.shape[1], device=beliefs.device)
        active_fixation = steps[:-1][None, :] < lengths[:, None]
        active_state = steps[None, :] <= lengths[:, None]
        fixation = self.fixation_head(features[:, :-1]).masked_fill(~active_fixation[..., None], 0.0)
        stop = self.stop_logits(features).masked_fill(~active_state[..., None], 0.0)
        trial = torch.arange(features.shape[0], device=features.device)
        choice = self.choice_logits(features[trial, lengths])
        return fixation, stop, choice, beliefs

    def observation_penalty(self):
        return self.gamma_lambda * self.belief.gamma

    def loss(
        self, fixation_logits, stop_logits, choice_logits, fixations, lengths, choices, train_mean_length
    ):
        return joint_loss(
            fixation_logits,
            stop_logits,
            choice_logits,
            fixations,
            lengths,
            choices,
            train_mean_length,
            self.observation_penalty(),
        )
