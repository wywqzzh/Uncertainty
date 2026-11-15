"""One categorical model owns the decision layers and joint training objective."""

import torch
from torch import nn
from torch.nn import functional as F

from .belief import BeliefFilter


class CategoricalModel(nn.Module):
    def __init__(self, belief: BeliefFilter, *, gamma_lambda=.01):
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
        """Raw means, normalized entropy and previous-node one-hot; zero padding."""
        means, entropy = self.belief.statistics(beliefs)
        active = torch.arange(beliefs.shape[1], device=beliefs.device)[None, :] <= lengths[:, None]
        previous = torch.cat((fixations.new_zeros((fixations.shape[0], 1)), fixations), dim=1)
        previous = previous.masked_fill(~active, 0)
        one_hot = F.one_hot(previous, num_classes=15).to(beliefs.dtype)
        return torch.cat((means, entropy, one_hot), dim=-1).masked_fill(~active[..., None], 0.)

    def state_features(self, beliefs, previous_fixations):
        """Features for one belief state; previous_fixations uses 0 for center."""
        if beliefs.ndim == 2:
            beliefs = beliefs.unsqueeze(0)
        previous_fixations = torch.as_tensor(previous_fixations, dtype=torch.long, device=beliefs.device).reshape(-1)
        if previous_fixations.numel() == 1 and beliefs.shape[0] > 1:
            previous_fixations = previous_fixations.expand(beliefs.shape[0])
        means, entropy = self.belief.statistics(beliefs)
        one_hot = F.one_hot(previous_fixations, num_classes=15).to(beliefs.dtype)
        return torch.cat((means, entropy, one_hot), dim=-1)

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
        fixation = self.fixation_head(features[:, :-1]).masked_fill(~active_fixation[..., None], 0.)
        stop = self.stop_logits(features).masked_fill(~active_state[..., None], 0.)
        trial = torch.arange(features.shape[0], device=features.device)
        choice = self.choice_logits(features[trial, lengths])
        return fixation, stop, choice, beliefs

    def observation_penalty(self):
        return self.gamma_lambda * self.belief.gamma

    def loss(self, fixation_logits, stop_logits, choice_logits, fixations, lengths, choices, train_mean_length):
        """Joint masked objective; train_mean_length is positive and fixed by TRAIN."""
        batch_size, steps, _ = fixation_logits.shape
        active = torch.arange(steps, device=fixation_logits.device)[None, :] < lengths[:, None]
        logits = fixation_logits[active]
        targets = fixations[active] - 1
        fixation = F.cross_entropy(logits, targets, reduction="sum")

        states = torch.arange(stop_logits.shape[1], device=stop_logits.device)[None, :]
        continue_mask = states < lengths[:, None]
        terminal_mask = states == lengths[:, None]
        stop_log_probability = stop_logits.log_softmax(-1)
        stop = -(stop_log_probability[..., 0][continue_mask].sum()
                 + stop_log_probability[..., 1][terminal_mask].sum()) / batch_size
        choice = F.cross_entropy(choice_logits, choices, reduction="sum")
        return (fixation / (batch_size * train_mean_length)
                + stop
                + choice / batch_size
                + self.observation_penalty())
