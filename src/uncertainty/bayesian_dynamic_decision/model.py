"""One categorical model owns the decision layers and joint training objective."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .belief import BeliefFilter


class CategoricalModel(nn.Module):
    def __init__(self, belief: BeliefFilter, readout="linear", *, hidden_size=16, geometry=None,
                 path_information=None,
                 choice_lambda=.3, accuracy_lambda=2., accuracy_tau=.02, gamma_lambda=.01):
        super().__init__()
        if not math.isfinite(accuracy_tau) or accuracy_tau <= 0:
            raise ValueError("accuracy_tau must be positive and finite.")
        self.belief = belief
        self.choice_lambda = choice_lambda
        self.accuracy_lambda = accuracy_lambda
        self.accuracy_tau = accuracy_tau
        self.gamma_lambda = gamma_lambda
        self.readout = readout
        self.path_information = path_information
        input_size = 43
        if path_information is not None:
            if readout != "mlp":
                raise ValueError("Path information is supported by the MLP readout.")
            input_size += path_information.output_size
        if readout in ("linear", "local"):
            self.encoder = nn.Identity()
            size = 43
        elif readout == "mlp":
            self.encoder = nn.Sequential(nn.Linear(input_size, hidden_size, dtype=torch.float64), nn.Tanh())
            size = hidden_size
        else:
            raise ValueError("readout must be 'local', 'linear' or 'mlp'.")
        if readout == "local":
            self.register_buffer("bias_features", self.make_bias_features(geometry))
            self.eye_head = nn.Linear(14, 1, bias=False, dtype=torch.float64)
        else:
            self.eye_head = nn.Linear(size, 14, dtype=torch.float64)
        self.choice_head = nn.Linear(size, 8, dtype=torch.float64)

    @staticmethod
    def make_bias_features(geometry):
        """Static (source, target, feature) table, matching the original raw policy."""
        side = torch.tensor(geometry.side, dtype=torch.float64)
        target_side = side[1:].expand(15, -1)
        switch = torch.where(target_side != side[:, None], 1., -1.)
        switch[0] = 0.
        classes = torch.tensor(geometry.node_class[1:])
        vertical = torch.tensor(geometry.coordinates[1:, 1]).sign().expand(15, -1)
        features = [
            -torch.tensor(geometry.distances[:, 1:]),
            2. * target_side - 1., switch,
        ]
        for index in range(3):
            features.append((classes == index).expand(15, -1))
        for values in (geometry.tree_distances, geometry.descendants,
                       geometry.ancestors, geometry.same_level):
            features.append(torch.tensor(values[:, 1:]))
        features.extend((vertical * target_side, vertical * (1. - target_side)))
        return torch.stack(features, dim=-1).to(torch.float64)

    def features(self, beliefs, fixations, lengths):
        """Raw means, normalized entropy and previous-node one-hot; zero padding."""
        means, entropy = self.belief.statistics(beliefs)
        active = torch.arange(beliefs.shape[1], device=beliefs.device)[None, :] <= lengths[:, None]
        previous = torch.cat((fixations.new_zeros((fixations.shape[0], 1)), fixations), dim=1)
        previous = previous.masked_fill(~active, 0)
        one_hot = F.one_hot(previous, num_classes=15).to(beliefs.dtype)
        return torch.cat((means, entropy, one_hot), dim=-1).masked_fill(~active[..., None], 0.)

    def forward(self, value_indices, fixations, lengths):
        """Return (eye_logits, choice_logits, beliefs), with causal terminal indexing."""
        beliefs = self.belief(value_indices, fixations, lengths)
        features = self.features(beliefs, fixations, lengths)
        if self.path_information is not None:
            valid = torch.arange(beliefs.shape[1], device=beliefs.device)[None, :] <= lengths[:, None]
            information = self.path_information(beliefs[valid], self.belief.foveal_kernel())
            information = information / self.path_information.feature_scale
            extra = features.new_zeros((*features.shape[:2], information.shape[-1]))
            extra[valid] = information
            features = torch.cat((features, extra), -1)
        hidden = self.encoder(features)
        if self.readout == "local":
            previous = torch.cat((fixations.new_zeros((fixations.shape[0], 1)), fixations), dim=1)[:, :-1]
            previous = previous.clamp_min(0)
            means, entropy = self.belief.statistics(beliefs[:, :-1])
            local = torch.cat((means[..., None], entropy[..., None],
                               self.bias_features[previous]), dim=-1)
            eye_logits = self.eye_head(local).squeeze(-1)
        else:
            eye_logits = self.eye_head(hidden[:, :-1])
        active = torch.arange(fixations.shape[1], device=fixations.device)[None, :] < lengths[:, None]
        eye_logits = eye_logits.masked_fill(~active[..., None], 0.)
        terminal = hidden[torch.arange(hidden.shape[0], device=hidden.device), lengths]
        return eye_logits, self.choice_head(terminal), beliefs

    def loss(self, eye_logits, choice_logits, fixations, lengths, choices, train_mean_length):
        """Joint masked objective; train_mean_length is positive and fixed by TRAIN."""
        batch_size, steps, _ = eye_logits.shape
        active = torch.arange(steps, device=eye_logits.device)[None, :] < lengths[:, None]
        # Gather only valid predictions, so padding labels never reach CE/gather.
        logits = eye_logits[active]
        targets = fixations[active] - 1
        eye = eye_logits.sum() * 0.
        if logits.shape[0]:
            eye = F.cross_entropy(logits, targets, reduction="sum")
            target = logits.gather(1, targets[:, None]).squeeze(1)
            wrong = logits.scatter(1, targets[:, None], -torch.inf).max(dim=1).values
            smooth = torch.sigmoid((wrong - target) / self.accuracy_tau).sum()
            eye = eye + self.accuracy_lambda * smooth
        choice = F.cross_entropy(choice_logits, choices, reduction="sum")
        return (eye / (batch_size * train_mean_length)
                + self.choice_lambda * choice / batch_size + self.gamma_lambda * self.belief.gamma)
