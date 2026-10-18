"""One categorical model owns the decision layers and joint training objective."""

import torch
from torch import nn
from torch.nn import functional as F

from .belief import BeliefFilter
from .readouts import DecisionReadout


class CategoricalModel(nn.Module):
    def __init__(self, belief: BeliefFilter, readout="linear", *, stop_baseline,
                 hidden_size=16, geometry=None, stop_smoothness=.01, gamma_lambda=.01,
                 choice_readout="shared", decision_readouts=None):
        super().__init__()
        self.belief = belief
        self.stop_smoothness = stop_smoothness
        self.gamma_lambda = gamma_lambda
        if decision_readouts is not None:
            self.readout = "linear"
            self.choice_readout = "node_linear"
            self.encoder = nn.Identity()
            self.fixation_head = DecisionReadout(43, 14, **decision_readouts["fixation"])
            self.choice_encoder = nn.Identity()
            self.choice_head = DecisionReadout(28, 8, **decision_readouts["choice"])
        else:
            self.readout = readout
            self.choice_readout = choice_readout
            if readout in ("linear", "local"):
                self.encoder = nn.Identity()
                size = 43
            elif readout == "mlp":
                self.encoder = nn.Sequential(nn.Linear(43, hidden_size, dtype=torch.float64), nn.Tanh())
                size = hidden_size
            else:
                raise ValueError("readout must be 'local', 'linear' or 'mlp'.")
            if readout == "local":
                self.register_buffer("bias_features", self.make_bias_features(geometry))
                self.fixation_head = nn.Linear(14, 1, bias=False, dtype=torch.float64)
            else:
                self.fixation_head = nn.Linear(size, 14, dtype=torch.float64)
            if choice_readout == "shared":
                self.choice_head = nn.Linear(size, 8, dtype=torch.float64)
            elif choice_readout == "node_mlp":
                self.choice_encoder = nn.Sequential(nn.Linear(28, hidden_size, dtype=torch.float64), nn.Tanh())
                self.choice_head = nn.Linear(hidden_size, 8, bias=False, dtype=torch.float64)
                nn.init.zeros_(self.choice_head.weight)
            elif choice_readout == "node_linear":
                self.choice_encoder = nn.Identity()
                self.choice_head = nn.Linear(28, 8, bias=False, dtype=torch.float64)
                nn.init.zeros_(self.choice_head.weight)
            else:
                raise ValueError("choice_readout must be 'shared', 'node_mlp' or 'node_linear'.")
        self.stop_baseline = nn.Parameter(torch.tensor(stop_baseline, dtype=torch.float64))
        stop_hidden_size = 16 if decision_readouts is not None else hidden_size
        self.stop_encoder = nn.Sequential(nn.Linear(28, stop_hidden_size, dtype=torch.float64), nn.Tanh())
        self.stop_head = nn.Linear(stop_hidden_size, 2, bias=False, dtype=torch.float64)
        nn.init.zeros_(self.stop_head.weight)

    def choice_logits(self, features, hidden):
        if self.choice_readout in ("node_mlp", "node_linear"):
            hidden = self.choice_encoder(features[..., :28])
        return self.choice_head(hidden)

    def stop_logits(self, features, fixation_count):
        """Time is the number of completed fixations, including zero at center."""
        logits = self.stop_head(self.stop_encoder(features[..., :28]))
        steps = torch.as_tensor(fixation_count, dtype=torch.long, device=features.device)
        baseline = self.stop_baseline[steps.clamp_max(self.stop_baseline.numel() - 1)]
        return logits + torch.stack((torch.zeros_like(baseline), baseline), dim=-1)

    def stop_penalty(self):
        if self.stop_baseline.numel() < 3:
            return self.belief.q_near * 0.
        return self.stop_smoothness * self.stop_baseline.diff(n=2).square().mean()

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

    def decision_logits(self, beliefs, previous_fixations, fixation_count=0):
        """Return fixation, stop and choice logits for one current state."""
        single = beliefs.ndim == 2
        if single:
            beliefs = beliefs.unsqueeze(0)
        features = self.state_features(beliefs, previous_fixations)
        hidden = self.encoder(features)
        if self.readout == "local":
            previous = torch.as_tensor(previous_fixations, dtype=torch.long, device=beliefs.device).reshape(-1)
            if previous.numel() == 1 and beliefs.shape[0] > 1:
                previous = previous.expand(beliefs.shape[0])
            previous = previous.clamp_min(0)
            means, entropy = self.belief.statistics(beliefs)
            local = torch.cat((means[..., None], entropy[..., None],
                               self.bias_features[previous]), dim=-1)
            fixation_logits = self.fixation_head(local).squeeze(-1)
        else:
            fixation_logits = self.fixation_head(hidden)
        stop_logits = self.stop_logits(features, fixation_count)
        choice_logits = self.choice_logits(features, hidden)
        if single:
            return fixation_logits[0], stop_logits[0], choice_logits[0]
        return fixation_logits, stop_logits, choice_logits

    def forward(self, value_indices, fixations, lengths):
        """Return fixation, stop and choice logits with causal terminal indexing."""
        beliefs = self.belief(value_indices, fixations, lengths)
        features = self.features(beliefs, fixations, lengths)
        hidden = self.encoder(features)
        active_fixation = torch.arange(fixations.shape[1], device=fixations.device)[None, :] < lengths[:, None]
        if self.readout == "local":
            previous = torch.cat((fixations.new_zeros((fixations.shape[0], 1)), fixations), dim=1)[:, :-1]
            previous = previous.masked_fill(~active_fixation, 0)
            means, entropy = self.belief.statistics(beliefs[:, :-1])
            local = torch.cat((means[..., None], entropy[..., None],
                               self.bias_features[previous]), dim=-1)
            fixation_logits = self.fixation_head(local).squeeze(-1)
        else:
            fixation_logits = self.fixation_head(hidden[:, :-1])
        active_state = torch.arange(beliefs.shape[1], device=fixations.device)[None, :] <= lengths[:, None]
        fixation_logits = fixation_logits.masked_fill(~active_fixation[..., None], 0.)
        steps = torch.arange(beliefs.shape[1], device=beliefs.device)
        stop_logits = self.stop_logits(features, steps).masked_fill(~active_state[..., None], 0.)
        trial = torch.arange(hidden.shape[0], device=hidden.device)
        choice_logits = self.choice_logits(features[trial, lengths], hidden[trial, lengths])
        return fixation_logits, stop_logits, choice_logits, beliefs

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
                + self.gamma_lambda * self.belief.gamma
                + self.stop_penalty())
