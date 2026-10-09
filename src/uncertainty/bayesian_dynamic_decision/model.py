"""One categorical model owns the decision layers and joint training objective."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .belief import BeliefFilter


class CategoricalModel(nn.Module):
    def __init__(self, belief: BeliefFilter, readout="linear", *, hidden_size=16, geometry=None,
                 path_information=None,
                 choice_lambda=.3, stop_lambda=1., accuracy_lambda=2., accuracy_tau=.02,
                 terminal_lambda=0., gamma_lambda=.01):
        super().__init__()
        if not math.isfinite(accuracy_tau) or accuracy_tau <= 0:
            raise ValueError("accuracy_tau must be positive and finite.")
        self.belief = belief
        self.choice_lambda = choice_lambda
        self.stop_lambda = stop_lambda
        self.terminal_lambda = terminal_lambda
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
            self.stop_encoder = nn.Identity()
            size = 43
            stop_size = input_size
        elif readout == "mlp":
            self.encoder = nn.Sequential(nn.Linear(input_size, hidden_size, dtype=torch.float64), nn.Tanh())
            self.stop_encoder = nn.Sequential(nn.Linear(input_size, hidden_size, dtype=torch.float64), nn.Tanh())
            size = hidden_size
            stop_size = hidden_size
        else:
            raise ValueError("readout must be 'local', 'linear' or 'mlp'.")
        if readout == "local":
            self.register_buffer("bias_features", self.make_bias_features(geometry))
            self.fixation_head = nn.Linear(14, 1, bias=False, dtype=torch.float64)
        else:
            self.fixation_head = nn.Linear(size, 14, dtype=torch.float64)
        self.stop_drift_head = nn.Linear(stop_size, 1, dtype=torch.float64)
        self.raw_stop_boundary = nn.Parameter(torch.tensor(math.log(math.expm1(4.0)), dtype=torch.float64))
        self.raw_stop_temperature = nn.Parameter(torch.tensor(math.log(math.expm1(1.0)), dtype=torch.float64))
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

    def state_features(self, beliefs, previous_fixations):
        """Features for one belief state; previous_fixations uses 0 for center."""
        if beliefs.ndim == 2:
            beliefs = beliefs.unsqueeze(0)
        previous_fixations = torch.as_tensor(previous_fixations, dtype=torch.long, device=beliefs.device).reshape(-1)
        if previous_fixations.numel() == 1 and beliefs.shape[0] > 1:
            previous_fixations = previous_fixations.expand(beliefs.shape[0])
        means, entropy = self.belief.statistics(beliefs)
        one_hot = F.one_hot(previous_fixations, num_classes=15).to(beliefs.dtype)
        features = torch.cat((means, entropy, one_hot), dim=-1)
        if self.path_information is not None:
            information = self.path_information(beliefs, self.belief.foveal_kernel())
            features = torch.cat((features, information / self.path_information.feature_scale), dim=-1)
        return features

    @property
    def stop_boundary(self):
        return F.softplus(self.raw_stop_boundary)

    @property
    def stop_temperature(self):
        return F.softplus(self.raw_stop_temperature)

    def stop_drift(self, features):
        return F.softplus(self.stop_drift_head(self.stop_encoder(features)).squeeze(-1))

    @staticmethod
    def cumulative_evidence(drift):
        steps = drift.shape[1]
        weights = torch.ones((steps, steps), dtype=drift.dtype, device=drift.device).triu()
        return drift @ weights

    def stop_hazard_logits(self, features, active_state):
        drift = self.stop_drift(features).masked_fill(~active_state, 0.)
        evidence = self.cumulative_evidence(drift)
        stop_logit = (evidence - self.stop_boundary) / self.stop_temperature
        logits = torch.stack((torch.zeros_like(stop_logit), stop_logit), dim=-1)
        return logits.masked_fill(~active_state[..., None], 0.)

    def decision_step(self, beliefs, previous_fixations, stop_evidence):
        """Return one-state logits and updated DDM stop evidence."""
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
        drift = self.stop_drift(features)
        evidence = torch.as_tensor(stop_evidence, dtype=beliefs.dtype, device=beliefs.device).reshape(-1)
        if evidence.numel() == 1 and beliefs.shape[0] > 1:
            evidence = evidence.expand(beliefs.shape[0])
        evidence = evidence + drift
        stop_logit = (evidence - self.stop_boundary) / self.stop_temperature
        stop_logits = torch.stack((torch.zeros_like(stop_logit), stop_logit), dim=-1)
        choice_logits = self.choice_head(hidden)
        if single:
            return fixation_logits[0], stop_logits[0], choice_logits[0], evidence[0]
        return fixation_logits, stop_logits, choice_logits, evidence

    def forward(self, value_indices, fixations, lengths):
        """Return fixation, stop and choice logits with causal terminal indexing."""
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
            fixation_logits = self.fixation_head(local).squeeze(-1)
        else:
            fixation_logits = self.fixation_head(hidden[:, :-1])
        active_fixation = torch.arange(fixations.shape[1], device=fixations.device)[None, :] < lengths[:, None]
        active_state = torch.arange(beliefs.shape[1], device=fixations.device)[None, :] <= lengths[:, None]
        fixation_logits = fixation_logits.masked_fill(~active_fixation[..., None], 0.)
        stop_logits = self.stop_hazard_logits(features, active_state)
        terminal = hidden[torch.arange(hidden.shape[0], device=hidden.device), lengths]
        return fixation_logits, stop_logits, self.choice_head(terminal), beliefs

    def loss(self, fixation_logits, stop_logits, choice_logits, fixations, lengths, choices, train_mean_length):
        """Joint masked objective; train_mean_length is positive and fixed by TRAIN."""
        batch_size, steps, _ = fixation_logits.shape
        active = torch.arange(steps, device=fixation_logits.device)[None, :] < lengths[:, None]
        logits = fixation_logits[active]
        targets = fixations[active] - 1
        fixation = fixation_logits.sum() * 0.
        if logits.shape[0]:
            fixation = F.cross_entropy(logits, targets, reduction="sum")
            target = logits.gather(1, targets[:, None]).squeeze(1)
            wrong = logits.scatter(1, targets[:, None], -torch.inf).max(dim=1).values
            smooth = torch.sigmoid((wrong - target) / self.accuracy_tau).sum()
            fixation = fixation + self.accuracy_lambda * smooth

        states = torch.arange(stop_logits.shape[1], device=stop_logits.device)[None, :]
        continue_mask = states < lengths[:, None]
        terminal_mask = states == lengths[:, None]
        stop_log_probability = stop_logits.log_softmax(-1)
        continue_log_probability = stop_log_probability[..., 0].masked_fill(~continue_mask, 0.).sum(1)
        terminal_log_probability = stop_log_probability[..., 1][terminal_mask]
        stop = -(continue_log_probability + terminal_log_probability).mean()
        terminal_logit = (stop_logits[..., 1] - stop_logits[..., 0])[terminal_mask]
        terminal = F.softplus(-terminal_logit).mean()
        choice = F.cross_entropy(choice_logits, choices, reduction="sum")
        return (fixation / (batch_size * train_mean_length)
                + self.stop_lambda * stop
                + self.terminal_lambda * terminal
                + self.choice_lambda * choice / batch_size
                + self.gamma_lambda * self.belief.gamma)
