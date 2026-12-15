"""Normalized node-value/entropy choice with two-term confirmation STOP."""

import torch
from torch import nn
from torch.nn import functional as F

from uncertainty.belief.statistics import node_value
from uncertainty.decision.choice import node_scores
from uncertainty.decision.stop import ConfirmationStop
from uncertainty.models.baseline import CategoricalModel


class NodePathChoiceModel(CategoricalModel):
    """Positive value/entropy weights with confirmation STOP.

    Default: three depth-shared value weights and three entropy penalties.
    Alternatively use 14 pairs of node-specific weights.
    Entropy is normalized six-category NODE entropy.
    No reward convolution, extra temperature or assumed order of decisions.
    """

    normalize_values = True

    def __init__(
        self,
        belief,
        paths,
        *,
        stop_confirmation,
        value_weights=(2.5, 2.5, 2.5),
        entropy_weights=(1.0, 1.0, 1.0),
        weight_scope='depth',
    ):
        nn.Module.__init__(self)
        if weight_scope not in ('depth', 'node'):
            raise ValueError('Use depth weights or node weights.')
        self.weight_scope = weight_scope
        self.belief = belief
        self.fixation_head = nn.Linear(43, 14, dtype=torch.float64)
        self.initialize_value_scale()
        self.register_buffer('path_nodes', torch.tensor(paths, dtype=torch.long) - 1)
        count = 3 if weight_scope == 'depth' else 14
        for name, values in (('value', value_weights), ('entropy', entropy_weights)):
            start = torch.as_tensor(values, dtype=torch.float64)
            if start.shape != (count,) or not torch.all(torch.isfinite(start) & (start > 0)):
                raise ValueError(f'{name}_weights must contain {count} positive finite values.')
            self.register_parameter('raw_' + name + '_weights', nn.Parameter(start.expm1().log()))
        self.stop_confirmation = ConfirmationStop(paths, **stop_confirmation)

    @property
    def value_weights(self):
        return F.softplus(self.raw_value_weights)

    @property
    def entropy_weights(self):
        return F.softplus(self.raw_entropy_weights)

    @torch.no_grad()
    def initialize_value_scale(self):
        """Keep fresh fixation logits unchanged when switching feature units."""
        weights = self.fixation_head.weight[:, :14]
        self.fixation_head.bias.add_(3.5 * weights.sum(-1))
        weights.mul_(2.5)

    def _value_features(self, features):
        return torch.cat((node_value(features[..., :14]), features[..., 14:]), dim=-1)

    def features(self, beliefs, fixations, lengths):
        features = self._value_features(super().features(beliefs, fixations, lengths))
        active = torch.arange(beliefs.shape[1], device=beliefs.device)[None] <= lengths[:, None]
        return features.masked_fill(~active[..., None], 0.0)

    def state_features(self, beliefs, previous_fixations):
        return self._value_features(super().state_features(beliefs, previous_fixations))

    def choice_logits(self, features):
        return node_scores(
            features[..., :14],
            features[..., 14:28],
            self.path_nodes,
            self.value_weights,
            self.entropy_weights,
            self.weight_scope,
        )

    def forward(self, value_indices, fixations, lengths, condition=None):
        beliefs = self.belief(value_indices, fixations, lengths, condition)
        features = self.features(beliefs, fixations, lengths)
        active = torch.arange(fixations.shape[1], device=fixations.device)[None] < lengths[:, None]
        fixation = self.fixation_head(features[:, :-1]).masked_fill(~active[..., None], 0.0)
        terminal = features[torch.arange(len(lengths), device=lengths.device), lengths]
        stop = self.sequence_stop(beliefs, features, lengths)
        return fixation, stop, self.choice_logits(terminal), beliefs

    def sequence_stop(self, beliefs, features, lengths):
        active = torch.arange(beliefs.shape[1], device=beliefs.device)[None] <= lengths[:, None]
        stop = beliefs.new_zeros((*beliefs.shape[:2], 2))
        stop[active] = self.stop_confirmation(beliefs[active], self.fixation_head(features[active]))
        return stop

    def state_choice_logits(self, beliefs, features):
        return self.choice_logits(features)

    def decision_logits(self, beliefs, previous_fixations, *, completed_fixations=None):
        single = beliefs.ndim == 2
        states = beliefs.unsqueeze(0) if single else beliefs
        features = self.state_features(states, previous_fixations)
        fixation = self.fixation_head(features)
        stop = self.stop_confirmation(states, fixation)
        choice = self.state_choice_logits(states, features)
        return (fixation[0], stop[0], choice[0]) if single else (fixation, stop, choice)

    def observation_penalty(self):
        # The retained normalized experiment omits gamma regularization.
        return self.fixation_head.weight.new_zeros(())

    @torch.no_grad()
    def parameters_summary(self):
        result = dict(
            value_weights=self.value_weights.cpu().tolist(),
            entropy_weights=self.entropy_weights.cpu().tolist(),
            q_near=float(self.belief.q_near),
            memory_retention=float(self.belief.memory_retention),
        )
        result['normalize_values'] = True
        result.update(a_far=float(self.belief.a_far), gamma=self.belief.gamma.cpu().tolist())
        if self.weight_scope != 'depth':
            result['weight_scope'] = self.weight_scope
        if hasattr(self.belief, 'parameters_summary'):
            result.update(self.belief.parameters_summary())
        result.update(self.stop_confirmation.parameters_summary())
        return result
