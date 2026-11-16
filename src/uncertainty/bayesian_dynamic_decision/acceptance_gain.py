"""Path acceptance plus one-step exploration gain for joint STOP and choice."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .model import CategoricalModel


class PathRewardDistribution(nn.Module):
    """Exact three-node reward PMFs on the 16 rewards 3..18."""

    def __init__(self, paths):
        super().__init__()
        values = torch.arange(6)
        self.register_buffer('path_nodes', torch.tensor(paths.copy(), dtype=torch.long) - 1)
        self.register_buffer('pair_kernel', F.one_hot(
            values[:, None] + values[None, :], 11).double().reshape(36, 11))
        self.register_buffer('sum_kernel', F.one_hot(
            values[:, None] + torch.arange(11)[None, :], 16).double().reshape(66, 16))

    @staticmethod
    def _convolve(left, right, kernel):
        return (left.unsqueeze(-1) * right.unsqueeze(-2)).flatten(-2) @ kernel

    def reward_distributions(self, beliefs):
        own = beliefs[..., self.path_nodes, :]
        pair = self._convolve(own[..., 0, :], own[..., 1, :], self.pair_kernel)
        return self._convolve(own[..., 2, :], pair, self.sum_kernel)


class AcceptanceGainModel(CategoricalModel):
    """Learned reward acceptance, exploration gain and local confirmation.

    Reward smoothing is shared and learned. The reward criterion is shared by
    default; a vector gives one criterion per known task condition.
    """

    def __init__(self, belief, paths, *, reward_threshold=10.5, stop_bias=.1,
                 acceptance_weight=1., gain_weight=100., choice_temperature=1.,
                 reward_smoothing=.5, gamma_lambda=.01,
                 confirmation_weight=1., confirmation_center=.5,
                 choice_mode='acceptance', choice_weight=1.):
        nn.Module.__init__(self)
        if choice_mode not in ('acceptance', 'mean_entropy'):
            raise ValueError(f'Unknown choice mode: {choice_mode}')
        self.belief = belief
        self.gamma_lambda = gamma_lambda
        self.raw_reward_smoothing = nn.Parameter(
            torch.tensor(reward_smoothing - .05, dtype=torch.float64).expm1().log())
        self.confirmation_center = confirmation_center
        self.fixation_head = nn.Linear(43, 14, dtype=torch.float64)
        self.path_rewards = PathRewardDistribution(paths)
        self.register_buffer('reward_levels', torch.arange(3, 19, dtype=torch.float64))
        initial = (torch.tensor(reward_threshold, dtype=torch.float64) - 3.) / 15.
        self.raw_reward_threshold = nn.Parameter(initial.logit())
        centered_bias = stop_bias + confirmation_weight * confirmation_center
        self.stop_bias = nn.Parameter(torch.tensor(centered_bias, dtype=torch.float64))
        self.log_acceptance_weight = nn.Parameter(torch.tensor(acceptance_weight, dtype=torch.float64).log())
        self.log_gain_weight = nn.Parameter(torch.tensor(gain_weight, dtype=torch.float64).log())
        self.raw_choice_temperature = nn.Parameter(torch.tensor(choice_temperature, dtype=torch.float64).expm1().log())
        self.log_confirmation_weight = nn.Parameter(
            torch.tensor(confirmation_weight, dtype=torch.float64).log())
        self.choice_mode = choice_mode
        if choice_mode != 'acceptance':
            self.raw_choice_weight = nn.Parameter(
                torch.tensor(choice_weight, dtype=torch.float64).expm1().log())
        self._register_planning_buffers()

    @property
    def acceptance_weight(self):
        return self.log_acceptance_weight.exp()

    @property
    def gain_weight(self):
        return self.log_gain_weight.exp()

    @property
    def confirmation_weight(self):
        return self.log_confirmation_weight.exp()

    @property
    def reward_smoothing(self):
        return .05 + F.softplus(self.raw_reward_smoothing)

    @staticmethod
    def path_entropy(rewards):
        return -(rewards * rewards.clamp_min(torch.finfo(rewards.dtype).tiny).log()).sum(-1) / math.log(16.)

    def confirmation(self, beliefs):
        """Certainty of the most concentrated node belief."""
        _, entropy = self.belief.statistics(beliefs)
        return 1. - entropy.amin(-1)

    def readout(self, beliefs, fixation_logits, *, condition=None):
        values = self.decision_values(beliefs, fixation_logits, condition=condition)
        gain = self.gain_weight * values['exploration_gain']
        acceptance = self.acceptance_weight * values['path_evidence'].amax(-1)
        score = self.stop_bias + acceptance - gain
        confirmation = self.confirmation(beliefs)
        score = score + self.confirmation_weight * (confirmation - self.confirmation_center)
        return torch.stack((torch.zeros_like(score), score), -1), self.choice_scores(values)

    @property
    def choice_weight(self):
        return F.softplus(self.raw_choice_weight)

    def choice_scores(self, values):
        """Acceptance log odds or path mean minus a shared entropy penalty."""
        if self.choice_mode == 'acceptance':
            return values['path_evidence'] / self.choice_temperature
        rewards = values['reward_distribution']
        mean = rewards @ self.reward_levels
        uncertainty = self.path_entropy(rewards)
        return (mean - self.choice_weight * uncertainty) / self.choice_temperature

    @torch.no_grad()
    def parameters_summary(self):
        result = dict(reward_threshold=self.reward_threshold.cpu().tolist(), stop_bias=float(self.stop_bias),
            gain_weight=float(self.gain_weight),
            choice_temperature=float(self.choice_temperature), q_near=float(self.belief.q_near),
            a_far=float(self.belief.a_far), gamma=self.belief.gamma.cpu().tolist())
        retention = getattr(self.belief, 'memory_retention', None)
        if retention is not None:
            result['memory_retention'] = float(retention)
        result['confirmation_weight'] = float(self.confirmation_weight)
        result['reward_smoothing'] = float(self.reward_smoothing)
        if self.choice_mode != 'acceptance':
            result['choice_weight'] = float(self.choice_weight)
        result['acceptance_weight'] = float(self.acceptance_weight)
        return result

    @property
    def reward_threshold(self):
        return 3. + 15. * self.raw_reward_threshold.sigmoid()

    def condition_threshold(self, condition=None):
        threshold = self.reward_threshold
        if threshold.ndim == 0:
            return threshold
        if condition is None:
            raise ValueError('Condition-specific reward thresholds require a condition index.')
        return threshold[condition]

    @property
    def choice_temperature(self):
        return F.softplus(self.raw_choice_temperature)

    def acceptability(self, beliefs, condition=None):
        """Return soft reward-threshold probability and its complement.

        Computing both sums avoids cancellation near probability one. The
        reward PMF is exact; logistic smoothing is shared and learned.
        """
        rewards = self.path_rewards.reward_distributions(beliefs)
        margin = (self.reward_levels - self.condition_threshold(condition)) / self.reward_smoothing
        return rewards @ margin.sigmoid(), rewards @ (-margin).sigmoid()

    def path_evidence(self, beliefs, condition=None):
        """Current belief log odds; history is accumulated by the belief filter."""
        probability, complement = self.acceptability(beliefs, condition)
        return probability.log() - complement.log()

    def forward(self, value_indices, fixations, lengths, condition=None):
        args = () if condition is None else (condition,)
        beliefs = self.belief(value_indices, fixations, lengths, *args)
        return self.forward_beliefs(beliefs, fixations, lengths, condition)

    def observation_penalty(self):
        return self.gamma_lambda * self.belief.gamma.mean()

    def _register_planning_buffers(self):
        """Index the 24 path-node slots used by all one-step planners."""
        self.register_buffer('other_slots', torch.tensor([[1, 2], [0, 2], [0, 1]]))
        totals = torch.arange(2, 13)[:, None] + torch.arange(1, 7)[None]
        self.register_buffer('conditional_rewards', totals.double())
        # Each affected (node,path) selects one of 24 path slots; 24 means zero.
        lookup = torch.full((14, 8), 24, dtype=torch.long)
        for path, nodes in enumerate(self.path_rewards.path_nodes):
            lookup[nodes, path] = torch.arange(3) + 3 * path
        self.register_buffer('node_path_slot', lookup)

    def node_gains(self, beliefs, current_value=None, condition=None):
        """Expected change in best path utility for each next fixation.

        Only the 24 affected path slots need conditional utility calculations.
        Observations are predicted from belief, never from hidden true values.
        If memory decays, compare the next state with the current pre-decay value;
        total gains can then be negative because continued search loses memory.
        """
        if current_value is None:
            current_value = self.acceptability(beliefs, condition)[0].amax(-1)
        retention = getattr(self.belief, 'memory_retention', None)
        before = beliefs if retention is None else retention * beliefs + (1. - retention) * self.belief.prior
        joint = before.unsqueeze(-2) * self.belief.foveal_kernel()
        probability = joint.sum(-1)
        denominator = probability.masked_fill(probability == 0, 1.)
        posterior = joint / denominator.unsqueeze(-1)

        own = before[..., self.path_rewards.path_nodes, :]
        others = own[..., self.other_slots, :]
        pair = self.path_rewards._convolve(others[..., 0, :], others[..., 1, :], self.path_rewards.pair_kernel)
        utility = ((self.conditional_rewards - self.condition_threshold(condition)) / self.reward_smoothing).sigmoid()
        conditional = pair @ utility
        prior_value = (conditional[..., 0, :] * own[..., 0, :]).sum(-1)
        change = posterior[..., self.path_rewards.path_nodes, :, :] - own.unsqueeze(-2)
        change = (change * conditional.unsqueeze(-2)).sum(-1).flatten(-3, -2)
        change = F.pad(change, (0, 0, 0, 1))[..., self.node_path_slot, :]
        next_value = (prior_value[..., None, :, None] + change).amax(-2)
        return (probability * next_value).sum(-1) - current_value.unsqueeze(-1)

    def decision_values(self, beliefs, fixation_logits, condition=None):
        rewards = self.path_rewards.reward_distributions(beliefs)
        margin = (self.reward_levels - self.condition_threshold(condition)) / self.reward_smoothing
        probability, complement = rewards @ margin.sigmoid(), rewards @ (-margin).sigmoid()
        evidence = probability.log() - complement.log()
        gains = self.node_gains(beliefs, probability.amax(-1), condition)
        gain = (fixation_logits.softmax(-1) * gains).sum(-1)
        return dict(good_probability=probability, path_evidence=evidence,
                    node_gain=gains, exploration_gain=gain, reward_distribution=rewards)

    def decision_logits(self, beliefs, previous_fixations, *, completed_fixations=None):
        single = beliefs.ndim == 2
        state = beliefs.unsqueeze(0) if single else beliefs
        fixation = self.fixation_head(self.state_features(state, previous_fixations))
        stop, choice = self.readout(state, fixation)
        return (fixation[0], stop[0], choice[0]) if single else (fixation, stop, choice)

    def forward_beliefs(self, beliefs, fixations, lengths, condition=None):
        features = self.features(beliefs, fixations, lengths)
        steps = torch.arange(beliefs.shape[1], device=beliefs.device)[None]
        active = steps <= lengths[:, None]
        fixation_active = steps[:, :-1] < lengths[:, None]
        all_fixations = self.fixation_head(features)
        fixation = all_fixations[:, :-1].masked_fill(~fixation_active[..., None], 0.)
        stop = beliefs.new_zeros((*beliefs.shape[:2], 2))
        choices = beliefs.new_zeros((*beliefs.shape[:2], 8))
        stop[active], choices[active] = self.readout(
            beliefs[active], all_fixations[active], condition=condition)
        trial = torch.arange(len(lengths), device=beliefs.device)
        return fixation, stop, choices[trial, lengths], beliefs
