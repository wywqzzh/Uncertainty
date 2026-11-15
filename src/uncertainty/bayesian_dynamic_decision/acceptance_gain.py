"""Path acceptance plus one-step exploration gain for joint STOP and choice."""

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
    """Stop when current acceptance outweighs the benefit of another fixation.

    The two positive coefficients are represented in log space. There is no
    independent STOP network or extra accumulation of path belief. The optional
    progress term uses only the number of fixations already completed. The
    optional confirmation term reads the minimum normalized node entropy.
    """

    def __init__(self, belief, paths, *, reward_threshold=10.5, stop_bias=.1,
                 acceptance_weight=1., gain_weight=100., choice_temperature=1.,
                 reward_smoothing=.5, gamma_lambda=.01, progress_weight=None,
                 confirmation_weight=None):
        nn.Module.__init__(self)
        self.belief = belief
        self.gamma_lambda = gamma_lambda
        self.reward_smoothing = reward_smoothing
        self.fixation_head = nn.Linear(43, 14, dtype=torch.float64)
        self.path_rewards = PathRewardDistribution(paths)
        self.register_buffer('reward_levels', torch.arange(3, 19, dtype=torch.float64))
        initial = torch.tensor((reward_threshold - 3.) / 15., dtype=torch.float64)
        self.raw_reward_threshold = nn.Parameter(initial.logit())
        self.stop_bias = nn.Parameter(torch.tensor(stop_bias, dtype=torch.float64))
        self.log_acceptance_weight = nn.Parameter(torch.tensor(acceptance_weight, dtype=torch.float64).log())
        self.log_gain_weight = nn.Parameter(torch.tensor(gain_weight, dtype=torch.float64).log())
        self.raw_choice_temperature = nn.Parameter(torch.tensor(choice_temperature, dtype=torch.float64).expm1().log())
        progress = None if progress_weight is None else nn.Parameter(
            torch.tensor(progress_weight, dtype=torch.float64).expm1().log())
        self.register_parameter('raw_progress_weight', progress)
        confirmation = None if confirmation_weight is None else nn.Parameter(
            torch.tensor(confirmation_weight, dtype=torch.float64).log())
        self.register_parameter('log_confirmation_weight', confirmation)
        self._register_planning_buffers()

    @property
    def acceptance_weight(self):
        return self.log_acceptance_weight.exp()

    @property
    def gain_weight(self):
        return self.log_gain_weight.exp()

    @property
    def progress_weight(self):
        if self.raw_progress_weight is None:
            return self.stop_bias.new_zeros(())
        return F.softplus(self.raw_progress_weight)

    @property
    def confirmation_weight(self):
        return self.log_confirmation_weight.exp()

    def confirmation(self, beliefs):
        """Certainty of the most concentrated node belief, in [0, 1]."""
        _, entropy = self.belief.statistics(beliefs)
        return 1. - entropy.amin(-1)

    def readout(self, beliefs, fixation_logits, *, completed_fixations=None):
        values = self.decision_values(beliefs, fixation_logits)
        acceptance = self.acceptance_weight * values['path_evidence'].amax(-1)
        gain = self.gain_weight * values['exploration_gain']
        score = self.stop_bias + acceptance - gain
        if self.log_confirmation_weight is not None:
            score = score + self.confirmation_weight * self.confirmation(beliefs)
        if self.raw_progress_weight is not None:
            if completed_fixations is None:
                raise ValueError('Progress STOP requires the number of completed fixations.')
            score = score + self.progress_weight * completed_fixations
        return torch.stack((torch.zeros_like(score), score), -1), values['path_evidence'] / self.choice_temperature

    @torch.no_grad()
    def parameters_summary(self):
        result = dict(reward_threshold=float(self.reward_threshold), stop_bias=float(self.stop_bias),
            acceptance_weight=float(self.acceptance_weight), gain_weight=float(self.gain_weight),
            choice_temperature=float(self.choice_temperature), q_near=float(self.belief.q_near),
            a_far=float(self.belief.a_far), gamma=self.belief.gamma.cpu().tolist())
        retention = getattr(self.belief, 'memory_retention', None)
        if retention is not None:
            result['memory_retention'] = float(retention)
        if self.raw_progress_weight is not None:
            result['progress_weight'] = float(self.progress_weight)
        if self.log_confirmation_weight is not None:
            result['confirmation_weight'] = float(self.confirmation_weight)
        return result

    @property
    def reward_threshold(self):
        return 3. + 15. * self.raw_reward_threshold.sigmoid()

    @property
    def choice_temperature(self):
        return F.softplus(self.raw_choice_temperature)

    def acceptability(self, beliefs):
        """Return soft reward-threshold probability and its complement.

        Computing both sums avoids cancellation near probability one. The
        reward PMF is exact; the reward criterion uses fixed logistic smoothing.
        """
        rewards = self.path_rewards.reward_distributions(beliefs)
        margin = (self.reward_levels - self.reward_threshold) / self.reward_smoothing
        return rewards @ margin.sigmoid(), rewards @ (-margin).sigmoid()

    def path_evidence(self, beliefs):
        """Current belief log odds; history is accumulated by the belief filter."""
        probability, complement = self.acceptability(beliefs)
        return probability.log() - complement.log()

    def forward(self, value_indices, fixations, lengths, condition=None):
        args = () if condition is None else (condition,)
        beliefs = self.belief(value_indices, fixations, lengths, *args)
        return self.forward_beliefs(beliefs, fixations, lengths)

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

    def node_gains(self, beliefs, current_value=None):
        """Expected change in best path utility for each next fixation.

        Only the 24 affected path slots need conditional utility calculations.
        Observations are predicted from belief, never from hidden true values.
        If memory decays, compare the next state with the current pre-decay value;
        total gains can then be negative because continued search loses memory.
        """
        if current_value is None:
            current_value = self.acceptability(beliefs)[0].amax(-1)
        retention = getattr(self.belief, 'memory_retention', None)
        before = beliefs if retention is None else retention * beliefs + (1. - retention) * self.belief.prior
        joint = before.unsqueeze(-2) * self.belief.foveal_kernel()
        probability = joint.sum(-1)
        denominator = probability.masked_fill(probability == 0, 1.)
        posterior = joint / denominator.unsqueeze(-1)

        own = before[..., self.path_rewards.path_nodes, :]
        others = own[..., self.other_slots, :]
        pair = self.path_rewards._convolve(others[..., 0, :], others[..., 1, :], self.path_rewards.pair_kernel)
        utility = ((self.conditional_rewards - self.reward_threshold) / self.reward_smoothing).sigmoid()
        conditional = pair @ utility
        prior_value = (conditional[..., 0, :] * own[..., 0, :]).sum(-1)
        change = posterior[..., self.path_rewards.path_nodes, :, :] - own.unsqueeze(-2)
        change = (change * conditional.unsqueeze(-2)).sum(-1).flatten(-3, -2)
        change = F.pad(change, (0, 0, 0, 1))[..., self.node_path_slot, :]
        next_value = (prior_value[..., None, :, None] + change).amax(-2)
        return (probability * next_value).sum(-1) - current_value.unsqueeze(-1)

    def decision_values(self, beliefs, fixation_logits):
        probability, complement = self.acceptability(beliefs)
        evidence = probability.log() - complement.log()
        gains = self.node_gains(beliefs, probability.amax(-1))
        gain = (fixation_logits.softmax(-1) * gains).sum(-1)
        return dict(good_probability=probability, path_evidence=evidence,
                    node_gain=gains, exploration_gain=gain)

    def decision_logits(self, beliefs, previous_fixations, *, completed_fixations=None):
        single = beliefs.ndim == 2
        state = beliefs.unsqueeze(0) if single else beliefs
        fixation = self.fixation_head(self.state_features(state, previous_fixations))
        stop, choice = self.readout(state, fixation, completed_fixations=completed_fixations)
        return (fixation[0], stop[0], choice[0]) if single else (fixation, stop, choice)

    def forward_beliefs(self, beliefs, fixations, lengths):
        features = self.features(beliefs, fixations, lengths)
        steps = torch.arange(beliefs.shape[1], device=beliefs.device)[None]
        active = steps <= lengths[:, None]
        fixation_active = steps[:, :-1] < lengths[:, None]
        all_fixations = self.fixation_head(features)
        fixation = all_fixations[:, :-1].masked_fill(~fixation_active[..., None], 0.)
        stop = beliefs.new_zeros((*beliefs.shape[:2], 2))
        choices = beliefs.new_zeros((*beliefs.shape[:2], 8))
        completed = steps.expand_as(active)[active]
        stop[active], choices[active] = self.readout(
            beliefs[active], all_fixations[active], completed_fixations=completed)
        trial = torch.arange(len(lengths), device=beliefs.device)
        return fixation, stop, choices[trial, lengths], beliefs
