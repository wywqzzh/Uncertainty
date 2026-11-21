"""Path-score choice with policy-weighted node and maximum-path confirmation."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .acceptance_gain import PathRewardDistribution
from .model import CategoricalModel


class UnifiedPathModel(CategoricalModel):
    """Jointly learn fixation, path choice and a two-term STOP readout."""

    def __init__(self, belief, paths, *, entropy_weight=1., choice_temperature=1.,
                 stop_bias=-1., acceptance_weight=1., policy_confirmation_weight=1.,
                 path_confirmation_weight=1., reward_threshold=10.5,
                 reward_smoothing=.5, use_acceptance=True, gamma_lambda=.01):
        nn.Module.__init__(self)
        self.belief = belief
        self.gamma_lambda = gamma_lambda
        self.use_acceptance = use_acceptance
        self.fixation_head = nn.Linear(43, 14, dtype=torch.float64)
        self.path_rewards = PathRewardDistribution(paths)
        self.register_buffer('reward_levels', torch.arange(3, 19, dtype=torch.float64))
        positive = dict(entropy_weight=entropy_weight, choice_temperature=choice_temperature)
        if use_acceptance:
            fraction = (torch.tensor(reward_threshold, dtype=torch.float64)-3.)/15.
            self.raw_reward_threshold = nn.Parameter(fraction.logit())
            positive.update(acceptance_weight=acceptance_weight, reward_smoothing=reward_smoothing-.05)
        for name, value in positive.items():
            self.register_parameter('raw_'+name, nn.Parameter(torch.tensor(value, dtype=torch.float64).expm1().log()))
        self.log_policy_confirmation_weight = nn.Parameter(torch.tensor(policy_confirmation_weight, dtype=torch.float64).log())
        self.log_path_confirmation_weight = nn.Parameter(torch.tensor(path_confirmation_weight, dtype=torch.float64).log())
        self.stop_bias = nn.Parameter(torch.tensor(stop_bias, dtype=torch.float64))
        # Keep these non-trainable indices so saved checkpoints and optimizer states round-trip exactly.
        self.register_buffer('other_slots', torch.tensor([[1, 2], [0, 2], [0, 1]]))
        lookup = torch.full((14, 8), 24, dtype=torch.long)
        for path, nodes in enumerate(self.path_rewards.path_nodes):
            lookup[nodes, path] = torch.arange(3) + 3*path
        self.register_buffer('node_path_slot', lookup)

    @property
    def entropy_weight(self):
        return F.softplus(self.raw_entropy_weight)

    @property
    def choice_temperature(self):
        return F.softplus(self.raw_choice_temperature)

    @property
    def policy_confirmation_weight(self):
        return self.log_policy_confirmation_weight.exp()

    @property
    def path_confirmation_weight(self):
        return self.log_path_confirmation_weight.exp()

    @property
    def acceptance_weight(self):
        return F.softplus(self.raw_acceptance_weight)

    @property
    def reward_smoothing(self):
        return .05 + F.softplus(self.raw_reward_smoothing)

    @property
    def reward_threshold(self):
        return 3. + 15.*self.raw_reward_threshold.sigmoid()

    def path_score(self, rewards, condition=None):
        mean = rewards @ self.reward_levels
        entropy = -(rewards*rewards.clamp_min(torch.finfo(rewards.dtype).tiny).log()).sum(-1)/math.log(16.)
        score = mean - self.entropy_weight*entropy
        if not self.use_acceptance:
            return score
        threshold = self.reward_threshold
        if threshold.ndim:
            threshold = threshold[condition]
        margin = (self.reward_levels-threshold)/self.reward_smoothing
        probability = rewards @ margin.sigmoid()
        complement = rewards @ (-margin).sigmoid()
        return score + self.acceptance_weight*(probability.log()-complement.log())

    def decision_values(self, beliefs, fixation_logits, condition=None):
        rewards = self.path_rewards.reward_distributions(beliefs)
        scores = self.path_score(rewards, condition)
        fixation_probability = fixation_logits.softmax(-1)
        _, entropy = self.belief.statistics(beliefs)
        policy_certainty = (fixation_probability*(1.-entropy)).sum(-1)
        policy_term = self.policy_confirmation_weight*(policy_certainty-.5)
        path_entropy = -(rewards*rewards.clamp_min(torch.finfo(rewards.dtype).tiny).log()).sum(-1)/math.log(16.)
        path_certainty = 1.-path_entropy.amin(-1)
        path_term = self.path_confirmation_weight*(path_certainty-.5)
        stop = self.stop_bias+policy_term
        stop = stop+path_term
        choice = scores/self.choice_temperature
        return dict(reward_distribution=rewards, path_score=scores,
                    choice_logits=choice, choice_probability=choice.softmax(-1),
                    policy_certainty=policy_certainty, policy_confirmation_term=policy_term,
                    path_certainty=path_certainty, path_confirmation_term=path_term, stop_score=stop)

    def readout(self, beliefs, fixation_logits, condition=None):
        values = self.decision_values(beliefs, fixation_logits, condition)
        score = values['stop_score']
        return torch.stack((torch.zeros_like(score), score), -1), values['choice_logits']

    def forward(self, value_indices, fixations, lengths, condition=None):
        args = () if condition is None else (condition,)
        beliefs = self.belief(value_indices, fixations, lengths, *args)
        fixation = self.fixation_head(self.features(beliefs, fixations, lengths))
        steps = torch.arange(beliefs.shape[1], device=beliefs.device)[None]
        active = steps <= lengths[:, None]
        stop = beliefs.new_zeros((*beliefs.shape[:2], 2))
        choice = beliefs.new_zeros((*beliefs.shape[:2], 8))
        stop[active], choice[active] = self.readout(beliefs[active], fixation[active], condition)
        fixation = fixation[:, :-1].masked_fill(~(steps[:, :-1] < lengths[:, None])[..., None], 0.)
        trial = torch.arange(len(lengths), device=lengths.device)
        return fixation, stop, choice[trial, lengths], beliefs

    def decision_logits(self, beliefs, previous_fixations, *, completed_fixations=None):
        single = beliefs.ndim == 2
        states = beliefs.unsqueeze(0) if single else beliefs
        fixation = self.fixation_head(self.state_features(states, previous_fixations))
        stop, choice = self.readout(states, fixation)
        return (fixation[0], stop[0], choice[0]) if single else (fixation, stop, choice)

    def observation_penalty(self):
        return self.gamma_lambda*self.belief.gamma.mean()

    @torch.no_grad()
    def parameters_summary(self):
        result = dict(entropy_weight=float(self.entropy_weight), choice_temperature=float(self.choice_temperature),
                    stop_bias=float(self.stop_bias),
                    q_near=float(self.belief.q_near), a_far=float(self.belief.a_far),
                    gamma=self.belief.gamma.cpu().tolist(), memory_retention=float(self.belief.memory_retention),
                    policy_confirmation_weight=float(self.policy_confirmation_weight),
                    path_confirmation_weight=float(self.path_confirmation_weight))
        if self.use_acceptance:
            result.update(acceptance_weight=float(self.acceptance_weight),
                          reward_smoothing=float(self.reward_smoothing),
                          reward_threshold=self.reward_threshold.cpu().tolist())
        return result
