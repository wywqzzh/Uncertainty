"""Joint STOP and choice from the strongest path reward evidence."""

import torch
from torch import nn
from torch.nn import functional as F

from .model import CategoricalModel
from .path_confidence import PathRewardDistribution


class PathSatisficingModel(CategoricalModel):
    """Unchanged belief/fixation; path log odds drive STOP and choice."""

    def __init__(self, belief, paths, *, reward_threshold=10.5, stop_boundary=1.3862943611198906,
                 stop_temperature=1., choice_temperature=1., reward_smoothing=.5, gamma_lambda=.01):
        nn.Module.__init__(self)
        self.belief = belief
        self.gamma_lambda = gamma_lambda
        self.reward_smoothing = reward_smoothing
        self.fixation_head = nn.Linear(43, 14, dtype=torch.float64)
        self.path_rewards = PathRewardDistribution(paths)
        self.register_buffer('reward_levels', torch.arange(3, 19, dtype=torch.float64))
        initial = torch.tensor((reward_threshold - 3.) / 15., dtype=torch.float64)
        self.raw_reward_threshold = nn.Parameter(initial.logit())
        self.stop_boundary = nn.Parameter(torch.tensor(stop_boundary, dtype=torch.float64))
        self.raw_stop_temperature = nn.Parameter(torch.tensor(stop_temperature, dtype=torch.float64).expm1().log())
        self.raw_choice_temperature = nn.Parameter(torch.tensor(choice_temperature, dtype=torch.float64).expm1().log())

    @property
    def reward_threshold(self):
        return 3. + 15. * self.raw_reward_threshold.sigmoid()

    @property
    def stop_temperature(self):
        return F.softplus(self.raw_stop_temperature)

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

    def readout(self, beliefs):
        evidence = self.path_evidence(beliefs)
        score = (evidence.amax(-1) - self.stop_boundary) / self.stop_temperature
        stop = torch.stack((torch.zeros_like(score), score), -1)
        return stop, evidence / self.choice_temperature

    def decision_logits(self, beliefs, previous_fixations):
        single = beliefs.ndim == 2
        features = self.state_features(beliefs, previous_fixations)
        state = beliefs.unsqueeze(0) if single else beliefs
        stop, choice = self.readout(state)
        fixation = self.fixation_head(features)
        return (fixation[0], stop[0], choice[0]) if single else (fixation, stop, choice)

    def forward_beliefs(self, beliefs, fixations, lengths):
        features = self.features(beliefs, fixations, lengths)
        steps = torch.arange(beliefs.shape[1], device=beliefs.device)[None]
        active = steps <= lengths[:, None]
        fixation_active = steps[:, :-1] < lengths[:, None]
        fixation = self.fixation_head(features[:, :-1]).masked_fill(~fixation_active[..., None], 0.)
        stop = beliefs.new_zeros((*beliefs.shape[:2], 2))
        choices = beliefs.new_zeros((*beliefs.shape[:2], 8))
        stop[active], choices[active] = self.readout(beliefs[active])
        trial = torch.arange(len(lengths), device=beliefs.device)
        return fixation, stop, choices[trial, lengths], beliefs

    def forward(self, value_indices, fixations, lengths, condition=None):
        args = () if condition is None else (condition,)
        beliefs = self.belief(value_indices, fixations, lengths, *args)
        return self.forward_beliefs(beliefs, fixations, lengths)

    def observation_penalty(self):
        return self.gamma_lambda * self.belief.gamma.mean()

    @torch.no_grad()
    def parameters_summary(self):
        result = dict(reward_threshold=float(self.reward_threshold),
            stop_boundary=float(self.stop_boundary), stop_temperature=float(self.stop_temperature),
            choice_temperature=float(self.choice_temperature), q_near=float(self.belief.q_near),
            a_far=float(self.belief.a_far), gamma=self.belief.gamma.cpu().tolist())
        retention = getattr(self.belief, 'memory_retention', None)
        if retention is not None:
            result['memory_retention'] = float(retention)
        return result
