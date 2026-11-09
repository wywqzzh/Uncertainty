"""Exact path confidence and a shared confidence-based STOP/choice readout."""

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


class PathConfidence(PathRewardDistribution):
    """P(path is among the best), retaining shared nodes and reward ties.

    The fixed task has values 1..6 and paths of three nodes. Inputs have shape
    (..., 14, 6); outputs follow the supplied TaskGeometry.paths order. Inclusive
    optimality probabilities need not sum to one: several paths can tie.
    """

    def __init__(self, paths):
        super().__init__(paths)
        nodes = self.path_nodes
        values = torch.arange(6)
        first, middle, last = torch.meshgrid(values, values, values, indexing='ij')
        buffers = dict(
            sibling=(nodes[:, 2] - 6) ^ 1,
            other_branch=(nodes[:, 1] - 2) ^ 1,
            opposite_side=1 - nodes[:, 0],
            leaf_index=last.flatten(),
            branch_index=(middle + last).flatten(),
            side_index=(first + middle + last).flatten(),
            leaf_cdf=torch.ones(6, 6, dtype=torch.float64).triu(),
            branch_cdf=torch.ones(11, 11, dtype=torch.float64).triu(),
            side_cdf=torch.ones(16, 16, dtype=torch.float64).triu(),
        )
        for name, value in buffers.items():
            self.register_buffer(name, value)

    @staticmethod
    def _maximum(probabilities, cdf):
        # Disjoint events X=k,Y<=k and Y=k,X<k; ties are counted once.
        # This avoids subtracting nearly equal CDFs in concentrated beliefs.
        left, right = probabilities[..., 0::2, :], probabilities[..., 1::2, :]
        left_below = F.pad(cdf[..., 0::2, :-1], (1, 0))
        return left * cdf[..., 1::2, :] + right * left_below

    def forward(self, beliefs):
        leaves = beliefs[..., 6:, :]
        # Fixed triangular products implement short CDFs deterministically on
        # CUDA, where this project's PyTorch cannot use deterministic cumsum.
        leaf_cdf = leaves @ self.leaf_cdf
        best_leaf = self._maximum(leaves, leaf_cdf)
        branches = self._convolve(beliefs[..., 2:6, :], best_leaf, self.pair_kernel)
        branch_cdf = branches @ self.branch_cdf
        best_branch = self._maximum(branches, branch_cdf)
        sides = self._convolve(beliefs[..., :2, :], best_branch, self.sum_kernel)
        side_cdf = sides @ self.side_cdf

        # Conditional on a path's three values, these competitor subtrees are
        # disjoint. Multiplication is valid here, but not between whole paths.
        sibling = leaf_cdf[..., self.sibling, :][..., self.leaf_index]
        other = branch_cdf[..., self.other_branch, :][..., self.branch_index]
        opposite = side_cdf[..., self.opposite_side, :][..., self.side_index]
        own = beliefs[..., self.path_nodes, :]
        joint = (own[..., 0, :, None, None]
                 * own[..., 1, None, :, None]
                 * own[..., 2, None, None, :]).flatten(-3)
        return (joint * sibling * other * opposite).sum(-1).clamp(0., 1.)


class PathConfidenceModel(CategoricalModel):
    """Unchanged belief/fixation; STOP and choice share exact path confidence.

    Z=q has no additive noise. Two learned positive temperatures control smooth
    thresholding and conditional choice, without sampling during optimization.
    """

    def __init__(self, belief, paths, *, threshold=.8, stop_temperature=.1,
                 choice_temperature=.1, gamma_lambda=.01):
        nn.Module.__init__(self)
        if not torch.equal(belief.value_levels.cpu(), torch.arange(1, 7, dtype=torch.float64)):
            raise ValueError('Path confidence requires the task value levels 1..6.')
        self.belief = belief
        self.gamma_lambda = gamma_lambda
        self.fixation_head = nn.Linear(43, 14, dtype=torch.float64)
        self.path_confidence = PathConfidence(paths)
        self.raw_threshold = nn.Parameter(torch.tensor(threshold, dtype=torch.float64).logit())
        self.raw_stop_temperature = nn.Parameter(torch.tensor(stop_temperature, dtype=torch.float64).expm1().log())
        self.raw_choice_temperature = nn.Parameter(torch.tensor(choice_temperature, dtype=torch.float64).expm1().log())

    @property
    def threshold(self):
        return self.raw_threshold.sigmoid()

    @property
    def stop_temperature(self):
        return F.softplus(self.raw_stop_temperature)

    @property
    def choice_temperature(self):
        return F.softplus(self.raw_choice_temperature)

    def confidence_logits(self, confidence):
        stop_score = (confidence.amax(-1) - self.threshold) / self.stop_temperature
        stop = torch.stack((torch.zeros_like(stop_score), stop_score), dim=-1)
        return stop, confidence / self.choice_temperature

    def decision_logits(self, beliefs, previous_fixations):
        """Causal single-state API, also used by the existing closed-loop simulator."""
        features = self.state_features(beliefs, previous_fixations)
        stop, choice = self.confidence_logits(self.path_confidence(beliefs))
        fixation = self.fixation_head(features)
        return (fixation[0], stop, choice) if beliefs.ndim == 2 else (fixation, stop, choice)

    def forward_beliefs(self, beliefs, fixations, lengths):
        features = self.features(beliefs, fixations, lengths)
        steps = torch.arange(beliefs.shape[1], device=beliefs.device)[None, :]
        active = steps <= lengths[:, None]
        fixation_active = steps[:, :-1] < lengths[:, None]
        fixation = self.fixation_head(features[:, :-1]).masked_fill(~fixation_active[..., None], 0.)
        # Never run the path calculation on padded states.
        confidence = beliefs.new_zeros((*beliefs.shape[:2], 8))
        confidence[active] = self.path_confidence(beliefs[active])
        stop, _ = self.confidence_logits(confidence)
        stop = stop.masked_fill(~active[..., None], 0.)
        trial = torch.arange(len(lengths), device=beliefs.device)
        choice = confidence[trial, lengths] / self.choice_temperature
        return fixation, stop, choice, beliefs

    def forward(self, value_indices, fixations, lengths, condition=None):
        args = () if condition is None else (condition,)
        beliefs = self.belief(value_indices, fixations, lengths, *args)
        return self.forward_beliefs(beliefs, fixations, lengths)

    def observation_penalty(self):
        return self.gamma_lambda * self.belief.gamma.mean()

    @torch.no_grad()
    def parameters_summary(self):
        result = dict(threshold=float(self.threshold), stop_temperature=float(self.stop_temperature),
                      choice_temperature=float(self.choice_temperature), q_near=float(self.belief.q_near),
                      a_far=float(self.belief.a_far), gamma=self.belief.gamma.cpu().tolist())
        retention = getattr(self.belief, 'memory_retention', None)
        if retention is not None:
            result['memory_retention'] = float(retention)
        return result
