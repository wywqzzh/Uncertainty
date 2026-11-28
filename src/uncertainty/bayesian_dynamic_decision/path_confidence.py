"""Exact posterior path comparisons on the shared-node binary task tree."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .path_rewards import PathRewardDistribution
from .model import CategoricalModel


class PathComparison(nn.Module):
    """Probability of being optimal, with exact uniform tie allocation.

    The three levels compare disjoint sibling subtrees. Shared node rewards
    cancel within each subtree, so path totals are never assumed independent.
    Four-point Gauss quadrature integrates the tie-count polynomial (degree 7)
    exactly: 1/(k+1) = integral_0^1 x**k dx.
    """

    def __init__(self, paths):
        super().__init__()
        self.rewards = PathRewardDistribution(paths)
        nodes = self.rewards.path_nodes
        if not (
            torch.equal(nodes[::2, 1], nodes[1::2, 1]) and torch.equal(nodes[::4, 0], nodes[3::4, 0])
        ):
            raise ValueError("Paths must follow the task binary-tree order.")
        abscissa, weights = np.polynomial.legendre.leggauss(4)
        # Last point has x=1 and supplies weak-optimal probabilities, not the integral.
        self.register_buffer("tie_x", torch.tensor(np.r_[(abscissa + 1) / 2, 1.0], dtype=torch.float64))
        self.register_buffer("tie_weights", torch.tensor(weights / 2, dtype=torch.float64))
        self.register_buffer("sibling", torch.arange(8) ^ 1)
        self.register_buffer("cousin", torch.arange(8) // 2 ^ 1)
        self.register_buffer("opposite", torch.arange(8) // 4 ^ 1)
        for size in (6, 11, 16):
            self.register_buffer(f"below_{size}", torch.ones(size, size, dtype=torch.float64).triu(1))

    def below(self, pmf):
        return pmf @ getattr(self, f"below_{pmf.shape[-1]}")

    @staticmethod
    def combine(left, right, left_below, right_below):
        """Weighted tie mass for the maximum of two independent subtrees."""
        return left * right_below + right * left_below + left * right

    def convolve(self, node, weighted, kernel):
        return self.rewards._convolve(node.unsqueeze(-2), weighted, kernel)

    def forward(self, beliefs):
        own = beliefs[..., self.rewards.path_nodes, :]
        leaves = own[..., 2, :]
        leaf_below = self.below(leaves)
        leaf_ties = leaves.unsqueeze(-2) * self.tie_x[:, None]

        pair_ties = self.combine(
            leaf_ties[..., ::2, :, :],
            leaf_ties[..., 1::2, :, :],
            leaf_below[..., ::2, None, :],
            leaf_below[..., 1::2, None, :],
        )
        branch_ties = self.convolve(own[..., ::2, 1, :], pair_ties, self.rewards.pair_kernel)
        branch_below = self.below(branch_ties[..., -1, :])
        half_ties = self.combine(
            branch_ties[..., ::2, :, :],
            branch_ties[..., 1::2, :, :],
            branch_below[..., ::2, None, :],
            branch_below[..., 1::2, None, :],
        )
        tree_ties = self.convolve(own[..., ::4, 0, :], half_ties, self.rewards.sum_kernel)
        tree_below = self.below(tree_ties[..., -1, :])

        winning = leaves.unsqueeze(-2) * (
            leaf_below[..., self.sibling, None, :] + leaf_ties[..., self.sibling, :, :]
        )
        winning = self.convolve(own[..., 1, :], winning, self.rewards.pair_kernel)
        winning = winning * (
            branch_below[..., self.cousin, None, :] + branch_ties[..., self.cousin, :, :]
        )
        winning = self.convolve(own[..., 0, :], winning, self.rewards.sum_kernel)
        winning = winning * (
            tree_below[..., self.opposite, None, :] + tree_ties[..., self.opposite, :, :]
        )
        totals = winning.sum(-1)
        probability = totals[..., :4] @ self.tie_weights
        weak_probability = totals[..., -1]
        maximum_pmf = self.combine(
            tree_ties[..., 0, -1, :],
            tree_ties[..., 1, -1, :],
            tree_below[..., 0, :],
            tree_below[..., 1, :],
        )
        return probability, weak_probability, maximum_pmf


class PosteriorConfirmationModel(CategoricalModel):
    """Original-belief posterior choices with confidence and two certainty STOP terms."""

    def __init__(self, belief, paths, *, stop_bias=-1., confidence_weight=.1,
                 gamma_lambda=.01, policy_confirmation_weight=1., path_confirmation_weight=1.,
                 include_confidence=True):
        nn.Module.__init__(self)
        self.belief = belief
        self.gamma_lambda = gamma_lambda
        self.mechanism = "posterior_confirmation"
        self.fixation_head = nn.Linear(43, 14, dtype=torch.float64)
        self.comparison = PathComparison(paths)
        self.stop_bias = nn.Parameter(torch.tensor(stop_bias, dtype=torch.float64))
        self.register_parameter('raw_confidence_weight', nn.Parameter(
            torch.tensor(confidence_weight, dtype=torch.float64).expm1().log()) if include_confidence else None)
        self.log_policy_confirmation_weight = nn.Parameter(
            torch.tensor(policy_confirmation_weight, dtype=torch.float64).log())
        self.log_path_confirmation_weight = nn.Parameter(
            torch.tensor(path_confirmation_weight, dtype=torch.float64).log())

    @property
    def path_rewards(self):
        return self.comparison.rewards

    @property
    def confidence_weight(self):
        if self.raw_confidence_weight is None:
            return self.stop_bias.new_zeros(())
        return F.softplus(self.raw_confidence_weight)

    @property
    def policy_confirmation_weight(self):
        return self.log_policy_confirmation_weight.exp()

    @property
    def path_confirmation_weight(self):
        return self.log_path_confirmation_weight.exp()

    def decision_values(self, beliefs, fixation_logits, condition=None):
        probability, _, _ = self.comparison(beliefs)
        # log(q) preserves pi=q through the existing logits-based CE/simulation API.
        choice = probability.clamp_min(torch.finfo(probability.dtype).tiny).log()
        if self.raw_confidence_weight is None:
            confidence = probability.new_zeros(probability.shape[:-1])
        else:
            largest = probability.amax(-1).clamp(1e-12, 1 - 1e-12)
            confidence = self.confidence_weight * torch.logit(largest)
        _, node_entropy = self.belief.statistics(beliefs)
        policy_certainty = (fixation_logits.softmax(-1) * (1. - node_entropy)).sum(-1)
        rewards = self.path_rewards.reward_distributions(beliefs)
        path_entropy = -(rewards * rewards.clamp_min(torch.finfo(rewards.dtype).tiny).log()).sum(-1)
        path_certainty = 1. - path_entropy.amin(-1) / math.log(16.)
        policy_term = self.policy_confirmation_weight * (policy_certainty - .5)
        path_term = self.path_confirmation_weight * (path_certainty - .5)
        return dict(
            fixation_logits=fixation_logits, choice_logits=choice, choice_probability=probability,
            stop_score=self.stop_bias + confidence + policy_term + path_term,
            components=dict(**({'confidence': confidence} if self.raw_confidence_weight is not None else {}),
                            policy_node=policy_term, path_max=path_term),
            policy_certainty=policy_certainty, path_certainty=path_certainty,
        )

    @torch.no_grad()
    def parameters_summary(self):
        return dict(
            q_near=float(self.belief.q_near), a_far=float(self.belief.a_far),
            gamma=self.belief.gamma.cpu().tolist(),
            memory_retention=float(self.belief.memory_retention),
            stop_bias=float(self.stop_bias), confidence_weight=float(self.confidence_weight),
            policy_confirmation_weight=float(self.policy_confirmation_weight),
            path_confirmation_weight=float(self.path_confirmation_weight),
        )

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
