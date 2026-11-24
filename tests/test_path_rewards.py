"""Exact path reward convolution retained by both distribution choice models."""

import unittest
import torch
from torch.nn import functional as F
from uncertainty.task import make_geometry
from uncertainty.bayesian_dynamic_decision.path_rewards import PathRewardDistribution


class PathRewardTests(unittest.TestCase):
    def test_matches_216_value_combinations(self):
        torch.set_num_threads(1)
        torch.manual_seed(1234)
        distribution = PathRewardDistribution(make_geometry(1.).paths)
        logits = torch.randn(2, 3, 14, 6, dtype=torch.float64, requires_grad=True)
        beliefs = logits.softmax(-1)
        own = beliefs[..., distribution.path_nodes, :]
        i, j, k = torch.meshgrid(torch.arange(6), torch.arange(6), torch.arange(6), indexing='ij')
        mass = own[..., 0, i]*own[..., 1, j]*own[..., 2, k]
        expected = mass.flatten(-3) @ F.one_hot((i+j+k).flatten(), 16).double()
        actual = distribution.reward_distributions(beliefs)
        torch.testing.assert_close(actual, expected, atol=2e-15, rtol=2e-14)
        torch.testing.assert_close(actual.sum(-1), torch.ones(2, 3, 8, dtype=torch.float64))
        actual[..., 0].sum().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(float(logits.grad.abs().sum()), 0.)


if __name__ == '__main__':
    unittest.main()
