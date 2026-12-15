"""Numerical checks for the frozen STOP screen."""

import unittest

import torch

from scripts.descriptive.paired_updates.static_stop import NAMES, objective, stop_logp


class StaticStopTest(unittest.TestCase):
    def test_sets(self):
        self.assertEqual(len(set(NAMES)), 64)
        self.assertEqual(sum('N3' in k for k in NAMES), 32)

    def test_marginal_and_gradient(self):
        rng = torch.Generator().manual_seed(14)
        lengths = torch.tensor([0, 1, 4])
        for k in (1, 8):
            x = torch.randn(3, 5, k, 8, generator=rng, dtype=torch.double)
            fix = torch.rand(3, 5, k, generator=rng, dtype=torch.double).log()
            theta = torch.randn(8, 1, generator=rng, dtype=torch.double, requires_grad=True)
            lc, ls = stop_logp(x, fix, theta)
            direct = 0.0
            for i, n in enumerate(lengths):
                weights = x.new_ones(k) / k
                for t in range(n + 1):
                    h = (x[i, t] @ theta[:, 0]).sigmoid()
                    p = weights @ h
                    torch.testing.assert_close(p, ls[i, t, 0].exp())
                    torch.testing.assert_close(1 - p, lc[i, t, 0].exp())
                    if t == n:
                        direct -= 2 * p.log()
                    else:
                        direct -= (1 - p).log()
                        weights = weights * (1 - h) * fix[i, t].exp()
                        weights = weights / weights.sum()
            loss = objective(x, fix, lengths, theta)
            torch.testing.assert_close(direct / 3, loss)
            torch.testing.assert_close(
                torch.autograd.grad(loss, theta)[0], torch.autograd.grad(direct / 3, theta)[0]
            )
            fix[:, 2:] = 0
            torch.testing.assert_close(ls[:, :3], stop_logp(x, fix, theta)[1][:, :3])
