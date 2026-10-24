"""Probability, gradient and sampling checks for the shared absorbing diffusion kernel."""

import unittest
import torch

from uncertainty.bayesian_dynamic_decision.race import FirstPassageRace
from uncertainty.bayesian_dynamic_decision.race_simulation import diffusion_interval


class DenseRace(FirstPassageRace):
    """Direct killed-kernel integration used as a numerical reference."""

    def propagate(self, mass, drift):
        kernel = self.transition(drift)
        survival = self.survival(self.grid, drift[..., None], drift.new_tensor(1.))
        kernel = kernel * (survival / kernel.sum(-1).clamp_min(1e-300))[..., None]
        updated = torch.matmul(mass.unsqueeze(-2), kernel).squeeze(-2)
        return updated / updated.sum(-1, keepdim=True).clamp_min(1e-300)


class FirstPassageTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1234)
        self.solver = FirstPassageRace()

    def test_factorized_propagation_matches_dense_values_and_gradients(self):
        for size, extent, limit in ((33, 12., 8.), (129, 40., 8.), (257, 80., 4.),
                                    (129, 40., 16.)):
            fast = FirstPassageRace(grid_size=size, max_distance=extent)
            dense = DenseRace(grid_size=size, max_distance=extent)
            mass = torch.rand(2, 8, size, dtype=torch.float64)
            mass = (mass / mass.sum(-1, keepdim=True)).requires_grad_()
            drift = torch.linspace(-limit, limit, 16, dtype=torch.float64).reshape(2, 8).requires_grad_()
            expected, actual = dense.propagate(mass, drift), fast.propagate(mass, drift)
            torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-10)
            a = torch.autograd.grad((expected * dense.grid).sum(), (mass, drift))
            b = torch.autograd.grad((actual * fast.grid).sum(), (mass, drift))
            for first, second in zip(a, b):
                torch.testing.assert_close(first, second, atol=1e-10, rtol=1e-9)

    def test_constant_drift_first_passage_matches_analytic_survival(self):
        solver = self.solver
        drift = torch.tensor([[.5] * 8, [-.3] * 8, [0.] * 8], dtype=torch.float64)
        boundary = torch.tensor(4., dtype=torch.float64)
        mass, stop, choice = solver.start(drift, boundary)
        log_survival = stop[:, 0]
        for t in range(1, 21):
            expected = solver.survival(boundary, drift[:, 0], torch.tensor(float(t))) ** 8
            torch.testing.assert_close(log_survival.exp(), expected, atol=.0001, rtol=0.)
            torch.testing.assert_close(choice.exp(), torch.full_like(choice, 1 / 8), atol=1e-13, rtol=0.)
            torch.testing.assert_close(stop.exp().sum(-1), torch.ones(3, dtype=torch.float64))
            mass, stop, choice = solver.step(mass, drift)
            log_survival = log_survival + stop[:, 0]

    def test_competing_winner_integral_converges_and_prefers_higher_drift(self):
        drift = torch.linspace(-.2, 1., 8, dtype=torch.float64)[None]
        boundary = torch.tensor(3., dtype=torch.float64)
        coarse = FirstPassageRace(quadrature_order=24)
        fine = FirstPassageRace(grid_size=257, quadrature_order=64)
        a, sa, ca = coarse.start(drift, boundary)
        b, sb, cb = fine.start(drift, boundary)
        for _ in range(10):
            torch.testing.assert_close(sa.exp(), sb.exp(), atol=.003, rtol=0.)
            torch.testing.assert_close(ca.exp(), cb.exp(), atol=.003, rtol=0.)
            self.assertEqual(int(ca.argmax(-1)), 7)
            a, sa, ca = coarse.step(a, drift)
            b, sb, cb = fine.step(b, drift)

    def test_survival_gradient_and_boundary_gradient(self):
        solver = FirstPassageRace(grid_size=33, max_distance=12., quadrature_order=16)
        drift = torch.linspace(-.1, .5, 8, dtype=torch.float64)[None].requires_grad_()
        boundary = torch.tensor(3., dtype=torch.float64, requires_grad=True)
        def output(v, b):
            mass, stop, choice = solver.start(v, b)
            mass, next_stop, next_choice = solver.step(mass, v)
            return torch.cat((stop.flatten(), choice.flatten(), next_stop.flatten(), next_choice.flatten()))
        self.assertTrue(torch.autograd.gradcheck(output, (drift, boundary), atol=1e-5, rtol=1e-4))

    def test_sampled_first_winner_agrees_with_integrated_probability(self):
        solver = self.solver
        drift = torch.linspace(-.2, 1., 8, dtype=torch.float64)[None]
        boundary = torch.tensor(2., dtype=torch.float64)
        _, stop, choice = solver.start(drift, boundary)
        n = 20000
        _, hit, winner, duration = diffusion_interval(
            solver, boundary.expand(n, 8), drift.expand(n, 8), torch.Generator().manual_seed(4))
        self.assertLess(abs(float(hit.double().mean() - stop.exp()[0, 1])), .015)
        counts = torch.bincount(winner[hit], minlength=8).double() / n
        torch.testing.assert_close(counts, stop.exp()[0, 1] * choice.exp()[0], atol=.008, rtol=0.)
        self.assertTrue(torch.all(duration[hit] < 1.))


if __name__ == '__main__':
    unittest.main()
