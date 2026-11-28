import unittest
import numpy as np
from scipy.special import ndtr
import torch
from gaussian_decision.belief import Belief, GaussianBelief
from gaussian_decision.model import GaussianDecision, VARIANTS
from gaussian_decision.paths import GaussianPaths
from gaussian_decision.posterior import WinnerProbability, inverse_log_cdf
from gaussian_decision.loss import objective
from gaussian_decision.simulation import simulate
from gaussian_decision.task import PATHS, PRIOR_VARIANCE, geometry

torch.set_num_threads(1)


class CoreTests(unittest.TestCase):
    def batch(self):
        return (torch.linspace(-1., 1., 42, dtype=torch.float64).reshape(3, 14),
                torch.tensor([[1, 3, 7], [2, 6, -1], [-1, -1, -1]]),
                torch.tensor([3, 2, 0]), torch.tensor([0, 1, 2]))

    def test_prior_and_geometry(self):
        x = (np.arange(1, 7)-3.5)/2.5
        self.assertAlmostEqual(x.var(), PRIOR_VARIANCE)
        xy, d = geometry()
        self.assertEqual(xy[7, 0], xy[10, 0])
        np.testing.assert_allclose(d, d.T)
        self.assertEqual(len(np.unique(PATHS[:, -1])), 8)

    def test_forgetting_moments(self):
        model = GaussianBelief(1)
        state = Belief(torch.tensor([.8], dtype=torch.float64), torch.tensor([.1], dtype=torch.float64))
        after = model.forget(state)
        r = float(model.retention)
        self.assertAlmostEqual(float(after.mean), r*.8)
        self.assertAlmostEqual(float(after.variance), r*(.1+.8**2)+(1-r)*PRIOR_VARIANCE-(r*.8)**2)

    def test_observation_average_by_quadrature(self):
        nodes, weights = np.polynomial.hermite.hermgauss(40)
        old_m, old_p, x, precision = -.2, .3, .8, 2.7
        state = Belief(torch.tensor([old_m]), torch.tensor([old_p]))
        state = Belief(state.mean.double(), state.variance.double())
        after = GaussianBelief.observe(state, torch.tensor([x], dtype=torch.float64), precision)
        k = float(state.variance)*precision/(1+float(state.variance)*precision)
        y = x+np.sqrt(2/precision)*nodes
        post_m = float(state.mean)+k*(y-float(state.mean))
        expected_mean = (weights*post_m).sum()/np.sqrt(np.pi)
        expected_var = (1-k)*float(state.variance)+(weights*(post_m-expected_mean)**2).sum()/np.sqrt(np.pi)
        self.assertAlmostEqual(float(after.mean), expected_mean)
        self.assertAlmostEqual(float(after.variance), expected_var)
        zero = GaussianBelief.observe(state, torch.ones(1), 0.)
        torch.testing.assert_close(zero.mean, state.mean, rtol=0, atol=0)
        torch.testing.assert_close(zero.variance, state.variance, rtol=0, atol=0)

    def test_path_covariance(self):
        paths = GaussianPaths()
        s = Belief(torch.zeros(2, 14, dtype=torch.float64), torch.full((2, 14), .45, dtype=torch.float64))
        m, p = paths.moments(s)
        cov = paths.covariance(s.variance)
        torch.testing.assert_close(cov.diagonal(dim1=-2, dim2=-1), p)
        self.assertAlmostEqual(float(cov[0, 0, 1]), .1)
        self.assertAlmostEqual(float(cov[0, 0, 4]), 0.)

    def test_tail_inverse(self):
        logp = torch.tensor([-1e-6, -1., -30., -100., -1000., -10000.], dtype=torch.float64, requires_grad=True)
        z = inverse_log_cdf(logp)
        torch.testing.assert_close(torch.special.log_ndtr(z), logp, rtol=1e-10, atol=1e-9)
        z.sum().backward()
        self.assertTrue(torch.isfinite(logp.grad).all())

    def test_winner_symmetry_and_two_option_limit(self):
        w = WinnerProbability(1024)
        paths = GaussianPaths()
        s = Belief(torch.zeros(1, 14, dtype=torch.float64), torch.full((1, 14), .3, dtype=torch.float64))
        m, _ = paths.moments(s)
        q, mass = w(m, paths.covariance(s.variance))
        torch.testing.assert_close(q.exp(), torch.full_like(q, 1/8), rtol=0, atol=3e-4)
        means = torch.tensor([[.4, -.1, -20, -20, -20, -20, -20, -20]], dtype=torch.float64)
        cov = torch.eye(8, dtype=torch.float64)[None]*.2
        cov[:, 0, 1] = cov[:, 1, 0] = .1
        q, _ = w(means, cov)
        self.assertAlmostEqual(float(q.exp()[0, 0]), ndtr(.5/np.sqrt(.2)), delta=3e-4)

    def test_shapes_masks_gradients_and_roundtrip(self):
        v, f, n, c = self.batch()
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                torch.manual_seed(4)
                model = GaussianDecision(variant, 1, 64)
                p = model(v, f, n, 0)
                self.assertEqual(p.fixation_logits.shape, (3, 3, 14))
                self.assertEqual(p.stop_logits.shape, (3, 4, 2))
                self.assertEqual(p.belief.mean.shape, (3, 4, 14))
                loss = objective(p, f, n, c, 2.)
                changed = f.clone(); changed[torch.arange(3)[None] >= n[:, None]] = 14
                p2 = model(v, changed, n, 0)
                torch.testing.assert_close(objective(p2, changed, n, c, 2.), loss, atol=0, rtol=0)
                loss.backward()
                for name, param in model.named_parameters():
                    self.assertIsNotNone(param.grad, name)
                    self.assertTrue(torch.isfinite(param.grad).all(), name)
                copy = GaussianDecision(variant, 1, 64)
                copy.load_state_dict(model.state_dict())
                p3 = copy(v, f, n, 0)
                torch.testing.assert_close(p3.choice_log_probs, p.choice_log_probs, rtol=0, atol=0)

    def test_loss_manual_and_zero(self):
        v, f, n, c = self.batch()
        model = GaussianDecision('path_mean_sd', 1)
        p = model(v, f, n, 0)
        expected = v.new_zeros(())
        for i, length in enumerate(n):
            for t in range(int(length)):
                expected -= p.fixation_logits[i, t].log_softmax(-1)[f[i,t]-1]/6.
                expected -= p.stop_logits[i,t].log_softmax(-1)[0]/3.
            expected -= (p.stop_logits[i,length].log_softmax(-1)[1]+p.choice_log_probs[i,c[i]])/3.
        torch.testing.assert_close(objective(p, f, n, c, 2.), expected)
        zero = model(v, f[:, :0], torch.zeros_like(n), 0)
        self.assertTrue(torch.isfinite(objective(zero, f[:, :0], torch.zeros_like(n), c, 2.)))

    def test_causality_step_and_simulation(self):
        v, f, n, c = self.batch()
        for variant in VARIANTS:
            model = GaussianDecision(variant, 1, 64)
            p = model(v, f, n, 0)
            alter = f.clone(); alter[0,2] = 14
            p2 = model(v, alter, n, 0)
            torch.testing.assert_close(p.fixation_logits[:, :2], p2.fixation_logits[:, :2], rtol=0, atol=0)
            kernels = model.belief.observation(0)
            s = model.belief.initial(v, kernels)
            f0, h0, _, _ = model.decision(s, torch.zeros(3, dtype=torch.long))
            torch.testing.assert_close(f0[:2], p.fixation_logits[:2,0])
            torch.testing.assert_close(h0, p.stop_logits[:,0])
            a = simulate(model, v, 0, seed=8, max_fixations=4)
            b = simulate(model, v, 0, seed=8, max_fixations=4)
            np.testing.assert_array_equal(a['fixations'], b['fixations'])
            replay = model(v, torch.as_tensor(a['fixations']), torch.as_tensor(a['lengths']), 0)
            index = np.arange(3)
            np.testing.assert_allclose(replay.belief.mean.detach().numpy()[index, a['lengths']], a['mean'], atol=1e-15)
            with torch.no_grad():
                model.stop_bias.fill_(-100.)
            capped = simulate(model, v, 0, max_fixations=0, deterministic=True)
            self.assertTrue(capped['truncated'].all())
            self.assertTrue((capped['choices'] >= 0).all())


if __name__ == '__main__':
    unittest.main()
