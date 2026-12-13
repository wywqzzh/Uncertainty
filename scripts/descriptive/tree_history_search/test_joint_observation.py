"""A3 observation and gaze features."""

import unittest

import torch

from scripts.descriptive.bayesian_dynamic_decision.common import BELIEF
from uncertainty.bayesian_dynamic_decision.sampled_gaze import SampledGaze, _features, _sampled_states
from uncertainty.task import make_geometry


def example(*, mask=True):
    torch.manual_seed(1234)
    config = dict(
        model=dict(
            belief=dict(BELIEF, memory_retention=0.82),
            joint_contrast=dict(datasets=['a', 'b']),
            sampled_observation='categorical',
            samples_per_look=1,
            fixed_observation={'q_near': 1., 'a_far': 0.} if mask else {'q_near': 1.},
        )
    )
    model = SampledGaze(config, make_geometry(1.0, layout='bhv'))
    model.belief.project_parameters_()
    return model


class SampledGazeTest(unittest.TestCase):
    def setUp(self):
        self.v = torch.arange(42).reshape(3, 14) % 6
        self.f = torch.tensor([[1, 3, 8, 1], [2, 5, -1, -1], [-1, -1, -1, -1]])
        self.n = torch.tensor([4, 2, 0])
        self.u = torch.rand((3, 4, 14, 6), generator=torch.Generator().manual_seed(241), dtype=torch.float64)

    def test_all_outcomes_with_given_true_reward(self):
        model = example()
        obs = model.belief
        p = obs.observation_kernels(0)
        # Choose midpoints of the CDF intervals for reward index 4 at node 5.
        probs = p[0, 4, :, 4]
        u = self.u[:1, :1, :, : len(probs)].clone()
        u[0, 0, 4] = probs.cumsum(0) - probs / 2
        states, _, _, _ = _sampled_states(obs, self.v[:1], self.f[:1, :1], self.n[:1], 0, u, step_scores=False)
        features = _features(obs, states)
        cond = p[0, 4] * obs.prior
        mean, h = obs.statistics(cond / cond.sum(-1, keepdim=True))
        torch.testing.assert_close(features[0, 0, :, 4], (mean - 3.5) / 2.5)
        torch.testing.assert_close(features[0, 0, :, 18], h)

    def test_sequential_observations(self):
        obs = example().belief
        kernel = obs.observation_kernels(1)
        states, prev, scores, mask = _sampled_states(obs, self.v, self.f, self.n, 1, self.u, step_scores=True)
        x = _features(obs, states)
        nodes = torch.arange(14)
        draws = self.u.shape[-1]
        for i, length in enumerate(self.n.tolist()):
            b = obs.prior.expand(14, draws, 6)
            for t in range(self.f.shape[1]):
                if t < length:
                    source = 0 if t == 0 else self.f[i, t - 1]
                    self.assertEqual(prev[i, t], source)
                    p = kernel[source]
                    cdf = p[nodes, :, self.v[i]].cumsum(-1)
                    o = (self.u[i, t, ..., None] >= cdf[:, None, :]).sum(-1)
                    likelihood = p[nodes[:, None], o]
                    score = likelihood[nodes[:, None], torch.arange(draws), self.v[i, :, None]].log().sum(0)
                    torch.testing.assert_close(scores[i, t], score)
                    b = (obs.memory_retention * b + (1 - obs.memory_retention) * obs.prior) * likelihood
                    b = b / b.sum(-1, keepdim=True)
                else:
                    self.assertFalse(mask[i, t])
                    self.assertEqual(scores[i, t].abs().sum().item(), 0.)
                mu, entropy = obs.statistics(b)
                expected = torch.cat(((mu - 3.5) / 2.5, entropy), dim=0).T
                torch.testing.assert_close(x[i, t], expected, atol=1e-12, rtol=0.)

    def test_exact_foveal_observation_and_far_constraints(self):
        for mask in (True, False):
            model = example(mask=mask)
            obs = model.belief
            self.assertFalse(obs.q_near.requires_grad)
            self.assertEqual(obs.a_far.requires_grad, not mask)
            torch.testing.assert_close(obs.foveal_kernel(), obs.identity, atol=0., rtol=0.)
            u = self.u[..., :1].contiguous()
            states, _, _, _ = _sampled_states(obs, self.v, self.f, self.n, 0, u, step_scores=False)
            x = _features(obs, states)
            for t, node in enumerate(self.f[0, :-1], start=1):
                self.assertEqual(x[0, t, 0, node - 1].item(), (self.v[0, node-1].item() - 2.5) / 2.5)
                self.assertEqual(x[0, t, 0, node + 13].item(), 0.)

    def test_readout_matches_explicit_position_encoding(self):
        model = example()
        states, prev, _, _ = _sampled_states(model.belief, self.v, self.f, self.n, 0, self.u, step_scores=False)
        x = _features(model.belief, states)
        pos = torch.nn.functional.one_hot(prev, 15).to(x)
        joined = torch.cat((x, pos.unsqueeze(2).expand(-1, -1, x.size(2), -1)), dim=-1)
        expected = model.fixation_head(joined).log_softmax(-1)
        torch.testing.assert_close(model(states, prev), expected)
