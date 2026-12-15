"""Independent checks of Bayes updates, marginal likelihood and conditional prediction."""

import unittest
from itertools import product
from unittest.mock import patch

import torch
from torch.nn import functional as F

from uncertainty.data.tensors import TrialTensors
from uncertainty.experiments.paired import initialize
from uncertainty.experiments.registry import GROUPS, METHODS
from uncertainty.training.likelihood import predictions, trajectory_loss


class PairedTests(unittest.TestCase):
    def setUp(self):
        # Numerical tests need neither fitted checkpoints nor the processed animal data.
        splits = patch(
            'uncertainty.experiments.paired.frozen_split', return_value={'train': [1, 2], 'validation': [3]}
        )
        splits.start()
        self.addCleanup(splits.stop)
        self.d = TrialTensors(
            torch.arange(42).reshape(3, 14) % 6,
            torch.tensor([[1, 3, 7], [2, -1, -1], [-1, -1, -1]]),
            torch.tensor([3, 1, 0]),
            torch.tensor([1, 6, 0]),
        )
        self.u = torch.rand(3, 4, 14, 8, dtype=torch.double, generator=torch.Generator().manual_seed(52))

    def test_initialization(self):
        for monkey in ('xixi', 'yaya'):
            for group in GROUPS:
                a, b = [initialize(monkey, group, m) for m in METHODS]
                self.assertEqual(a[1]['split'], b[1]['split'])
                self.assertEqual(a[1]['parameter_count'], 620 if group == 'low' else 610)
                self.assertIsNone(a[0].gaze.bias)
                torch.testing.assert_close(a[0].state_dict(), b[0].state_dict(), atol=0, rtol=0)

    def test_expected_choices(self):
        d = self.d
        for scope in ('path', 'depth', 'node'):
            a, b = [initialize('xixi', 'low', m, choice=scope, unit_weights=True) for m in METHODS]
            expected = b[0]
            torch.testing.assert_close(a[0].state_dict(), expected.state_dict(), rtol=0, atol=0)
            self.assertEqual(a[1]['split'], b[1]['split'])
            self.assertEqual(expected.terminal_weight, 1)
            outputs = expected.predict(d.value_indices, d.fixations, d.lengths, None, 0)
            torch.testing.assert_close(
                outputs, expected.predict(d.value_indices, d.fixations, d.lengths, self.u, 0)
            )
            states = expected.belief(d.value_indices, d.fixations, d.lengths, 0)
            idx = torch.arange(len(d.lengths))
            _, _, lp = expected.readout(states[idx, d.lengths, None], torch.tensor([7, 2, 0]), d.lengths, 0)
            torch.testing.assert_close(outputs[1], lp[:, 0])

    def test_bayes_recursion(self):
        d = self.d
        mask = torch.arange(4)[None] <= d.lengths[:, None]
        prev = F.pad(d.fixations, (1, 0)).clamp_min(0)
        for method in METHODS:
            m, _ = initialize('xixi', 'low', method)
            states, prior = m.states(d.value_indices, prev, mask, self.u, 1)
            if method == 'expected':
                ref = m.belief(d.value_indices, d.fixations, d.lengths, 1)
                torch.testing.assert_close(states[:, :, 0], ref)
                for x in [m.belief.memory_retention, m.belief.log_gamma]:
                    a, b = [
                        torch.autograd.grad(v.square().sum(), x, retain_graph=True)[0]
                        for v in (states, ref)
                    ]
                    torch.testing.assert_close(a, b)
            else:
                r = m.belief.memory_retention
                Q = m.belief.observation_kernels(1)
                for i, n in enumerate(d.lengths.tolist()):
                    b = m.belief.prior.expand(14, 6)
                    lp = 0.0
                    for t in range(n + 1):
                        q = Q[prev[i, t]]
                        p = q[torch.arange(14), :, d.value_indices[i]]
                        o = (p.cumsum(-1) <= self.u[i, t, :, 0, None]).sum(-1)
                        lp = lp + p[torch.arange(14), o].log().sum()
                        b = (r * b + (1 - r) / 6) * q[torch.arange(14), o]
                        b = b / b.sum(-1, keepdim=True)
                        torch.testing.assert_close(states[i, t, 0], b)
                    torch.testing.assert_close(lp, prior[i, 0])
            torch.testing.assert_close(states.sum(-1), torch.ones_like(states[..., 0]))
            torch.testing.assert_close(states[:, -1], states[torch.arange(3), d.lengths])

    def test_sampled_node_readouts(self):
        d = self.d
        base, rec = initialize('xixi', 'low', 'sampled')
        original = base.per_history(d.value_indices, d.fixations, d.lengths, self.u, 0)
        for scope, width in [('depth', 3), ('node', 14)]:
            model, run = initialize('xixi', 'low', 'sampled', choice=scope)
            self.assertEqual(run['split'], rec['split'])
            self.assertEqual(run['parameter_count'], 618 + 2 * width)
            actual = model.per_history(d.value_indices, d.fixations, d.lengths, self.u, 0)
            for index in (0, 1, 2, 4):
                torch.testing.assert_close(actual[index], original[index], rtol=0, atol=0)
            if scope == 'depth':
                start = actual[3]
            else:
                torch.testing.assert_close(start, actual[3])
            with torch.no_grad():
                model.log_choice.copy_(torch.linspace(-1, 1, 2 * width).view(2, width))
            b = (
                self.u.new_empty(3, 8, 14, 6)
                .normal_(generator=torch.Generator().manual_seed(6))
                .softmax(-1)
            )
            _, _, lp = model.readout(b, torch.tensor([0, 7, 10]), d.lengths, 0)
            mu, h = model.belief.statistics(b)
            a, p = model.log_choice.exp()
            scores = []
            for path in model.path.path_nodes:
                score = 0
                for level, node in enumerate(path):
                    idx = level if scope == 'depth' else node
                    score = score + a[idx] * (mu[..., node] - 3.5) / 2.5 - p[idx] * h[..., node]
                scores.append(score)
            torch.testing.assert_close(lp, torch.stack(scores, -1).log_softmax(-1))
            loss = model(d, self.u, 0, 3.0, 7)
            loss.backward()
            self.assertTrue(torch.isfinite(model.log_choice.grad).all())
            self.assertTrue((model.log_choice.grad.abs() > 0).all())
            restored, _ = initialize('xixi', 'low', 'sampled', choice=scope)
            restored.load_state_dict(model.state_dict())
            torch.testing.assert_close(loss, restored(d, self.u, 0, 3.0, 7))

    def test_loss(self):
        d = self.d
        for method in METHODS:
            for weight in (1, 2):
                with self.subTest(method=method, weight=weight):
                    self.check_loss(d, method, weight)

    def check_loss(self, d, method, weight):
        m, _ = initialize('xixi', 'c1', method, unit_weights=weight == 1)
        g, o, s, c, z = m.per_history(d.value_indices, d.fixations, d.lengths, self.u, 0)
        fx, ch, _, stop = predictions(g, o, s, c, d.lengths)
        total = 0.0
        for i, n in enumerate(d.lengths.tolist()):
            w = torch.ones_like(c[i, :, 0]) / c.shape[1]
            for t in range(n + 1):
                p = w @ s[i, t].exp()
                torch.testing.assert_close(p, stop[i, t].exp())
                if t == n:
                    w = w * s[i, t, :, 1].exp() / p[1]
                    torch.testing.assert_close(w @ c[i].exp(), ch[i].exp())
                    total -= weight * (p[1].log() + ch[i, d.choices[i]])
                else:
                    w = w * s[i, t, :, 0].exp() / p[0]
                    torch.testing.assert_close(w @ g[i, t].exp(), fx[i, t].exp())
                    total -= p[0].log() + fx[i, t, d.fixations[i, t] - 1] / 3.0
                    w = w * o[i, t].exp()
                    w = w / w.sum()
        loss = m(d, self.u, 0, 3.0, 7)
        torch.testing.assert_close(loss, total / 3)
        loss.backward()
        self.assertTrue(all(p.grad.isfinite().all() and p.grad.abs().sum() > 0 for p in m.parameters()))
        empty = d.select(slice(2, 3))
        empty.fixations = empty.fixations[:, :0]
        self.assertTrue(m(empty, self.u[2:, :1], 0, 3.0, 1).isfinite())

    def test_sampler_gradient_against_exact_two_draw_sum(self):
        for weight in (1, 2):
            with self.subTest(weight=weight):
                self.check_draw_gradient(weight)

    def check_draw_gradient(self, weight):
        # A zero-fixation trial has only the STOP and choice factors.

        theta = torch.tensor(0.3, dtype=torch.double, requires_grad=True)
        probs = torch.stack((theta.sigmoid(), (-theta).sigmoid()))
        expected = 0.0
        manual = 0.0
        for pair in product(range(2), repeat=2):
            ix = torch.tensor(pair)
            draw = probs[ix].log()[None]
            h = torch.tensor([0.1, 0.7], dtype=torch.double)[ix]
            c = torch.tensor([0.8, 0.5], dtype=torch.double)[ix]
            stop = torch.stack((1 - h, h), -1).log()[None, None]
            choice = torch.stack((c, 1 - c), -1).log()[None]
            loss = trajectory_loss(
                h.new_empty(1, 0, 2), stop, choice, torch.tensor([0]), torch.tensor([0]), draw, 3.0, weight
            )
            expected = expected + probs[ix].prod().detach() * loss
            manual = manual - probs[ix].prod() * weight * (h * c).mean().log()
        torch.testing.assert_close(
            torch.autograd.grad(expected, theta, retain_graph=True)[0],
            torch.autograd.grad(manual, theta)[0],
        )

    @unittest.skipUnless(torch.cuda.is_available(), 'Requires CUDA and Triton')
    def test_fused_updates(self):
        from copy import deepcopy

        d = self.d
        data = TrialTensors(*(v.cuda() for v in (d.value_indices, d.fixations, d.lengths, d.choices)))
        for method, scope in product(METHODS, ('path', 'depth', 'node')):
            reference, _ = initialize('xixi', 'low', method, choice=scope, unit_weights=True)
            reference.cuda()
            fast = deepcopy(reference)
            fast.fast_cuda = True
            for model in (reference, fast):
                optim = torch.optim.Adam(model.parameters(), lr=0.001)
                for step in range(3):
                    optim.zero_grad(set_to_none=True)
                    u = self.u.roll(step, -1).cuda() if method == 'sampled' else None
                    loss = model(data, u, 1, 3.0, 8)
                    loss.backward()
                    optim.step()
                    model.project()
                if model is reference:
                    expected = loss.detach()
            torch.testing.assert_close(loss, expected, rtol=1e-10, atol=1e-11)
            for a, b in zip(reference.parameters(), fast.parameters()):
                torch.testing.assert_close(a.grad, b.grad, rtol=1e-10, atol=1e-11)
                torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-11)
            for k in (8, 64):
                results = []
                for model in (reference, fast):
                    results.append(
                        model.predict(
                            data.value_indices,
                            data.fixations,
                            data.lengths,
                            self.u.cuda().repeat(1, 1, 1, k // 8),
                            1,
                        )
                    )
                torch.testing.assert_close(*results, rtol=1e-10, atol=1e-11)

    def test_simulation_and_padding(self):
        from uncertainty.simulation.paired import simulate

        for method in METHODS:
            m, _ = initialize('xixi', 'no_mask', method)
            vals = self.d.value_indices.repeat(12, 1)
            first = simulate(m, vals, 0, 45, cap=4)
            torch.testing.assert_close(first, simulate(m, vals, 0, 45, cap=4))
            self.assertTrue((first['truncated'] == (first['choice'] == -1)).all())
            self.assertTrue((first['lengths'] == (first['fixations'] > 0).sum(-1)).all())
            with torch.no_grad():
                m.stop_bias.fill_(100)
                self.assertTrue((simulate(m, vals, 0, 123, cap=0)['choice'] >= 0).all())
                m.stop_bias.fill_(-100)
                self.assertTrue(simulate(m, vals, 0, 123, cap=0)['truncated'].all())

    def test_prefix_predictions_no_future(self):
        for method in METHODS:
            m, _ = initialize('yaya', 'c1', method)
            d = self.d
            fx, _, _, stop = m.predict(d.value_indices, d.fixations, d.lengths, self.u, 0)
            y = d.fixations.clone()
            y[0, 1:] = torch.tensor([4, 9])
            u = self.u.clone()
            u[:, 2:] = 0.1
            fx2, _, _, stop2 = m.predict(d.value_indices, y, d.lengths, u, 0)
            torch.testing.assert_close(fx[:, :2], fx2[:, :2])
            torch.testing.assert_close(stop[:, :2], stop2[:, :2])
