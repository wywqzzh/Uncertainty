"""Independent STOP formula, exclusion of gaze, and restart checks."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from analysis.best_path_stop.fit import best_signals, initialize_best_path
from analysis.value_stop.fit import initialize_value
from uncertainty.data.datasets import TrialTensors
from uncertainty.models.belief import entropy, path_distribution, path_value
from uncertainty.training.checkpoint import resume_progress, save_progress


class BestPathStopTests(unittest.TestCase):
    def setUp(self):
        with patch(
            "uncertainty.training.bayesian.frozen_split",
            return_value={"train": [1, 2], "validation": [3]},
        ):
            args = ("xixi", "low", "expected", 1234)
            self.m, self.rec = initialize_best_path(*args)
            self.ref, record = initialize_value(*args)
        self.assertEqual(self.rec["parameter_count"], record["parameter_count"])
        self.assertNotIn("policy_confirmation_weight", self.m.settings())
        self.d = TrialTensors(
            torch.arange(42).reshape(3, 14) % 6,
            torch.tensor([[1, 3, 1, 2, 5], [2, 6, -1, -1, -1], [-1] * 5]),
            torch.tensor([5, 2, 0]),
            torch.tensor([1, 6, 0]),
        )

    def test_ties_and_separate_most_certain_path(self):
        mu = torch.tensor([[15.0, 15.0, 10.0], [7.0, 9.0, 12.0]], dtype=torch.double)
        h = torch.tensor([[0.4, 0.8, 0.1], [0.1, 0.2, 0.7]], dtype=torch.double)
        v, best_h = best_signals(mu, h)
        torch.testing.assert_close(v, mu.new_tensor([0.6, 0.2]))
        torch.testing.assert_close(best_h, h.new_tensor([0.6, 0.7]))
        with torch.no_grad():
            self.m.value_weight.fill_(2)
            self.m.log_certainty.copy_(mu.new_tensor([[3.0, 4.0]] * 3).log())
        t = torch.tensor([0, 3])
        lp = self.m.stop(mu[:, None], h[:, None], t, 1)
        expected = (
            self.m.stop_bias[1]
            + self.m.count_weight[1] * t.double()
            + 2 * v
            + 3 * (0.5 - best_h)
            + 4 * (0.5 - 0.1)
        )
        torch.testing.assert_close(lp[:, 0, 1] - lp[:, 0, 0], expected)

    def test_formula_and_policy_exclusion(self):
        m = self.m
        b = torch.randn(
            12, 1, 14, 6, generator=torch.Generator().manual_seed(103), dtype=torch.double
        ).softmax(-1)
        t = torch.arange(len(b))
        with torch.no_grad():
            m.value_weight[1] = 1.5
        f, s, c = m.readout(b, t, t, 1)
        a, _, z = self.ref.readout(b, t, t, 1)
        torch.testing.assert_close((a, z), (f, c))
        pmf = path_distribution(b, m.path)
        v, k = (pmf @ m.rewards).max(-1)
        h = entropy(pmf)
        best_h = h.gather(-1, k.unsqueeze(-1)).squeeze(-1)
        eta_b, eta_p = m.log_certainty[1].exp()
        logit = (
            m.stop_bias[1]
            + m.count_weight[1] * t.double()[:, None]
            + 1.5 * path_value(v)
            + eta_p * (0.5 - h.amin(-1))
            + eta_b * (0.5 - best_h)
        )
        torch.testing.assert_close(s[..., 1] - s[..., 0], logit, atol=1e-12, rtol=0)
        s[..., 1].sum().backward()
        self.assertIsNone(m.gaze.weight.grad)
        self.assertTrue((m.log_certainty.grad[1] != 0).all())
        self.assertNotEqual(m.value_weight.grad[1].item(), 0)
        with torch.no_grad():
            m.gaze.weight.zero_()
            f2, s2, _ = m.readout(b, t, t, 1)
        self.assertFalse(torch.equal(f2, f))
        torch.testing.assert_close(s2, s, atol=0, rtol=0)

    def test_resume_variable_lengths(self):
        m = self.m
        opt = torch.optim.Adam(m.parameters(), lr=0.001)
        rng, sampler = np.random.default_rng(77), torch.Generator().manual_seed(77)
        rec = dict(
            schema_version="synthetic",
            split={},
            config={},
            device="cpu",
            cuda_graph=False,
            replay_seeds={},
            fast_cuda=False,
        )

        def step():
            opt.zero_grad()
            loss = m.loss(m(self.d, 0, capacity=11), self.d, 7 / 3)
            loss.backward()
            opt.step()
            m.project()
            return loss.item(), {k: v.clone() for k, v in m.state_dict().items()}

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "checkpoint.pt"
            step()
            save_progress(path, rec, m, opt, rng, sampler)
            reference = step()
            resume_progress(path, rec, m, opt, rng, sampler)
            torch.testing.assert_close(step(), reference, rtol=0, atol=0)
