import unittest
from unittest.mock import patch

import torch

from analysis.value_stop.fit import initialize_value
from uncertainty.models.belief import path_distribution
from uncertainty.training.bayesian import initialize


class TestValueStop(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        with patch(
            "uncertainty.training.bayesian.frozen_split",
            return_value={"train": [0], "validation": [1]},
        ):
            args = ("xixi", "low", "expected", 1234)
            self.base, _ = initialize(*args)
            self.model, _ = initialize_value(*args)
        self.b = torch.randn(
            6, 1, 14, 6, dtype=torch.double, generator=torch.Generator().manual_seed(1234)
        ).softmax(-1)
        self.inputs = self.b, torch.arange(6), torch.arange(6), 1

    def test_exact_path_means(self):
        model = self.model
        pmf = path_distribution(self.b, model.path)
        reference = ((pmf @ model.rewards).amax(-1) - 10.5) / 7.5
        torch.testing.assert_close(model.best_value(self.b), reference, rtol=0, atol=1e-12)
        for level, value in ((0, -1.0), (5, 1.0)):
            b = torch.zeros_like(self.b)
            b[..., level] = 1
            torch.testing.assert_close(model.best_value(b), torch.full_like(reference, value))

    def test_nested_model_and_log_odds(self):
        fix, stop, choice = self.base.readout(*self.inputs)
        torch.testing.assert_close(self.model.readout(*self.inputs), (fix, stop, choice))
        with torch.no_grad():
            self.model.value_weight.copy_(torch.tensor([-1.0, 2.0, 0.0]))
            self.model.project()
        self.assertEqual(self.model.value_weight.tolist(), [0.0, 2.0, 0.0])
        f, s, c = self.model.readout(*self.inputs)
        torch.testing.assert_close((f, c), (fix, choice))
        torch.testing.assert_close(
            (s - stop).diff(dim=-1).squeeze(-1), 2 * self.model.best_value(self.b)
        )
        torch.testing.assert_close(s.exp().sum(-1), torch.ones_like(stop[..., 0]))
        s[..., 1].sum().backward()
        grad = self.model.value_weight.grad
        self.assertNotEqual(grad[1].item(), 0.0)
        self.assertEqual(grad[[0, 2]].tolist(), [0.0, 0.0])
