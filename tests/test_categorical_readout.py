"""Regression checks for the retained belief-to-logit maps."""

import unittest

import numpy as np

from uncertainty.categorical import readout


class ReadoutTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(729)
        self.means = self.rng.uniform(1, 6, (8, 14))
        self.entropy = self.rng.uniform(0, 1, (8, 14))

    def test_linear_matches_frozen_formula(self):
        weights = self.rng.normal(size=(28, 14))
        intercept = self.rng.normal(size=14)
        inputs = readout.summary_inputs(self.means, self.entropy)
        expected = np.concatenate((self.means / 6, self.entropy), axis=1)
        np.testing.assert_array_equal(inputs, expected)
        np.testing.assert_array_equal(
            readout.linear_logits(inputs, weights, intercept),
            expected @ weights + intercept,
        )

    def test_local_scaling_and_single_prediction(self):
        for scale in (1.0, 1 / 6):
            actual = readout.local_logits(
                self.means[0], self.entropy[0], .7, -.4, value_scale=scale)
            np.testing.assert_allclose(
                actual, .7 * self.means[0] * scale - .4 * self.entropy[0],
                rtol=0, atol=1e-15,
            )
        self.assertEqual(readout.summary_inputs(self.means[0], self.entropy[0]).shape, (28,))

    def test_inputs_not_mutated(self):
        original = self.means.copy(), self.entropy.copy()
        readout.summary_inputs(self.means, self.entropy)
        readout.local_logits(self.means, self.entropy, 2., 3.)
        np.testing.assert_array_equal(self.means, original[0])
        np.testing.assert_array_equal(self.entropy, original[1])

    def test_mlp_matches_original_constructor_and_rng(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch is not installed in this environment.")
        torch.manual_seed(382)
        expected = torch.nn.Sequential(
            torch.nn.Linear(28, 16, dtype=torch.float64), torch.nn.Tanh(),
            torch.nn.Linear(16, 14, dtype=torch.float64),
        )
        torch.manual_seed(382)
        actual = readout.make_mlp(28, 16)
        inputs = torch.from_numpy(readout.summary_inputs(self.means, self.entropy))
        torch.testing.assert_close(actual(inputs), expected(inputs), rtol=0, atol=0)
        for left, right in zip(actual.parameters(), expected.parameters()):
            torch.testing.assert_close(left, right, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
