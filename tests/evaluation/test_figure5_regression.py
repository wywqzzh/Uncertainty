"""Checks for the final discrete-time stopping regressions in Figure 5a,b,d."""

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

from scripts.figure5.regression import (
    CONTRASTS,
    bin_data,
    design,
    margins,
    path_summary,
    replay,
)
from uncertainty.belief.path import PathRewardDistribution


class TestStoppingRegression(unittest.TestCase):
    def test_entropy_of_highest_mean_path_averages_ties(self):
        best, h = path_summary(
            torch.tensor([[13.0, 9.0, 8.0], [12.0, 12.0, 11.0]]),
            torch.tensor([[0.8, 0.1, 0.3], [0.2, 0.6, 0.1]]),
        )
        torch.testing.assert_close(best, torch.tensor([13.0, 12.0]))
        torch.testing.assert_close(h, torch.tensor([0.8, 0.4]))

    def test_replay_uses_prefix_and_terminal_policy_excluding_padding(self):
        def states(truth, previous, active, u, condition):
            self.assertTrue((previous[:, 0] == 0).all())
            self.assertTrue((previous[~active] == 0).all())
            belief = torch.full((*previous.shape, 1, 14, 6), 1 / 6, dtype=torch.double)
            belief[..., [0, 2, 6], :] = 0
            belief[..., [0, 2, 6], 3] = 1
            return belief, None

        def policy(features, node, condition):
            # Predict the certain node 1 after visiting 2, otherwise the uncertain node 2.
            return (
                torch.nn.functional.one_hot((node != 2).long(), 14)[:, None]
                .double()
                .log()
            )

        paths = np.array([[1, 3, 7], [2, 5, 11]])
        model = SimpleNamespace(
            method="expected",
            states=states,
            fixation_log_probs=policy,
            path=PathRewardDistribution(paths),
            belief=SimpleNamespace(value_levels=torch.arange(1, 7)),
        )
        events = replay(
            np.array([[[1, 3, 7, 2], [1, -1, -1, -1], [-1, -1, -1, -1]]]),
            np.array([[4, 1, 0]]),
            np.ones((3, 14)),
            paths,
            model,
            0,
            ["a", "b", "b"],
            np.arange(3),
        ).sort_values(["trial", "step"])
        np.testing.assert_array_equal(events.stop, [0, 0, 0, 1, 1])
        np.testing.assert_allclose(events.seen, [np.nan, np.nan, 3, 3, np.nan])
        np.testing.assert_allclose(events.best, 12)
        np.testing.assert_allclose(events.u, [1, 1, 1, 0, 1], atol=1e-10)
        self.assertEqual(len(bin_data(events, "a")[0]), 2)
        for panel in "bd":
            self.assertEqual(len(bin_data(events, panel)[0]), 5)

    def test_bins_and_shared_continuous_slopes(self):
        frame = pd.DataFrame(
            dict(
                condition=CONTRASTS,
                step=[1, 2, 3, 4],
                seen=[3, 5, 9, 18],
                best=[5, 7, 12.999, 18],
                h=[0.1, 0.21, 0.51, 0.99],
                u=[0, 0.1, 0.99, 1],
            )
        )
        for panel, bins, controls, width in [
            ("a", [0, 1, 3, 7], ["step"], 12),
            ("b", [0, 1, 3, 6], ["step", "h"], 12),
            ("d", [0, 1, 9, 9], ["step", "h", "best"], 16),
        ]:
            with self.subTest(panel=panel):
                d, labels = bin_data(frame, panel)
                np.testing.assert_array_equal(d.bin, bins)
                x, k, names = design(d, panel, labels)
                self.assertEqual(x.shape, (4, width))
                self.assertEqual(names[4:k], controls)
                np.testing.assert_array_equal(x[:, :4], np.eye(4))
                np.testing.assert_allclose(x[:, 4:k], frame[controls])
                np.testing.assert_array_equal(x[:, k:], np.eye(len(labels))[bins, 1:])
                d.loc[0, "condition"] = "reference"
                with self.assertRaises(ValueError):
                    design(d, panel, labels)

    def test_margins_use_same_reference_distribution_for_every_bin(self):
        x = np.array([[1, 1, 0], [1, 3, 1]])
        weights = np.array([1.0, 3.0])
        beta = np.array([-2, 0.5, 1.5])
        expected = [
            np.average(expit(x[:, :2] @ beta[:2] + shift), weights=weights)
            for shift in [0, 1.5]
        ]
        np.testing.assert_allclose(margins(x, weights, beta, 2), expected)
