"""Checks for conditional stopping and common weights in Figure 5d."""

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from paper.figure5.panel_d import (
    BANDS,
    CONTRASTS,
    SOURCES,
    decision_counts,
    path_summary,
    summarize,
)
from uncertainty.belief.path import PathRewardDistribution


class TestConditionalStopping(unittest.TestCase):
    def test_entropy_follows_the_highest_mean_and_not_the_most_certain_path(self):
        best, h = path_summary(
            torch.tensor([[13.0, 9.0, 8.0], [12.0, 12.0, 11.0]]),
            torch.tensor([[0.8, 0.1, 0.3], [0.2, 0.6, 0.1]]),
        )
        torch.testing.assert_close(best, torch.tensor([13.0, 12.0]))
        torch.testing.assert_close(h, torch.tensor([0.8, 0.4]))

    def test_terminal_policy_and_no_observations_beyond_end(self):
        def states(truth, previous, active, u, condition):
            # P1 is known to sum to 12. The other nodes have uniform beliefs.
            belief = torch.full((*previous.shape, 1, 14, 6), 1 / 6, dtype=torch.double)
            belief[..., [0, 2, 6], :] = 0
            belief[..., [0, 2, 6], 3] = 1
            return belief, None

        def policy(features, node):
            # Given a fixation on node 1 the hypothetical next target is node 2,
            # whose reward is uncertain. After node 2 it is the known node 1.
            p = torch.zeros_like(features[..., :14])
            p[torch.arange(len(node)), 0, 2 - node] = 1
            return p.log()

        model = SimpleNamespace(
            method="expected",
            states=states,
            fixation_log_probs=policy,
            path=PathRewardDistribution(np.array([[1, 3, 7], [2, 5, 11]])),
            belief=SimpleNamespace(value_levels=torch.arange(1, 7)),
        )
        gaze = np.array([[[1, 2]], [[1, -1]], [[-1, -1]]])
        counts = decision_counts(gaze, np.array([[2], [1], [0]]), np.ones((1, 14)), model, 0)
        np.testing.assert_array_equal(counts[0, 0, 0, 2], [1, 2])
        np.testing.assert_array_equal(counts[0, 1, 0, 0], [1, 1])
        np.testing.assert_array_equal(counts.sum(axis=(0, 1, 2, 3)), [2, 3])

    def test_control_for_value_and_drop_incomplete_cells(self):
        rows = []
        for c in CONTRASTS:
            for src in SOURCES:
                for band in BANDS:
                    for b in range(3):
                        n = (b + 1) if src == SOURCES[0] else 20
                        if band == BANDS[1]:
                            n = 3 * n if src == SOURCES[0] else n
                        if c == "1" and band == BANDS[1] and src == SOURCES[1] and b == 2:
                            continue
                        rows.append(
                            dict(
                                monkey="Xixi",
                                session=c,
                                condition=c,
                                step=5,
                                bin=b,
                                source=src,
                                value_band=band,
                                decisions=n,
                                stops=n if band == BANDS[1] else 0,
                            )
                        )
        out, cells = summarize(pd.DataFrame(rows), repeats=100)
        np.testing.assert_allclose(out.estimate, 9 / 13)
        self.assertTrue(out.strata.eq(7).all())
        np.testing.assert_allclose(cells.groupby(["source", "bin"]).weight.sum(), 1)
        self.assertFalse(
            cells[cells.condition.eq("1") & cells.value_band.eq(BANDS[1])].included.any()
        )
