"""Synthetic checks for Figure 4c,d. No checkpoint or animal data required."""

from functools import partial
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd
import torch

from scripts.analysis.figure4.supp.search_sensitivity import sibling_sensitivity
from scripts.analysis.figure4.uncertainty import (
    DIST,
    estimate_logit,
    holm,
    novelty_summary,
    replay_fresh,
    transitions,
)
from uncertainty.config import settings
from uncertainty.models.bayesian import BayesianSearch
from uncertainty.models.belief import Belief


class UncertaintyTests(TestCase):
    values = np.array([[1, 1, 3, 1, 4, 3, 2, 5, 1, 1, 2, 1, 5, 6]])

    def test_entropy_uses_second_block_and_keeps_sign(self):
        weight = np.zeros((14, 43))
        weight[:, :14] = np.eye(14) * 100
        weight[6:8, 20:22] = [[1, 2], [3, 6]]
        out = sibling_sensitivity(weight, entropy=True)
        np.testing.assert_equal(out.sensitivity.iloc[6:8].to_numpy(), [-2, 4])
        self.assertEqual(out.level.iloc[6], 3)

    def test_new_child_is_defined_from_past_only(self):
        gaze = np.array([[[5, 2, 2, 6, 2, 5], [6, 1, 2, 6, 2, 5], [7, 3, 8, 3, 7, -1]]])
        vals = self.values.repeat(3, 0)
        vals[2, 6:8] = 2
        new, fresh = transitions(gaze, np.array([[6, 4, 5]]), vals)
        self.assertTrue(fresh.empty)
        self.assertEqual(new.previous.tolist(), [5, 1, 7])
        self.assertEqual(new.level.tolist(), [2, 2, 3])
        self.assertEqual(new.immediate.tolist(), [True, False, True])
        self.assertEqual(new.new_a.tolist(), [False, True, False])
        self.assertEqual(new.gap.tolist(), [-1, 1, 0])
        self.assertEqual(new.hit.tolist(), [1, 0, 1])

    def test_two_unseen_includes_ties_and_ignores_padding(self):
        gaze = np.array([[[1, 1, 3, 7], [1, 2, 1, 4], [3, 8, -1, -1], [2, 6, 5, 6]]])
        vals = self.values.repeat(4, 0)
        vals[0, 6:8] = 4
        new, fresh = transitions(gaze, np.array([[4, 4, 1, 0]]), vals)
        self.assertTrue(new.empty)
        self.assertEqual(fresh.step.tolist(), [2, 3, 3])
        self.assertEqual(fresh.previous.tolist(), [0, 1, 2])
        self.assertEqual(fresh.return_parent.tolist(), [False, False, True])
        self.assertEqual(fresh.picked_a.tolist(), [True, True, False])

    @torch.no_grad()
    def test_batched_replay_matches_enumeration_through_each_parent(self):
        cfg = settings("models/observation")
        cfg["initial"].update(q_near=1.0, a_far=0.0, gamma=[0.8])
        obs = Belief(distances=DIST, memory_retention=0.94, fixed_endpoints=True, **cfg)
        model = SimpleNamespace(belief=obs, method="expected", fast_cuda=False)
        model.states = partial(BayesianSearch.states, model)
        gaze = np.array([[[1, 3, 7, -1], [5, 2, 1, 4]], [[1, 4, 9, -1], [2, 5, 11, -1]]])
        vals = np.concatenate([self.values, 7 - self.values])
        _, fresh = transitions(gaze, np.array([[3, 4], [3, 3]]), vals)
        frame = replay_fresh(model, 0, gaze, vals, fresh, batch=2)
        for f in frame.itertuples():
            prefix = torch.tensor(gaze[f.draw, f.trial, : f.step])[None]
            b = obs(torch.tensor(vals[f.trial])[None] - 1, prefix, torch.tensor([f.step]), 0)
            mu, h = obs.statistics(b[0, -1])
            j = f.parent * 2
            self.assertAlmostEqual(f.delta_mu, float(mu[j] - mu[j + 1]) / 2.5)
            self.assertAlmostEqual(f.delta_h, float(h[j] - h[j + 1]))
        self.assertEqual(frame.loc[frame.step == 1, "delta_h"].tolist(), [0, 0, 0])

    def test_bootstrap_uses_events_and_resamples_whole_sessions(self):
        events = pd.DataFrame(dict(unit=["a", "a", "b"], hit=[1, 1, 0]))
        weights = np.array([[1, 1], [0, 2], [2, 0]])
        groups = pd.Index(["a", "b"])
        result, draws = novelty_summary(events, groups, weights)
        self.assertEqual((result["events"], result["hits"]), (3, 2))
        np.testing.assert_allclose(draws, [2 / 3, 0, 1])
        result, _ = novelty_summary(events.assign(hit=1), groups, weights)
        self.assertTrue(np.isnan(result["low"]) and np.isnan(result["high"]))

    def test_logit_scale_cluster_and_holm(self):
        x = np.column_stack([np.repeat([-1.0, 1], 4), np.ones(8)])
        y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
        coefficient, influence = estimate_logit(x, y, np.arange(8) // 2, 4)
        self.assertAlmostEqual(coefficient, np.log(3))
        self.assertEqual(len(influence), 4)
        self.assertAlmostEqual(influence.sum(), 0)
        np.testing.assert_allclose(holm([0.07, 0.01, 0.03, 0.7]), [0.14, 0.04, 0.09, 0.7])
