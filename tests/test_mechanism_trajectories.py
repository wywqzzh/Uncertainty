"""Numerical checks for evidence trajectories and paired session intervals."""

from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
import torch

from uncertainty.task import make_geometry
from scripts.descriptive.bayesian_dynamic_decision.mechanism.compute import (
    summarize_trajectories,
    trajectory_rows,
    trajectory_metrics,
)


class MechanismTrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.geometry = make_geometry(1.)
        self.model = SimpleNamespace(belief=SimpleNamespace(
            value_levels=torch.arange(1, 7, dtype=torch.float64)))
        self.frame = pd.DataFrame({
            "trial_uid": [101, 102], "session_id": ["a", "b"],
            "chosen_path": [tuple(self.geometry.paths[0])] * 2,
        })
        beliefs = np.full((2, 3, 14, 6), 1 / 6)
        beliefs[0, 1] = 0.
        beliefs[0, 1, :, 0] = 1.
        leaf = self.geometry.paths[0, -1] - 1
        beliefs[0, 1, leaf] = [0., 0., 0., 0., 0., 1.]
        self.replayed = SimpleNamespace(
            beliefs=beliefs, lengths=np.array([1, 0]),
            stop_log_odds=np.array([[-1., 2., 999.], [0., 999., 999.]]),
            stop_time=np.array([-2., -1., 3.]),
        )

    def rows(self):
        return trajectory_rows("real", self.frame, self.replayed, self.model, self.geometry)

    def test_path_evidence_information_and_stop_decomposition(self):
        rows = self.rows()
        initial = rows.loc[rows.step == 0]
        terminal = rows.loc[(rows.trial_uid == 101) & (rows.step == 1)].iloc[0]
        np.testing.assert_allclose(initial.chosen_evidence, 0.)
        np.testing.assert_allclose(initial.information, 0.)
        self.assertTrue(initial.information_increment.isna().all())
        self.assertAlmostEqual(terminal.chosen_evidence, 5.)
        self.assertAlmostEqual(terminal.path_evidence_2, -5.)
        self.assertAlmostEqual(terminal.information, 1.)
        self.assertAlmostEqual(terminal.information_increment, 1.)
        self.assertAlmostEqual(terminal.stop_belief, 3.)
        self.assertAlmostEqual(terminal.stop_probability, 1 / (1 + np.exp(-2.)))
        np.testing.assert_allclose(rows.stop_time + rows.stop_belief, rows.stop_log_odds)

    def test_padding_and_zero_fixations(self):
        expected = self.rows()
        self.assertEqual(len(expected), 3)
        self.assertEqual(expected.loc[expected.trial_uid == 101, "relative_step"].tolist(), [-1, 0])
        zero = expected.loc[expected.trial_uid == 102]
        self.assertEqual(zero.step.tolist(), [0])
        self.assertEqual(zero.relative_step.tolist(), [0])
        self.replayed.beliefs[0, 2] = np.eye(6)[5]
        self.replayed.beliefs[1, 1:] = np.eye(6)[0]
        self.replayed.stop_log_odds[:, 2] = -1e9
        pd.testing.assert_frame_equal(expected, self.rows())

    def test_trial_weighted_means_and_paired_session_bootstrap(self):
        parts = []
        metrics = ["chosen_evidence", "information", "information_increment",
                   "stop_time", "stop_belief", "stop_log_odds"]
        for source, offset in (("real", 0.), ("model", .5)):
            part = pd.DataFrame({"source": source, "session_id": ["a", "a", "b"],
                                 "step": [0, 0, 0], "relative_step": [0, 0, 0]})
            for metric in metrics:
                part[metric] = np.array([0., 0., 6.]) + offset
            parts.append(part)
        summary = summarize_trajectories(pd.concat(parts), bootstrap_samples=1000, seed=7)
        step = summary.loc[(summary.alignment == "step") & (summary.metric == "chosen_evidence")]
        real = step.loc[step.source == "real"].iloc[0]
        model = step.loc[step.source == "model"].iloc[0]
        self.assertEqual(real.n_trials, 3)
        self.assertEqual(real.n_sessions, 2)
        self.assertAlmostEqual(real["mean"], 2.)
        self.assertAlmostEqual(real.lower, 0.)
        self.assertAlmostEqual(real.upper, 6.)
        for key in ("mean", "lower", "upper"):
            self.assertAlmostEqual(model[key] - real[key], .5)
        repeated = summarize_trajectories(pd.concat(parts), bootstrap_samples=1000, seed=7)
        pd.testing.assert_frame_equal(summary, repeated)

    def test_selected_tables_and_all_trial_metadata(self):
        real = self.rows()
        simulated = real.assign(source="model")
        rows = pd.concat([real, simulated], ignore_index=True)
        metrics = trajectory_metrics(rows, "example", max_fixations=1,
                                     bootstrap_samples=20, seed=7)
        self.assertEqual(set(metrics), {"trajectories", "trajectory_summary", "metadata"})
        pd.testing.assert_frame_equal(metrics["trajectories"], rows)
        meta = metrics["metadata"].iloc[0]
        self.assertEqual(meta["split"], "all")
        self.assertEqual(meta.real_trials, 2)
        self.assertEqual(meta.model_trials, 2)
        self.assertEqual(meta.sessions, 2)
        self.assertEqual(meta.model_at_cap, 1)
        self.assertTrue(meta.model_parameters_used)


if __name__ == "__main__":
    unittest.main()
