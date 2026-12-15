"""Numerical checks for evidence trajectories and paired session intervals."""

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from analysis.behavior.compute import (
    summarize_stop_diagnostics,
    summarize_trajectories,
    trajectory_metrics,
    trajectory_rows,
)
from uncertainty.task import make_geometry


class MechanismTrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.geometry = make_geometry(1.0)
        self.model = SimpleNamespace(
            belief=SimpleNamespace(value_levels=torch.arange(1, 7, dtype=torch.float64))
        )
        self.frame = pd.DataFrame(
            {
                "trial_uid": [101, 102],
                "session_id": ["a", "b"],
                "chosen_path": [tuple(self.geometry.paths[0])] * 2,
            }
        )
        beliefs = np.full((2, 3, 14, 6), 1 / 6)
        beliefs[0, 1] = 0.0
        beliefs[0, 1, :, 0] = 1.0
        leaf = self.geometry.paths[0, -1] - 1
        beliefs[0, 1, leaf] = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        self.replayed = SimpleNamespace(
            beliefs=beliefs,
            lengths=np.array([1, 0]),
            stop_log_odds=np.array([[-1.0, 2.0, 999.0], [0.0, 999.0, 999.0]]),
        )

    def rows(self):
        return trajectory_rows("real", self.frame, self.replayed, self.model, self.geometry)

    def test_path_evidence_information_and_stop_updates(self):
        rows = self.rows()
        initial = rows.loc[rows.step == 0]
        terminal = rows.loc[(rows.trial_uid == 101) & (rows.step == 1)].iloc[0]
        np.testing.assert_allclose(initial.chosen_evidence, 0.0)
        np.testing.assert_allclose(initial.information, 0.0)
        self.assertTrue(initial.information_increment.isna().all())
        self.assertAlmostEqual(terminal.chosen_evidence, 5.0)
        self.assertAlmostEqual(terminal.path_evidence_2, -5.0)
        self.assertAlmostEqual(terminal.information, 1.0)
        self.assertAlmostEqual(terminal.information_increment, 1.0)
        self.assertAlmostEqual(terminal.stop_increment, 3.0)
        self.assertTrue(initial.stop_increment.isna().all())
        self.assertAlmostEqual(terminal.stop_probability, 1 / (1 + np.exp(-2.0)))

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
        metrics = [
            "chosen_evidence",
            "information",
            "information_increment",
            "stop_increment",
            "stop_log_odds",
        ]
        for source, offset in (("real", 0.0), ("model", 0.5)):
            part = pd.DataFrame(
                {
                    "source": source,
                    "session_id": ["a", "a", "b"],
                    "step": [0, 0, 0],
                    "relative_step": [0, 0, 0],
                }
            )
            for metric in metrics:
                part[metric] = np.array([0.0, 0.0, 6.0]) + offset
            parts.append(part)
        summary = summarize_trajectories(pd.concat(parts), bootstrap_samples=1000, seed=7)
        step = summary.loc[(summary.alignment == "step") & (summary.metric == "chosen_evidence")]
        real = step.loc[step.source == "real"].iloc[0]
        model = step.loc[step.source == "model"].iloc[0]
        self.assertEqual(real.n_trials, 3)
        self.assertEqual(real.n_sessions, 2)
        self.assertAlmostEqual(real["mean"], 2.0)
        self.assertAlmostEqual(real.lower, 0.0)
        self.assertAlmostEqual(real.upper, 6.0)
        for key in ("mean", "lower", "upper"):
            self.assertAlmostEqual(model[key] - real[key], 0.5)
        repeated = summarize_trajectories(pd.concat(parts), bootstrap_samples=1000, seed=7)
        pd.testing.assert_frame_equal(summary, repeated)

    def test_selected_tables_and_all_trial_metadata(self):
        real = self.rows()
        simulated = real.assign(source="model")
        rows = pd.concat([real, simulated], ignore_index=True)
        metrics = trajectory_metrics(rows, "example", max_fixations=1, bootstrap_samples=20, seed=7)
        self.assertEqual(
            set(metrics), {"trajectories", "trajectory_summary", "stop_diagnostics", "metadata"}
        )
        pd.testing.assert_frame_equal(metrics["trajectories"], rows)
        meta = metrics["metadata"].iloc[0]
        self.assertEqual(meta["split"], "all")
        self.assertEqual(meta.real_trials, 2)
        self.assertEqual(meta.model_trials, 2)
        self.assertEqual(meta.sessions, 2)
        self.assertEqual(meta.model_at_cap, 1)
        self.assertTrue(meta.model_parameters_used)


class StopDiagnosticTests(unittest.TestCase):
    @staticmethod
    def states(entries, source="real"):
        """Build selected valid states from (session, step, is_stop, score)."""
        return pd.DataFrame(
            [
                dict(
                    source=source,
                    trial_uid=index,
                    session_id=session,
                    step=step,
                    length=step if stopped else step + 1,
                    stop_log_odds=score,
                )
                for index, (session, step, stopped, score) in enumerate(entries)
            ]
        )

    def test_step_specific_auc_ties_perfect_and_reversed(self):
        entries = []
        scores = [([1.0, 2.0], [0.0, 1.0]), ([0.0, 1.0], [2.0, 3.0]), ([3.0, 4.0], [0.0, 1.0])]
        for step, (stopped, continued) in enumerate(scores):
            entries.extend((session, step, True, score) for session, score in zip(("a", "b"), stopped))
            entries.extend((session, step, False, score) for session, score in zip(("a", "b"), continued))
        real = self.states(entries)
        model = real.assign(source="model", stop_log_odds=real.stop_log_odds + 10.0)
        summary = summarize_stop_diagnostics(
            pd.concat([real, model]), max_fixations=4, bootstrap_samples=50, seed=8
        )
        for source, offset in (("real", 0.0), ("model", 10.0)):
            part = summary.loc[summary.source == source].set_index("step")
            np.testing.assert_allclose(part.auc, [0.875, 0.0, 1.0])
            np.testing.assert_allclose(part.stop_mean, np.array([1.5, 0.5, 3.5]) + offset)
            np.testing.assert_allclose(part.continue_mean, np.array([0.5, 2.5, 0.5]) + offset)
            np.testing.assert_allclose(part.difference_mean, [1.0, -2.0, 3.0])
            np.testing.assert_array_equal(
                part[["n_stop", "n_continue", "n_stop_sessions", "n_continue_sessions"]], np.full((3, 4), 2)
            )

    def test_missing_class_zero_fixations_and_cap_censoring(self):
        entries = [("a", 0, True, 4.0), ("b", 0, False, 1.0), ("b", 1, False, 2.0), ("b", 2, True, 1e9)]
        real = self.states(entries)
        model = real.assign(source="model")
        summary = summarize_stop_diagnostics(
            pd.concat([real, model]), max_fixations=2, bootstrap_samples=50, seed=7
        )
        self.assertEqual(set(summary.step), {0, 1})
        for source in ("real", "model"):
            part = summary.loc[summary.source == source].set_index("step")
            initial, later = part.loc[0], part.loc[1]
            self.assertEqual(initial.n_stop, 1)
            self.assertEqual(initial.n_continue, 1)
            self.assertEqual(initial.stop_mean, 4.0)
            self.assertEqual(initial.auc, 1.0)
            self.assertTrue(np.isnan(initial.stop_lower))
            self.assertTrue(np.isnan(initial.continue_upper))
            self.assertEqual(initial.difference_lower, 3.0)
            self.assertEqual(initial.difference_upper, 3.0)
            self.assertEqual(initial.auc_lower, 1.0)
            self.assertEqual(initial.auc_upper, 1.0)
            self.assertEqual(later.n_stop, 0)
            self.assertEqual(later.n_stop_sessions, 0)
            self.assertEqual(later.n_continue, 1)
            for key in (
                "stop_mean",
                "stop_lower",
                "stop_upper",
                "difference_mean",
                "difference_lower",
                "difference_upper",
                "auc",
                "auc_lower",
                "auc_upper",
            ):
                self.assertTrue(np.isnan(later[key]), key)
        self.assertTrue(summarize_stop_diagnostics(real, max_fixations=0).empty)
        self.assertEqual(
            summarize_stop_diagnostics(real.iloc[:0], max_fixations=2).columns.tolist(),
            summary.columns.tolist(),
        )

    def test_single_session_intervals_are_missing(self):
        rows = self.states([("a", 0, True, 2.0), ("a", 0, False, 1.0)])
        result = summarize_stop_diagnostics(rows, max_fixations=1, bootstrap_samples=20).iloc[0]
        self.assertEqual(result.auc, 1.0)
        self.assertEqual(result.difference_mean, 1.0)
        for key in (
            "stop_lower",
            "stop_upper",
            "continue_lower",
            "continue_upper",
            "difference_lower",
            "difference_upper",
            "auc_lower",
            "auc_upper",
        ):
            self.assertTrue(np.isnan(result[key]), key)

    def test_trial_means_and_session_bootstrap_match_explicit_replication(self):
        real = self.states(
            [
                ("a", 0, True, 0.0),
                ("a", 0, True, 0.0),
                ("a", 0, False, -2.0),
                ("b", 0, True, 6.0),
                ("b", 0, False, 0.0),
                ("b", 0, False, 0.0),
                ("c", 0, True, 2.0),
                ("c", 0, False, 4.0),
            ]
        )
        model = real.assign(source="model", stop_log_odds=real.stop_log_odds + 0.5)
        censored_real = self.states([("d", 1, True, 100.0)])
        censored_model = self.states([("e", 1, True, 100.0)], source="model")
        rows = pd.concat([real, model, censored_real, censored_model], ignore_index=True)
        result = summarize_stop_diagnostics(rows, max_fixations=1, bootstrap_samples=53, seed=17)
        repeated = summarize_stop_diagnostics(rows, max_fixations=1, bootstrap_samples=53, seed=17)
        pd.testing.assert_frame_equal(result, repeated)
        observed = result.loc[result.source == "real"].iloc[0]
        self.assertEqual(observed.stop_mean, 2.0)
        self.assertEqual(observed.continue_mean, 0.5)
        self.assertEqual(observed.n_stop, 4)
        self.assertEqual(observed.n_continue, 4)
        draws = np.random.default_rng(17).multinomial(5, np.full(5, 1 / 5), size=53)
        bootstrap = []
        for draw in draws:
            copies = np.array([draw[("a", "b", "c").index(session)] for session in real.session_id])
            sample = real.iloc[np.repeat(np.arange(len(real)), copies)]
            if sample.empty:
                continue
            stop = sample.loc[sample.step == sample.length, "stop_log_odds"].to_numpy()
            cont = sample.loc[sample.step < sample.length, "stop_log_odds"].to_numpy()
            auc = np.mean((stop[:, None] > cont) + 0.5 * (stop[:, None] == cont))
            bootstrap.append([stop.mean(), cont.mean(), stop.mean() - cont.mean(), auc])
        intervals = np.quantile(bootstrap, [0.025, 0.975], axis=0)
        for index, prefix in enumerate(("stop", "continue", "difference", "auc")):
            np.testing.assert_allclose(
                [observed[f"{prefix}_lower"], observed[f"{prefix}_upper"]], intervals[:, index]
            )
        simulated = result.loc[result.source == "model"].iloc[0]
        for prefix in ("stop", "continue"):
            for suffix in ("mean", "lower", "upper"):
                self.assertAlmostEqual(
                    simulated[f"{prefix}_{suffix}"] - observed[f"{prefix}_{suffix}"], 0.5
                )
        for key in (
            "difference_mean",
            "difference_lower",
            "difference_upper",
            "auc",
            "auc_lower",
            "auc_upper",
        ):
            self.assertAlmostEqual(simulated[key], observed[key])


if __name__ == "__main__":
    unittest.main()
