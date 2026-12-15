"""Prefix invariance and temporal-association definitions for Figure 5."""

import unittest
from copy import deepcopy

import numpy as np
import pandas as pd
import torch

from paper.figure5.dynamics import (
    cluster_mean,
    competition_summary,
    forward_states,
    reward_drift_rows,
    reward_drift_summary,
    tensors,
)
from paper.figure5.temporal import LAGS, choice_design, fit_weights
from paper.figures2_6.common import GEOMETRY
from uncertainty.data.datasets import BELIEF
from uncertainty.models.race_snapshot import build_model


class ForwardMechanismTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame(
            dict(
                trial_uid=[1, 2, 3],
                session_id=["s"] * 3,
                node_values=[np.resize(np.arange(1, 7), 14)] * 3,
                fixation_seq=[[1, 3], [1, 3, 7], []],
                chosen_path=[GEOMETRY.paths[0], GEOMETRY.paths[-1], GEOMETRY.paths[1]],
            )
        )

    def model(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        config = dict(
            model=dict(
                belief=dict(deepcopy(BELIEF), memory_retention=0.99),
                race_variant="F8-8-forgetting",
                adaptive_race=dict(grid_size=193, max_distance=40.0, quadrature_order=48),
            ),
            training=dict(gamma_lambda=0.01),
        )
        model = build_model(config, GEOMETRY)
        with torch.no_grad():
            model.drift_head.weight.uniform_(-0.2, 0.2)
        return model

    def test_prefix_is_unchanged_by_future_gaze_terminal_time_or_choice(self):
        frame, model = self.frame(), self.model()
        batch = tensors(frame, "cpu")
        result = forward_states(model, batch)
        for key in result:
            np.testing.assert_allclose(result[key][0, :3], result[key][1, :3], atol=1e-12)
        batch.choices[:] = 6
        batch.fixations[0, 2] = 14  # padded element must not alter the prefix
        changed = forward_states(model, batch)
        for key in result:
            np.testing.assert_array_equal(result[key], changed[key])

    def test_forward_hazard_matches_model_and_zero_visit_state_is_initial(self):
        frame, model = self.frame(), self.model()
        batch = tensors(frame, "cpu")
        result = forward_states(model, batch)
        with torch.no_grad():
            expected = (
                model(batch.value_indices, batch.fixations, batch.lengths)[1].softmax(-1)[..., 1].numpy()
            )
        for i, length in enumerate(batch.lengths):
            np.testing.assert_allclose(
                result["hazard"][i, : length + 1], expected[i, : length + 1], atol=1e-12
            )
        np.testing.assert_array_equal(result["evidence"][:, 0], 0.0)

    def test_reward_drift_is_actual_post_visit_rate_not_score_change(self):
        frame = self.frame().iloc[:2]
        scores = np.arange(2 * 4 * 8, dtype=float).reshape(2, 4, 8)
        previous = np.concatenate((np.zeros_like(scores[:, :1]), scores[:, :-1]), axis=1)
        drift = scores - 0.6 * previous
        table = reward_drift_rows(frame, drift)
        frame = frame.copy()
        frame["chosen_path"] = [GEOMETRY.paths[3]] * 2
        pd.testing.assert_frame_equal(table, reward_drift_rows(frame, drift))
        # Score changes are identical on all paths, yet actual drift differs.
        member = (GEOMETRY.paths == 1).any(-1)
        np.testing.assert_allclose(
            table.iloc[0][["inside", "outside"]].to_numpy(float),
            [drift[0, 1, member].mean(), drift[0, 1, ~member].mean()],
        )
        self.assertAlmostEqual(table.iloc[0].drift, -0.4 * 4)
        self.assertEqual(len(table), sum(frame.fixation_seq.map(len)))
        self.assertEqual(table.step.min(), 1)

    def test_reward_drift_uses_model_rates_and_excludes_revisits_from_summary(self):
        frame, model = self.frame(), self.model()
        frame.at[0, "fixation_seq"] = [1, 3, 1]
        result = forward_states(model, tensors(frame, "cpu"))
        table = reward_drift_rows(frame, result["drift"])
        for event in table.itertuples(index=False):
            i = int(event.trial_uid) - 1
            member = (GEOMETRY.paths == event.node).any(-1)
            self.assertAlmostEqual(
                event.drift,
                result["drift"][i, event.step, member].mean()
                - result["drift"][i, event.step, ~member].mean(),
            )
        self.assertFalse(table.loc[table.trial_uid.eq(1)].iloc[-1]["new"])
        # One fully supported node; repeated visits must not change its curve.
        cells = pd.DataFrame(
            dict(
                trial_uid=np.arange(12),
                session_id=["s"] * 12,
                node=1,
                reward=np.tile(np.arange(1, 7), 2),
                new=True,
                drift=np.tile(np.arange(1.0, 7.0), 2),
                inside=2.0,
                outside=1.0,
            )
        )
        repeated = cells.assign(new=False, drift=1000.0, inside=1000.0, outside=1000.0)
        expected = reward_drift_summary(cells)
        actual = reward_drift_summary(pd.concat([cells, repeated], ignore_index=True))
        pd.testing.assert_frame_equal(actual, expected)
        np.testing.assert_array_equal(actual.loc[actual.metric.eq("drift"), "mean"], np.arange(1.0, 7.0))

    def test_temporal_features_use_first_visit_reward_and_keep_revisit_control(self):
        frame = self.frame().iloc[:1].copy()
        frame["fixation_seq"] = [[1, 3, 1]]
        design, _ = choice_design(frame)
        # Last visit to node1 is repeated: its reward has no second encoding.
        np.testing.assert_array_equal(design[0, :, 7], 0.0)
        member = (GEOMETRY.paths == 1).any(-1)
        np.testing.assert_array_equal(design[0, :, 7 + LAGS + 1], member)
        np.testing.assert_allclose(design[0, :, 7 + 2], member * (1 - 3.5))
        before = design.copy()
        frame["chosen_path"] = [GEOMETRY.paths[-1]]
        np.testing.assert_array_equal(choice_design(frame)[0], before)
        # An unvisited node cannot change the design.
        frame["node_values"] = [np.array(frame.node_values.iloc[0]).copy()]
        frame.node_values.iloc[0][13] = 6
        np.testing.assert_array_equal(choice_design(frame)[0], before)

    def test_three_identical_simulation_seeds_are_not_three_independent_trials(self):
        rng = np.random.default_rng(7)
        frame = pd.DataFrame(
            [
                dict(
                    trial_uid=i,
                    session_id=str(i % 8),
                    node_values=rng.integers(1, 7, 14),
                    fixation_seq=rng.choice(np.arange(1, 15), 6).tolist(),
                    chosen_path=GEOMETRY.paths[rng.integers(8)],
                )
                for i in range(80)
            ]
        )
        actual, _ = fit_weights(frame)
        repeated, _ = fit_weights(pd.concat([frame] * 3), np.full(240, 1 / 3))
        np.testing.assert_allclose(actual[["mean", "se"]], repeated[["mean", "se"]], atol=2e-5)

    def test_standardized_mean_accounts_for_reestimated_node_weights(self):
        frame = pd.DataFrame(
            dict(
                trial_uid=[1, 2, 3, 4, 5],
                session_id=list("abcde"),
                node=[1, 1, 1, 2, 2],
                value=[-1.0, -1.0, -1.0, 1.0, 1.0],
            )
        )
        weights = frame.node.map(1 / frame.node.value_counts()).to_numpy()
        center = frame.groupby("node").value.transform("mean")
        result = cluster_mean(frame, "value", weights, center)
        self.assertEqual(result["mean"], 0.0)
        self.assertEqual(result["se"], 0.0)
        # A single independent task cannot provide an uncertainty interval.
        one = cluster_mean(frame.iloc[:1], "value")
        self.assertTrue(np.isnan(one["lower"]))

    def test_censored_run_has_no_eventual_choice_target_even_at_early_prefixes(self):
        actual = pd.DataFrame(
            dict(
                trial_uid=np.arange(12),
                session_id=["s"] * 12,
                step=1,
                gap=np.linspace(0.01, 0.12, 12),
                maximum=np.linspace(0, 0.6, 12),
                leader_chosen=0,
                stop=0,
                censored=False,
                train=True,
                source="Observed",
                seed=-1,
            )
        )
        simulated = actual.assign(source="Simulated", seed=1234)
        censored = simulated.iloc[:2].copy()
        censored["trial_uid"] = 99
        censored["step"] = [1, 2]
        censored["censored"] = [False, True]
        censored["leader_chosen"] = 1  # forced cap choice must never become a target
        summary, _ = competition_summary(pd.concat([actual, simulated, censored], ignore_index=True))
        chosen = summary.loc[summary.metric.eq("choice") & summary.source.eq("Simulated")]
        np.testing.assert_array_equal(chosen["mean"], 0.0)
        self.assertEqual(chosen.n.sum(), 12)
        stopped = summary.loc[summary.metric.eq("stopping") & summary.source.eq("Simulated")]
        self.assertEqual(stopped.n.sum(), 13)


if __name__ == "__main__":
    unittest.main()
