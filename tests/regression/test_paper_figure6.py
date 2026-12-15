"""Common targets, fixed-length policy intervention and paired comparison."""

import unittest
from copy import deepcopy

import numpy as np
import pandas as pd
import torch

from paper.figure6.analyze import prediction_rows, reward_predictions
from paper.figure6.simulation import sample_fixations, task_uniforms
from paper.figure6.statistics import (
    MODELS,
    bootstrap_design,
    coverage_samples,
    motif_residuals,
    motif_samples,
    paired_gains,
    pattern_deviation,
    reward_samples,
    search_residuals,
    switch_samples,
)
from paper.figures2_6.common import GEOMETRY, NON_DDM
from uncertainty.data.datasets import BELIEF
from uncertainty.models.baseline import CategoricalModel
from uncertainty.models.race_snapshot import build_model
from uncertainty.models.transition import TransitionModel


class Figure6Tests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame(
            dict(
                trial_uid=[11, 12, 13, 14],
                session_id=["a", "b", "a", "b"],
                fixation_seq=[[1, 3, 7], [2], [], [1, 4, 9, 4]],
                node_values=[np.resize(np.arange(1, 7), 14)] * 4,
                chosen_path=[GEOMETRY.paths[0]] * 4,
            )
        )

    def model(self):
        torch.set_num_threads(1)
        torch.manual_seed(3)
        config = dict(
            model=dict(
                belief=dict(deepcopy(BELIEF), memory_retention=0.99),
                race_variant="F8-8-forgetting",
                adaptive_race=dict(grid_size=193, max_distance=40.0, quadrature_order=48),
            ),
            training=dict(gamma_lambda=0.01),
        )
        return build_model(config, GEOMETRY)

    def test_predictions_exclude_the_given_first_node_and_padding(self):
        frame = self.frame().iloc[:3]
        p = np.full((3, 5, 14), 1 / 14)
        p[0, 1, 2] = 0.2
        p[0, 2, 6] = 0.4
        losses, hits, events = prediction_rows(frame, p)
        np.testing.assert_array_equal(events, [2, 0, 0])
        np.testing.assert_allclose(losses, [-np.log(0.08), 0, 0])
        p[:, 0] = 0.001
        p[:, 3:] = 0.999
        for before, after in zip((losses, hits, events), prediction_rows(frame, p)):
            np.testing.assert_array_equal(before, after)

    def test_fixed_length_sampler_does_not_read_stop_choice_or_future_visits(self):
        frame, model = self.frame(), self.model()

        def unused(*args, **kwargs):
            raise AssertionError("The diffusion and STOP mechanism must not run.")

        model.drifts = unused
        generated = sample_fixations(model, frame, "test", repeats=8, batch_size=2)
        for i, seq in enumerate(frame.fixation_seq):
            np.testing.assert_array_equal(generated[i, :, len(seq) :], 0)
            if len(seq):
                np.testing.assert_array_equal(generated[i, :, 0], seq[0])
        altered = frame.copy()
        altered.at[0, "fixation_seq"] = [1, 14, 14]
        altered.at[3, "fixation_seq"] = [1, 2, 2, 2]
        altered["chosen_path"] = [GEOMETRY.paths[-1]] * len(altered)
        np.testing.assert_array_equal(
            generated, sample_fixations(model, altered, "test", repeats=8, batch_size=1)
        )
        reversed_result = sample_fixations(model, frame.iloc[::-1], "test", repeats=8, batch_size=3)
        np.testing.assert_array_equal(generated, reversed_result[::-1])

    def test_uniforms_match_existing_transition_sampling(self):
        transition = TransitionModel.fit([[1, 3, 7], [1, 4, 10], [2, 5, 11]])
        uniforms = task_uniforms("dataset", 12, 5, 8, 1234)
        cdf = transition.probabilities.cumsum(-1)
        cdf[:, -1] = 1.0
        sequence = np.zeros((8, 5), dtype=int)
        sequence[:, 0] = 1
        for step in range(1, 5):
            sequence[:, step] = (uniforms[:, step - 1, None] >= cdf[sequence[:, step - 1] - 1]).sum(-1) + 1
        import hashlib

        digest = hashlib.sha256(b"1234:dataset:12").digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        np.testing.assert_array_equal(sequence, transition.sample(1, 5, 8, rng))

    def test_non_ddm_sampler_uses_only_its_fixation_policy(self):
        frame = self.frame()
        model = CategoricalModel(self.model().belief)

        def unused(*args, **kwargs):
            raise AssertionError("STOP and choice are disabled for matched-length policy samples.")

        model.stop_logits = unused
        model.choice_logits = unused
        before = sample_fixations(model, frame, "baseline", repeats=8, batch_size=1)
        altered = frame.copy()
        altered.at[0, "fixation_seq"] = [1, 14, 13]
        altered.at[3, "fixation_seq"] = [1, 14, 13, 12]
        altered["chosen_path"] = [GEOMETRY.paths[-1]] * len(altered)
        after = sample_fixations(model, altered, "baseline", repeats=8, batch_size=3)
        np.testing.assert_array_equal(before, after)

    def test_action_probabilities_are_read_after_the_current_visit(self):
        frame = self.frame().iloc[:1]
        states = pd.DataFrame(dict(trial_uid=[11, 11], step=[1, 2], node=[1, 3]))
        p = np.zeros((1, 4, 14))
        p[0, 1, 2] = 1.0
        p[0, 2, 1] = 1.0
        result = reward_predictions(states, frame, p)
        np.testing.assert_array_equal(result["down"], [1.0, 0.0])
        np.testing.assert_array_equal(result["cross"], [0.0, 1.0])

    def test_coverage_error_is_error_of_the_curve_not_mean_trial_error(self):
        actual = np.tile([1.0, 2.0, 2.0], (4, 1))
        model = np.repeat(actual[..., None], 3, axis=-1)
        model[:, 1:, 0] += np.array([1.0, -1.0, 1.0, -1.0])[:, None]
        model[:, 1:, 1] += 0.5
        codes, weights = bootstrap_design(self.frame(), 20)
        error, curves, steps, count = coverage_samples(actual, model, codes, weights, min_tasks=1)
        np.testing.assert_array_equal(steps, [2, 3])
        np.testing.assert_allclose(error[0], [0.0, 0.5, 0.0])
        np.testing.assert_array_equal(count, 4)

    def test_motif_errors_use_only_length_three_tasks(self):
        actual = np.array([[0.0, 1.0] * 3, [1.0, 0.0] * 3, [np.nan] * 6])
        predicted = np.repeat(actual[..., None], 3, axis=-1)
        predicted[:, :, 1] = 0.25
        codes, weights = np.arange(3), np.ones((2, 3))
        error, curves, n = motif_samples(actual, predicted, codes, weights)
        self.assertEqual(n, 2)
        np.testing.assert_allclose(error[0], [0.0, 0.25, 0.0])

    def test_reward_support_and_weights_come_from_real_states(self):
        records = []
        for node, size, probability in ((1, 3, 0.9), (2, 1, 0.1)):
            for reward in range(1, 7):
                for _ in range(size):
                    records.append(
                        dict(
                            trial_uid=len(records),
                            node=node,
                            step=1,
                            revisit=0,
                            side_coverage=1,
                            reward=reward,
                            outcome=0.5,
                            **{model: probability for model in MODELS}
                        )
                    )
        rows = pd.DataFrame(records)
        # Incomplete node3 must not enter any model's target population.
        incomplete = rows.iloc[:1].assign(node=3, outcome=1.0)
        rows = pd.concat([rows, incomplete], ignore_index=True)
        weights, codes = np.ones((2, len(rows))), np.arange(len(rows))
        error, curves, count, detail = reward_samples(rows, codes, weights, min_tasks=1)
        np.testing.assert_allclose(curves[0, :, 0], 0.5)
        np.testing.assert_allclose(curves[0, :, 1:], 0.7)
        np.testing.assert_allclose(error[0], 0.2)
        self.assertEqual(detail["strata"], 2)
        self.assertEqual(detail["events"], 24)
        np.testing.assert_array_equal(count, 4)

    def test_gains_use_paired_bootstrap_differences(self):
        samples = np.array([[2.0, 1.9, 1.8, 1.7], [10.0, 9.9, 9.8, 9.7], [1.0, 0.9, 0.8, 0.7]])
        rows = paired_gains(samples, "error", 10)
        np.testing.assert_allclose(
            [[r["mean"], r["lower"], r["upper"]] for r in rows], [[0.1] * 3, [0.2] * 3]
        )

    def test_pattern_deviations_use_each_models_paired_monkey_reference(self):
        curves = np.array(
            [[[0.6, 0.4, 0.7, 0.3], [0.1, 0.5, 0.2, 0.4]], [[0.5, 0.3, 0.6, 0.2], [0.2, 0.6, 0.3, 0.5]]]
        )
        expected = np.array([[[0.2, 0.1, 0.3], [0.4, 0.1, 0.3]]] * 2)
        np.testing.assert_allclose(pattern_deviation(curves), expected)

    def test_pattern_absolute_value_is_applied_before_bootstrap_intervals(self):
        curves = np.array([[[0.5, 0.5, 0.5, 0.5]], [[0.5, 0.3, 0.4, 0.7]], [[0.5, 0.7, 0.6, 0.3]]])
        result = pattern_deviation(curves)
        np.testing.assert_allclose(result[0], 0.0)
        np.testing.assert_allclose(result[1:], [[[0.2, 0.1, 0.2]], [[0.2, 0.1, 0.2]]])
        np.testing.assert_allclose(
            np.quantile(result[1:], [0.025, 0.975], axis=0), [[[0.2, 0.1, 0.2]], [[0.2, 0.1, 0.2]]]
        )

    def test_signed_motifs_use_paired_trials_not_repeated_samples(self):
        actual = np.array([[1.0, 0.0] * 3, [0.0, 1.0] * 3, [1.0, 0.0] * 3, [np.nan] * 6])
        predicted = {source: np.full_like(actual, 0.25) for source in MODELS}
        predicted["forgetting"][:] = 0.75
        result = motif_residuals(actual, predicted)
        rows = result.loc[result.metric.eq("descent")].set_index("source")
        self.assertEqual(len(result), 6 * len(MODELS))
        np.testing.assert_array_equal(rows.n, 3)
        np.testing.assert_array_equal(rows.df, 2)
        self.assertAlmostEqual(rows.loc["transition", "mean"], 2 / 3 - 0.25)
        self.assertAlmostEqual(rows.loc["forgetting", "mean"], 2 / 3 - 0.75)
        np.testing.assert_allclose(rows.se, 1 / 3)
        np.testing.assert_allclose(rows.upper - rows["mean"], rows["mean"] - rows.lower)

    def test_switch_curves_compare_exactly_the_same_real_states(self):
        rows = pd.DataFrame(
            dict(
                trial_uid=[1, 1, 2, 2],
                side_coverage=[1, 1, 1, 2],
                cross=[1.0, 0.0, 0.0, 1.0],
                p_cross=[0.2] * 4,
                forgetting_cross=[0.3] * 4,
                **{NON_DDM + "_cross": [0.6] * 4}
            )
        )
        codes = np.array([0, 0, 1, 1])
        weights = np.array([[1.0, 1.0], [2.0, 0.0]])
        values, points, tasks, events = switch_samples(rows, codes, weights, min_tasks=2)
        self.assertEqual(points, [1])
        self.assertEqual(tasks, [2])
        self.assertEqual(events, [3])
        np.testing.assert_allclose(values[:, 0], [[1 / 3, 0.2, 0.3, 0.6], [0.5, 0.2, 0.3, 0.6]])

    def test_search_supplement_uses_task_fraction_residuals_and_masks_padding(self):
        actual = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 2.0], [1.0, np.nan, np.nan]])
        predicted = {source: actual.copy() for source in MODELS}
        predicted["forgetting"][:2, 2] = 2.0
        states = pd.DataFrame(
            dict(
                trial_uid=[1, 2],
                side_coverage=[1, 1],
                cross=[0.0, 1.0],
                p_cross=[0.2, 0.2],
                forgetting_cross=[0.3, 0.3],
                **{NON_DDM + "_cross": [0.25, 0.25]}
            )
        )
        result = search_residuals(actual, predicted, states, min_tasks=2)
        row = result.loc[result.source.eq("forgetting") & result.metric.eq("unique") & result.x.eq(3)].iloc[
            0
        ]
        self.assertAlmostEqual(row["mean"], 1 / 6)
        self.assertAlmostEqual(row.se, 1 / 6)
        self.assertEqual(row.n, 2)
        self.assertEqual(row.df, 1)
        baseline = result.loc[result.source.eq("transition") & result.metric.eq("unique")]
        np.testing.assert_array_equal(baseline["mean"], 0.0)

    def test_search_supplement_switching_is_state_weighted_with_trial_cr1_se(self):
        actual = np.ones((2, 1))
        predicted = {source: actual.copy() for source in MODELS}
        states = pd.DataFrame(
            dict(
                trial_uid=[1, 1, 2],
                side_coverage=[1, 1, 1],
                cross=[1.0, 0.0, 0.0],
                p_cross=[0.2] * 3,
                forgetting_cross=[0.3] * 3,
                **{NON_DDM + "_cross": [0.25] * 3}
            )
        )
        result = search_residuals(actual, predicted, states, min_tasks=2)
        row = result.loc[result.source.eq("forgetting") & result.metric.eq("cross_coverage")].iloc[0]
        self.assertAlmostEqual(row["mean"], 1 / 3 - 0.3)
        self.assertAlmostEqual(row.se, 2 / 9)
        self.assertEqual(row.events, 3)
        self.assertEqual(row.n, 2)


if __name__ == "__main__":
    unittest.main()
