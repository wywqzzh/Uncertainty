"""Checks for the first-order exploration model and independent behavior tests."""

import unittest
import numpy as np
import pandas as pd
from uncertainty.bayesian_dynamic_decision.transition import TransitionModel
from scripts.paper.figure2.analyze import (
    motif_presence,
    side_bouts,
    history_statistics,
    prediction_rows,
    conditional_curves,
    pair_summary,
    paired_residual_test,
    adjust_tests,
    cross_side_test,
    reward_residual_tests,
    reward_absolute_curves,
)


class TransitionModelTests(unittest.TestCase):
    def test_fit_counts_and_dedup_support(self):
        model = TransitionModel.fit([[1, 3, 7], [1, 3, 8], [1, 4], [], [2]])
        np.testing.assert_allclose(model.probabilities.sum(axis=1), 1)
        np.testing.assert_array_equal(np.diag(model.probabilities), 0)
        self.assertAlmostEqual(model.predict(1)[2], 2.5 / 9.5)
        self.assertAlmostEqual(model.predict(1)[3], 1.5 / 9.5)
        self.assertAlmostEqual(model.nll([1, 3]), -np.log(2.5 / 9.5))

    def test_sampling_respects_start_length_and_seed(self):
        model = TransitionModel.fit([[1, 3, 7], [2, 5, 11]])
        a = model.sample(3, 12, 200, np.random.default_rng(12))
        b = model.sample(3, 12, 200, np.random.default_rng(12))
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.shape, (200, 12))
        self.assertTrue((a[:, 0] == 3).all())
        self.assertTrue((a[:, 1:] != a[:, :-1]).all())
        self.assertTrue(((a >= 1) & (a <= 14)).all())
        self.assertEqual(model.sample(0, 0, 4, np.random.default_rng(1)).shape, (4, 0))
        self.assertEqual(model.nll([]), 0)
        self.assertEqual(model.nll([1]), 0)

    def test_predictions_exclude_the_conditioned_first_visit(self):
        p = np.full((14, 14), 1 / 13)
        np.fill_diagonal(p, 0)
        frame = pd.DataFrame(
            [
                dict(trial_uid=i, session_id="one", fixation_seq=s)
                for i, s in enumerate([[], [1], [1, 3, 7]])
            ]
        )
        rows = prediction_rows(frame, TransitionModel(p), p)
        self.assertEqual(rows.events.tolist(), [2])
        self.assertAlmostEqual(rows.nll.iloc[0], 2 * np.log(13))

    def test_motif_node_relations_and_return_at_both_roots(self):
        examples = [[1, 3, 7], [1, 3, 4], [7, 3, 8], [7, 4, 9], [7, 2, 5], [1, 3, 2, 5, 1]]
        for index, sequence in enumerate(examples):
            self.assertEqual(motif_presence(sequence)[index], 1)
        self.assertEqual(motif_presence([1, 5, 11])[0], 0)
        self.assertEqual(motif_presence([3, 7, 9])[1], 0)
        self.assertEqual(motif_presence([7, 3, 7])[2], 0)
        self.assertEqual(motif_presence([7, 3, 8])[3], 0)
        self.assertEqual(motif_presence([7, 1, 3])[4], 0)
        self.assertEqual(motif_presence([1, 3, 2, 5])[5], 0)
        np.testing.assert_array_equal(motif_presence([]), np.zeros(6))

    def test_side_bouts_include_root_and_keep_terminal_censoring(self):
        lengths, terminal = side_bouts([1, 3, 7, 2, 5, 11, 1])
        np.testing.assert_array_equal(lengths, [3, 3, 1])
        np.testing.assert_array_equal(terminal, [False, False, True])

    def test_conditional_probabilities_use_current_real_history(self):
        model = TransitionModel.fit([])
        seq = np.array([1, 3, 7])
        samples = np.array([[1, 3, 7], [1, 4, 10]])
        trajectory, states = history_statistics(seq, samples, np.ones(14, dtype=int), model)
        self.assertEqual(len(states), 2)
        self.assertEqual(states[1]["side_coverage"], 2)
        self.assertEqual(states[1]["new"], 1)
        self.assertAlmostEqual(states[1]["p_new"], 12 / 13)
        self.assertAlmostEqual(states[1]["p_down"], 2 / 13)
        self.assertAlmostEqual(states[1]["p_cross"], 7 / 13)
        self.assertEqual(trajectory[-1]["unique_real"], 3)
        # Altering unvisited future rewards must not alter earlier features/predictions.
        changed = np.ones(14, dtype=int)
        changed[6:] = 6
        _, other = history_statistics(seq, samples, changed, model)
        self.assertEqual(states, other)

    def test_repeated_states_do_not_inflate_task_support(self):
        rows = pd.DataFrame(
            dict(
                trial_uid=[1, 1, 2],
                session_id=["one"] * 3,
                real=[0.0, 1.0, 0.0],
                model=[0.5, 0.5, 0.5],
            )
        )
        summary = pair_summary(rows, "real", "model", draws=20)
        actual = next(row for row in summary if row["source"] == "real")
        self.assertEqual(actual["n"], 2)
        self.assertEqual(actual["events"], 3)
        self.assertEqual(actual["denominator"], 3)
        self.assertAlmostEqual(actual["mean"], 1 / 3)

    def test_reward_control_has_no_spurious_reward_slope_after_matching(self):
        rows = []
        for session in ["a", "b"]:
            for reward in range(3):
                rows.append(
                    dict(
                        trial_uid=len(rows),
                        session_id=session,
                        step=2,
                        node=1,
                        depth=1,
                        revisit=0,
                        side_coverage=1,
                        reward_group=reward,
                        down=float(reward == 2),
                        p_down=0.3,
                        cross=float(reward == 0),
                        p_cross=0.4,
                    )
                )
        curves, effects = conditional_curves(pd.DataFrame(rows), draws=20)
        part = effects.loc[effects.metric.eq("root_down")].set_index("source")
        self.assertAlmostEqual(part.loc["real", "mean"], 1)
        self.assertAlmostEqual(part.loc["model", "mean"], 0)
        self.assertAlmostEqual(part.loc["difference", "mean"], 1)

    def test_paired_test_uses_trial_sd_se_and_matches_scipy(self):
        from scipy.stats import sem, ttest_1samp

        rows = pd.DataFrame(
            dict(
                trial_uid=range(6),
                session_id=["a", "a", "b", "c", "c", "c"],
                real=[1, 1, 0, 1, 0, 1],
                model=[0.4, 0.6, 0.3, 0.2, 0.7, 0.8],
                mcse=np.full(6, 0.02),
            )
        )
        result = paired_residual_test(rows)
        differences = rows.real - rows.model
        reference = ttest_1samp(differences, 0)
        self.assertAlmostEqual(result["mean"], differences.mean())
        self.assertAlmostEqual(result["sd"], differences.std(ddof=1))
        self.assertAlmostEqual(result["se"], sem(differences))
        self.assertAlmostEqual(result["statistic"], reference.statistic)
        self.assertAlmostEqual(result["p_value"], reference.pvalue)
        self.assertAlmostEqual(result["lower"], reference.confidence_interval().low)
        self.assertAlmostEqual(result["upper"], reference.confidence_interval().high)
        self.assertEqual(result["df"], 5)
        self.assertEqual(result["n"], 6)
        # Session labels are metadata only, even when the session composition changes.
        self.assertEqual(result, paired_residual_test(rows.assign(session_id="one")))
        self.assertEqual(result, paired_residual_test(rows.drop(columns="session_id")))

    def test_trial_test_handles_zero_difference_and_fixed_model_repeats(self):
        from scipy.stats import ttest_1samp

        rows = pd.DataFrame(
            dict(
                trial_uid=range(4),
                session_id=["one"] * 4,
                real=[1, 0, 1, 1],
                model=[0.2, 0.3, 0.7, 0.5],
                mcse=[0.01] * 4,
            )
        )
        result = paired_residual_test(rows)
        self.assertAlmostEqual(result["p_value"], ttest_1samp(rows.real - rows.model, 0).pvalue)
        self.assertEqual(result["unit"], "trial")
        self.assertEqual(result["n"], 4)
        self.assertEqual(result["df"], 3)
        # Simulation Monte Carlo uncertainty is diagnostic, not extra trial replication.
        changed = paired_residual_test(rows.assign(mcse=0.2))
        self.assertEqual(result["se"], changed["se"])
        self.assertEqual(result["p_value"], changed["p_value"])
        self.assertEqual(paired_residual_test(rows.assign(model=rows.real))["p_value"], 1)
        self.assertTrue(np.isnan(paired_residual_test(rows.assign(real=1, model=0))["p_value"]))

    def test_holm_adjustment_uses_all_cells_and_preserves_identity(self):
        rows = pd.DataFrame(dict(metric=["a", "b", "c", "d"], p_value=[0.03, 0.001, 0.04, 0.2]))
        adjusted = adjust_tests(rows)
        np.testing.assert_allclose(adjusted.p_holm, [0.09, 0.004, 0.09, 0.2])
        self.assertEqual(adjusted.metric.tolist(), rows.metric.tolist())
        self.assertEqual(adjusted.significant.tolist(), [False, True, False, False])
        self.assertTrue(adjusted.family_size.eq(4).all())

    def test_cross_side_inference_preserves_state_weighting_and_trial_independence(self):
        from statsmodels.regression.linear_model import OLS

        rows = pd.DataFrame(
            dict(
                trial_uid=[1, 1, 2, 3, 3, 3],
                cross=[1, 1, 0, 1, 0, 1],
                p_cross=[0.4, 0.6, 0.3, 0.2, 0.7, 0.8],
            )
        )
        result = cross_side_test(rows)
        reference = OLS(rows.cross - rows.p_cross, np.ones((6, 1))).fit(
            cov_type="cluster", cov_kwds={"groups": rows.trial_uid}, use_t=True
        )
        self.assertAlmostEqual(result["mean"], reference.params.iloc[0])
        self.assertAlmostEqual(result["se"], reference.bse.iloc[0])
        self.assertAlmostEqual(result["p_value"], reference.pvalues.iloc[0])
        self.assertEqual(result["n"], 3)
        self.assertEqual(result["df"], 2)
        self.assertEqual(result["events"], 6)
        # Duplicating states within each trial does not add independent evidence.
        doubled = cross_side_test(pd.concat([rows, rows], ignore_index=True))
        self.assertAlmostEqual(result["se"], doubled["se"])
        self.assertAlmostEqual(result["p_value"], doubled["p_value"])

    def test_cross_side_single_state_per_trial_matches_one_sample_test(self):
        from scipy.stats import ttest_1samp

        rows = pd.DataFrame(
            dict(trial_uid=range(4), cross=[1, 0, 1, 0], p_cross=[0.2, 0.3, 0.5, 0.4])
        )
        result = cross_side_test(rows)
        reference = ttest_1samp(rows.cross - rows.p_cross, 0)
        self.assertAlmostEqual(result["statistic"], reference.statistic)
        self.assertAlmostEqual(result["p_value"], reference.pvalue)
        self.assertAlmostEqual(result["lower"], reference.confidence_interval().low)
        self.assertAlmostEqual(result["upper"], reference.confidence_interval().high)

    @staticmethod
    def reward_rows():
        rows = []
        for stratum in range(2):
            for reward in range(1, 7):
                for repeat in range(2 + (reward + stratum) % 3):
                    rows.append(
                        dict(
                            trial_uid=repeat + 4 * (reward % 2),
                            session_id="one",
                            step=stratum + 1,
                            node=stratum + 1,
                            revisit=0,
                            side_coverage=stratum + 1,
                            reward=reward,
                            outcome=float((repeat + reward + stratum) % 3 == 0),
                            prediction=0.2 + 0.1 * stratum,
                        )
                    )
        return pd.DataFrame(rows)

    def test_six_reward_means_match_independent_standardization(self):
        from scripts.paper.figures2_6.common import standardized

        rows = self.reward_rows()
        result, influence = reward_residual_tests(rows)
        copies = [
            rows.assign(source=source, cell=source + ":" + rows.reward.astype(str), y=rows[col])
            for source, col in [("real", "outcome"), ("model", "prediction")]
        ]
        reference, _ = standardized(
            pd.concat(copies),
            "y",
            "cell",
            [f"{source}:{reward}" for source in ("real", "model") for reward in range(1, 7)],
            ["step", "node", "revisit", "side_coverage"],
            draws=20,
        )
        np.testing.assert_allclose(result.real_mean, [r["mean"] for r in reference[:6]])
        np.testing.assert_allclose(result.model_mean, [r["mean"] for r in reference[6:]])
        np.testing.assert_allclose(result["mean"], result.real_mean - result.model_mean)
        np.testing.assert_allclose(influence.sum(axis=0), 0, atol=1e-15)
        self.assertLess(np.ptp(result.model_mean), 1e-14)
        self.assertTrue(result.n_inference.eq(rows.trial_uid.nunique()).all())

    def test_reward_influence_matches_trial_weight_perturbations(self):
        rows = self.reward_rows()
        result, influence = reward_residual_tests(rows)
        strata = ["step", "node", "revisit", "side_coverage"]

        def estimate(trial, change):
            part = rows.assign(weight=np.where(rows.trial_uid.eq(trial), 1 + change, 1))
            part["numerator"] = part.weight * (part.outcome - part.prediction)
            groups = part.groupby(strata + ["reward"])[["numerator", "weight"]].sum()
            means = (groups.numerator / groups.weight).unstack("reward")
            target = part.groupby(strata).weight.sum() / part.weight.sum()
            return (means.mul(target, axis=0)).sum().to_numpy()

        for index, trial in enumerate(sorted(rows.trial_uid.unique())):
            derivative = (estimate(trial, 1e-5) - estimate(trial, -1e-5)) / 2e-5
            np.testing.assert_allclose(influence[index], derivative, rtol=1e-7, atol=1e-10)
        duplicated, _ = reward_residual_tests(pd.concat([rows, rows], ignore_index=True))
        np.testing.assert_allclose(result.se, duplicated.se, rtol=1e-14)

    def test_reward_matching_requires_all_six_values_and_zero_residual_is_not_significant(self):
        rows = self.reward_rows()
        unsupported, _ = reward_residual_tests(rows.loc[rows.reward.ne(6)])
        self.assertTrue(unsupported.empty)
        identical, _ = reward_residual_tests(rows.assign(outcome=rows.prediction))
        np.testing.assert_array_equal(identical["mean"], 0)
        np.testing.assert_array_equal(identical.se, 0)
        np.testing.assert_array_equal(identical.p_value, 1)

    def test_absolute_reward_curves_recover_original_points_and_paired_influence(self):
        rows = self.reward_rows()
        residual, influence = reward_residual_tests(rows)
        absolute, source_influence = reward_absolute_curves(rows)
        real = absolute.loc[absolute.source.eq("real")]
        model = absolute.loc[absolute.source.eq("model")]
        np.testing.assert_allclose(real["mean"], residual.real_mean, atol=1e-15)
        np.testing.assert_allclose(model["mean"], residual.model_mean, atol=1e-15)
        np.testing.assert_allclose(source_influence["real"] - source_influence["model"], influence, atol=1e-15)
        # Separate-source intervals must come from each source's own uncertainty.
        for source, estimates in (("real", real), ("model", model)):
            count = rows.trial_uid.nunique()
            expected = np.sqrt(count / (count - 1) * np.square(source_influence[source]).sum(axis=0))
            np.testing.assert_allclose(estimates.se, expected, atol=1e-15)
        self.assertTrue((real.upper >= real["mean"]).all())
        self.assertTrue((real.lower <= real["mean"]).all())
        np.testing.assert_array_equal(real.n, residual.n)
        duplicated, _ = reward_absolute_curves(pd.concat([rows, rows], ignore_index=True))
        np.testing.assert_allclose(absolute.se, duplicated.se, atol=1e-15)

    def test_absolute_reward_curves_do_not_fill_absent_reward_support(self):
        absolute, influence = reward_absolute_curves(self.reward_rows().loc[lambda r: r.reward.ne(6)])
        self.assertTrue(absolute.empty)
        self.assertEqual(influence, {})


if __name__ == "__main__":
    unittest.main()
