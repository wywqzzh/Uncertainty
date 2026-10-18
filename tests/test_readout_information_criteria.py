"""Numerical checks for raw sequence likelihood and parameter-count diagnostics."""

from copy import deepcopy
import math
import unittest

import numpy as np

from scripts.descriptive.bayesian_dynamic_decision.common import build_model
from scripts.descriptive.bayesian_dynamic_decision.readout_search.catalog import make_config
from scripts.descriptive.bayesian_dynamic_decision.readout_search.information_criteria import (
    aggregate_rows, checkpoint_criteria, comparison_rows, joint_nll, parameter_counts,
)
from uncertainty.task import make_geometry


class InformationCriteriaTests(unittest.TestCase):
    @staticmethod
    def config(pair):
        config = make_config(*pair)
        config["model"]["stop_baseline"] = [0.] * 22
        config["training"]["max_epochs"] = 500
        return config

    def result(self, pair):
        config = self.config(pair)
        count = parameter_counts(build_model(config, make_geometry(**config["task"])))
        metrics = dict(trial_ids=np.array([10, 20]), trial_count=2,
                       fixation_prediction_count=4, fixation_nll=2., stop_nll=3., choice_nll=5.,
                       selection_score=1e10)
        return dict(config=config, parameter_count=count["k_nominal"],
                    epochs=500, best_epoch=475, train=metrics, validation=deepcopy(metrics))

    def test_raw_joint_likelihood_and_hand_calculated_criteria(self):
        metrics = dict(trial_count=100, fixation_nll=2., stop_nll=3., choice_nll=5.,
                       selection_score=1e10, gamma_penalty=1e9)
        values = checkpoint_criteria(metrics, 4)
        self.assertEqual(joint_nll(metrics), 10.)
        self.assertEqual(values["train_joint_loglik"], -10.)
        self.assertEqual(values["aic_checkpoint_nominal"], 28.)
        self.assertAlmostEqual(values["bic_checkpoint_nominal"], 20. + 4 * math.log(100))
        metrics["fixation_nll"] = 0.
        self.assertEqual(joint_nll(metrics), 8.)

    def test_all_learned_modules_counted_and_buffers_excluded(self):
        for pair, expected in ((("E0", "C0"), 1361), (("E3", "C7"), 2951), (("E3", "C6"), 3207)):
            with self.subTest(pair=pair):
                config = self.config(pair)
                model = build_model(config, make_geometry(**config["task"]))
                count = parameter_counts(model)
                self.assertEqual(count["k_nominal"], expected)
                self.assertEqual(count["k_nominal"], sum(p.numel() for p in model.parameters() if p.requires_grad))
                self.assertEqual(count["belief_parameters"], 3)
                self.assertEqual(count["stop_time_parameters"], 22)
                self.assertEqual(count["stop_network_parameters"], 496)

    def test_seed_budget_and_heldout_values_are_kept_separate(self):
        baseline = self.result(("E0", "C0"))
        candidate = self.result(("E3", "C7"))
        fresh = deepcopy(baseline)
        fresh["config"]["training"]["max_epochs"] = 1500
        fresh["train"]["choice_nll"] = 3.
        rows = comparison_rows({
            (("E0", "C0"), 1234): baseline,
            (("E3", "C7"), 1234): candidate,
            (("E0", "C0"), 2345): fresh,
        }, 1234, [2345, 3456, 4567])
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertEqual(row["test_joint_nll_per_trial"], "")
            self.assertEqual(row["train_trials"], 2)
            if row["candidate"] == "E0_C0":
                self.assertEqual(row["delta_bic_checkpoint_nominal_vs_baseline"], 0.)
                self.assertTrue(row["pareto_validation_within_seed"])
            else:
                self.assertFalse(row["pareto_validation_within_seed"])
        self.assertEqual(len(aggregate_rows(rows)), 3)
        fresh_summary = next(row for row in aggregate_rows(rows) if row["seed_group"] == "fresh")
        self.assertEqual(fresh_summary["n_seeds"], 1)
        self.assertEqual(fresh_summary["bic_checkpoint_nominal_seed_sd"], "")
        # Already-saved test metrics may be reported, but never enter TRAIN IC.
        with_test = deepcopy(baseline)
        with_test["test"] = {**baseline["train"], "choice_nll": 1e6}
        reported = comparison_rows({(("E0", "C0"), 1234): with_test}, 1234, [2345])[0]
        original = next(row for row in rows if row["candidate"] == "E0_C0" and row["seed"] == 1234)
        self.assertEqual(reported["bic_checkpoint_nominal"], original["bic_checkpoint_nominal"])
        self.assertGreater(reported["test_joint_nll_per_trial"], 1e5)

    def test_different_training_trials_are_not_compared(self):
        baseline = self.result(("E0", "C0"))
        other = deepcopy(baseline)
        other["train"]["trial_ids"] = np.array([20, 30])
        with self.assertRaisesRegex(ValueError, "identical training trials"):
            comparison_rows({(("E0", "C0"), 1234): baseline,
                             (("E0", "C0"), 2345): other}, 1234, [2345])

    def test_fresh_seed_sd_is_not_pooled_as_additional_trials(self):
        baseline = self.result(("E0", "C0"))
        second = deepcopy(baseline)
        second["train"]["choice_nll"] += 2.
        rows = comparison_rows({(("E0", "C0"), 2345): baseline,
                                (("E0", "C0"), 3456): second}, 1234, [2345, 3456])
        result = aggregate_rows(rows)[0]
        values = [row["bic_checkpoint_nominal"] for row in rows]
        self.assertEqual(result["n_seeds"], 2)
        self.assertAlmostEqual(result["bic_checkpoint_nominal_mean"], np.mean(values))
        self.assertAlmostEqual(result["bic_checkpoint_nominal_seed_sd"], np.std(values, ddof=1))
        self.assertTrue(all(row["train_trials"] == 2 for row in rows))


if __name__ == "__main__":
    unittest.main()
