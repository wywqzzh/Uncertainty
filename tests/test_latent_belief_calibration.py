"""Synthetic calibration orchestration and forward-filtering checks, with no fits."""

from concurrent.futures import Future
import contextlib
from dataclasses import asdict, replace
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import joblib
import numpy as np
from scipy.special import logsumexp, softmax
import yaml

from scripts.descriptive.belief_prediction import common, compare
from scripts.descriptive.belief_prediction.latent_belief import calibrate as script
from uncertainty.categorical import generative as core
from uncertainty.categorical import latent_belief as latent
from uncertainty.categorical import decode_parameters, parse_fit_config, parse_model_config
from uncertainty.task import make_geometry


ROOT = Path(__file__).resolve().parents[1]


class CalibrationFixture(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for module in (common, script):
            mocked = patch.object(module, "ROOT", self.root)
            mocked.start()
            self.addCleanup(mocked.stop)
        self.mapping = yaml.safe_load((ROOT / "scripts/descriptive/sequence/configs/baseline.yaml").read_text())
        self.config = parse_model_config(self.mapping["model"])
        fit = parse_fit_config(self.mapping["fit"], self.config)
        chosen = dict(q_near=.8, a_far=.15, gamma=1.2, beta_value=.8, beta_uncertainty=.4)
        self.params = decode_parameters(np.array([chosen.get(p.name, .1) for p in fit.free_parameters]),
                                        self.config, fit)
        self.geometry = make_geometry(1.)
        self.data = self.make_data([[], [1, 3], [2]])
        self.source = dict(config=self.mapping, params=asdict(self.params), anchor_params=asdict(self.params),
                           fit_seed=1234, model="R0")
        self.study = dict(dataset="synthetic", output="results", seed=1234,
                          folds={"F3": dict(train=["260717"], validation=["260719"], development=["260721"])},
                          excluded_test_sessions=["260805", "260806", "260807"])
        self.study_path = self.root / "study.yaml"
        self.study_path.write_text(yaml.safe_dump(self.study))
        selected = patch.object(common, "load_selected", side_effect=lambda *args: dict(self.source))
        self.selected = selected.start()
        self.addCleanup(selected.stop)
        loader = patch.object(common, "load_data", side_effect=self.load_data)
        self.loader = loader.start()
        self.addCleanup(loader.stop)
        commit = patch.object(common, "code_commit", return_value="synthetic-commit")
        commit.start()
        self.addCleanup(commit.stop)

    def make_data(self, sequences):
        width = max(map(len, sequences), default=0)
        fixations = np.full((len(sequences), width), -1, dtype=np.int64)
        for row, sequence in enumerate(sequences):
            fixations[row, :len(sequence)] = sequence
        return core.CategoricalData(
            value_indices=np.tile(np.arange(14) % 6, (len(sequences), 1)), fixations=fixations,
            lengths=np.array(list(map(len, sequences))), trial_ids=np.arange(len(sequences)) + 31,
        )

    def load_data(self, study, fold, subset, mapping, **kwargs):
        self.assertEqual(subset, "train", "Calibration must not read V, D, or old test labels.")
        return self.data, self.geometry, self.config, SimpleNamespace(session_id=["260717"] * self.data.trial_count)

    def task(self, kind="R0", particles=2, seed=991):
        return self.study, "F3", kind, particles, seed

    def sample(self, values, targets, prior, kernels, *, particles, integration_seed, trial_id, **kwargs):
        rng = np.random.default_rng(np.random.SeedSequence([integration_seed, trial_id]))
        history = rng.dirichlet(np.ones(6), size=(len(targets), particles, 14))
        return history, None

    def mock_result(self, task):
        _, fold, model, particles, seed = task
        return dict(model=model, fold=fold, particles=particles, integration_seed=seed,
                    nll_mean=1., top1=.5, predictions=3, trial_ids=np.array([32, 33]),
                    trial_lengths=np.array([2, 1]), trial_nll=np.array([2., 1.]),
                    probabilities=np.full((3, 14), 1 / 14), prediction_steps=np.array([1, 2, 1]),
                    ess_fraction=np.ones(3), ess_fraction_quantiles=np.ones(5),
                    seconds=.01, selection=1234)

    def run_gate(self, result_function=None, models=("R0",)):
        result_function = self.mock_result if result_function is None else result_function
        submitted = []
        self.figures = []

        def worker_result(task):
            result = result_function(task)
            result.setdefault("short_nll_mean", result["nll_mean"])
            result.setdefault("short_top1", result["top1"])
            return result

        def save_figure(fig, path):
            self.figures.append((fig, path))
            compare.plt.close(fig)

        def submit(function, task):
            submitted.append(task)
            future = Future()
            future.set_result(function(task))
            return future

        with patch.object(script, "check_one", side_effect=worker_result) as worker:
            with patch.object(script, "ProcessPoolExecutor") as executor:
                executor.return_value.__enter__.return_value.submit.side_effect = submit
                with patch.object(compare, "save", side_effect=save_figure):
                    with contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(script.main(["--study", str(self.study_path), "--fold", "F3",
                                                      "--models", *models, "--max-workers", "3"]), 0)
        self.assertEqual(executor.call_args.kwargs["max_workers"], 3)
        self.assertEqual(executor.call_args.kwargs["mp_context"].get_start_method(), "spawn")
        self.assertEqual(worker.call_count, len(submitted))
        output = joblib.load(self.root / "results/04_latent_belief/integration_check.joblib")
        return output, submitted


class CalibrationTaskTests(CalibrationFixture):
    def test_check_one_uses_a_only_and_preserves_trial_ids_and_integration_seed(self):
        with patch.object(script, "sample_perception_history", side_effect=self.sample) as sample:
            result = script.check_one(self.task(seed=993))
        self.selected.assert_called_once_with(self.study, "00_baseline", "R0", "F3")
        self.assertEqual(self.loader.call_args.args[2], "train")
        self.assertEqual([call.kwargs["trial_id"] for call in sample.call_args_list], [32, 33])
        self.assertTrue(all(call.kwargs["integration_seed"] == 993 for call in sample.call_args_list))
        self.assertTrue(all(call.kwargs["particles"] == 2 for call in sample.call_args_list))
        np.testing.assert_array_equal(result["trial_ids"], [32, 33])
        self.assertEqual(result["predictions"], 3)
        self.assertAlmostEqual(result["nll_mean"], result["trial_nll"].sum() / 3)
        self.assertEqual(result["short_nll_mean"], result["nll_mean"])
        self.assertEqual(result["short_top1"], result["top1"])
        self.assertEqual(list(self.root.rglob("*.joblib")), [])

    def test_sampled_trial_subset_is_fixed_across_models_particle_counts_and_seeds(self):
        self.data = self.make_data([[1]] * 105)
        with patch.object(script, "sample_perception_history", side_effect=self.sample):
            with patch.object(script, "predict", side_effect=lambda source, state: np.zeros((len(state["current"]), 14))):
                results = [script.check_one(self.task(kind, particles, seed))
                           for kind, particles, seed in (("R0", 1, 991), ("R1", 2, 992), ("R5", 3, 993))]
        for result in results:
            self.assertEqual(len(result["trial_ids"]), 100)
            np.testing.assert_array_equal(result["trial_ids"], results[0]["trial_ids"])
        self.assertEqual(len(np.unique(results[0]["trial_ids"])), 100)
        self.assertTrue(np.all(np.diff(results[0]["trial_ids"]) > 0))

    def test_r0_particle_policy_matches_actual_core_including_feature_normalization(self):
        for normalized in (False, True):
            with self.subTest(normalized=normalized):
                self.config = replace(self.config, normalize_features=normalized)
                calls = []

                def checked(logits, targets, **kwargs):
                    calls.append((logits.copy(), targets.copy()))
                    return latent.mixture_loss_gradient(logits, targets, **kwargs)

                with patch.object(script, "sample_perception_history", side_effect=self.sample):
                    with patch.object(script, "mixture_loss_gradient", side_effect=checked):
                        script.check_one(self.task())
                for row, (logits, targets) in zip((1, 2), calls):
                    history, _ = self.sample(self.data.value_indices[row], targets, self.config.prior, None,
                                             particles=2, integration_seed=991, trial_id=int(self.data.trial_ids[row]))
                    current = np.r_[0, targets[:-1]]
                    expected = np.array([[core.policy_logits(history[step, particle], int(current[step]),
                                                              self.geometry, self.config, self.params)
                                          for particle in range(2)] for step in range(len(targets))])
                    np.testing.assert_allclose(softmax(logits, axis=2), softmax(expected, axis=2), rtol=0, atol=1e-12)

    def test_optional_readout_flattens_step_then_particle_and_uses_predecision_current(self):
        with patch.object(script, "sample_perception_history", side_effect=self.sample):
            with patch.object(script, "predict", side_effect=lambda source, state: np.zeros((len(state["current"]), 14))) as predict:
                result = script.check_one(self.task("R5", 3))
        self.selected.assert_called_once_with(self.study, "01_readout", "R5", "F3")
        for row, call in zip((1, 2), predict.call_args_list):
            state = call.args[1]
            targets = self.data.fixations[row, :self.data.lengths[row]]
            history, _ = self.sample(self.data.value_indices[row], targets, self.config.prior, None,
                                     particles=3, integration_seed=991, trial_id=int(self.data.trial_ids[row]))
            np.testing.assert_array_equal(state["belief"], history.reshape(-1, 14, 6))
            np.testing.assert_array_equal(state["current"], np.repeat(np.r_[0, targets[:-1]], 3))
        self.assertAlmostEqual(result["nll_mean"], np.log(14))

    def test_longest_training_trial_is_diagnosed_even_when_longer_than_short_sample_limit(self):
        self.data = self.make_data([[1], [2, 5], list(range(1, 15)) * 2])
        with patch.object(script, "sample_perception_history", side_effect=self.sample) as sample:
            result = script.check_one(self.task())
        self.assertIn(33, [call.kwargs["trial_id"] for call in sample.call_args_list])
        np.testing.assert_array_equal(result["trial_ids"], [31, 32, 33])
        np.testing.assert_array_equal(result["trial_lengths"], [1, 2, 28])
        np.testing.assert_array_equal(result["prediction_steps"][-28:], np.arange(1, 29))
        self.assertAlmostEqual(result["stress_nll_mean"], result["trial_nll"][-1] / 28)
        hits = (result["probabilities"][-28:].argmax(1) == self.data.fixations[2, :28] - 1).mean()
        self.assertAlmostEqual(result["stress_top1"], hits)
        self.assertAlmostEqual(result["short_nll_mean"], result["trial_nll"][:2].sum() / 3)
        short_hits = (result["probabilities"][:3].argmax(1) == np.array([1, 2, 5]) - 1).mean()
        self.assertAlmostEqual(result["short_top1"], short_hits)
        self.assertEqual(result["ess_fraction"].shape, (31,))
        self.assertAlmostEqual(result["ess_fraction"][3], 1.)

    def test_full_source_and_hash_distinguish_same_seed_model_changes(self):
        with patch.object(script, "sample_perception_history", side_effect=self.sample):
            first = script.check_one(self.task())
            self.source = dict(self.source, selected_epoch=9, regularization=.001)
            second = script.check_one(self.task())
        self.assertEqual(first["selection"]["fit_seed"], second["selection"]["fit_seed"])
        self.assertNotEqual(first["selection_hash"], second["selection_hash"])
        self.assertEqual(second["selection"], self.source)
        self.assertEqual(second["selection_hash"], joblib.hash(self.source))

    def test_result_contains_aligned_probabilities_steps_and_predecision_ess(self):
        with patch.object(script, "sample_perception_history", side_effect=self.sample):
            result = script.check_one(self.task())
        self.assertIn("probabilities", result)
        self.assertIn("ess_fraction", result)
        self.assertIn("prediction_steps", result)
        self.assertEqual(result["probabilities"].shape, (result["predictions"], 14))
        self.assertEqual(result["ess_fraction"].shape, (result["predictions"],))
        np.testing.assert_array_equal(result["prediction_steps"], [1, 2, 1])
        np.testing.assert_allclose(result["ess_fraction"][[0, 2]], 1., rtol=0, atol=1e-12)

    def test_no_eligible_predictions_has_clear_error_instead_of_zero_division(self):
        self.data = self.make_data([[], []])
        with self.assertRaises(ValueError):
            script.check_one(self.task())
        self.data = self.make_data([list(range(1, 15))])
        with patch.object(script, "sample_perception_history", side_effect=self.sample):
            result = script.check_one(self.task())
        self.assertIsNone(result["short_nll_mean"])
        self.assertIsNone(result["short_top1"])
        self.assertTrue(np.isfinite(result["stress_nll_mean"]))


class CalibrationGateTests(CalibrationFixture):
    def test_worker_grid_is_four_particle_counts_five_seeds_per_model_and_never_loads_d(self):
        output, tasks = self.run_gate(models=("R0", "R1"))
        self.assertEqual(len(tasks), 40)
        self.assertEqual({(t[2], t[3], t[4]) for t in tasks},
                         {(m, k, s) for m in ("R0", "R1") for k in (64, 256, 1024, 4096) for s in range(991, 996)})
        self.loader.assert_not_called()
        self.assertEqual(output["study"], self.study)
        self.assertEqual(output["code_commit"], "synthetic-commit")
        self.assertTrue(all(row["passed"] for row in output["gate"]))

    def test_top1_guard_is_point_two_percentage_points_not_two_percent(self):
        def results(task):
            result = self.mock_result(task)
            if task[3] == 64:
                result["top1"] += .003
            return result

        output, _ = self.run_gate(results)
        by_particles = {row["particles"]: row for row in output["gate"]}
        self.assertFalse(by_particles[64]["passed"])
        self.assertTrue(by_particles[256]["passed"])

    def test_reference_top1_instability_blocks_smaller_particle_gate(self):
        def results(task):
            result = self.mock_result(task)
            if task[3] == 4096:
                result["top1"] = [.4, .6, .5, .5, .5][task[4] - 991]
            return result

        output, _ = self.run_gate(results)
        self.assertTrue(all(not row["passed"] for row in output["gate"]))

    def test_reference_nll_variability_blocks_all_particle_counts(self):
        def results(task):
            result = self.mock_result(task)
            if task[3] == 4096:
                result["nll_mean"] += [-.003, .003, 0., 0., 0.][task[4] - 991]
            return result

        output, _ = self.run_gate(results)
        self.assertTrue(all(not row["passed"] for row in output["gate"]))

    def test_longest_trial_nll_and_top1_errors_cannot_hide_in_overall_means(self):
        for field in ("stress_nll_mean", "stress_top1"):
            with self.subTest(field=field):
                def results(task):
                    result = self.mock_result(task)
                    result.update(stress_nll_mean=1., stress_top1=.5)
                    if task[3] == 64:
                        result[field] += .003
                    return result

                output, _ = self.run_gate(results)
                by_particles = {row["particles"]: row for row in output["gate"]}
                self.assertFalse(by_particles[64]["passed"])
                self.assertTrue(by_particles[256]["passed"])
                error = "stress_nll_error" if field == "stress_nll_mean" else "stress_top1_error"
                self.assertAlmostEqual(by_particles[64][error], .003)

    def test_unstable_longest_trial_reference_blocks_all_particle_counts(self):
        for field in ("stress_nll_mean", "stress_top1"):
            with self.subTest(field=field):
                def results(task):
                    result = self.mock_result(task)
                    result.update(stress_nll_mean=1., stress_top1=.5)
                    if task[3] == 4096:
                        result[field] += [-.003, .003, 0., 0., 0.][task[4] - 991]
                    return result

                output, _ = self.run_gate(results)
                self.assertTrue(all(not row["passed"] for row in output["gate"]))

    def test_step_probability_error_and_ess_plot_are_not_replaced_by_global_metrics(self):
        def results(task):
            result = self.mock_result(task)
            if task[3] == 64:
                result["probabilities"][1, 1] += .02
                result["probabilities"][1, 2] -= .02
                result["ess_fraction"][1] = .25
            return result

        output, _ = self.run_gate(results)
        by_particles = {row["particles"]: row for row in output["gate"]}
        self.assertAlmostEqual(by_particles[64]["probability_max_error"], .02)
        self.assertAlmostEqual(by_particles[256]["probability_max_error"], 0.)
        fig = next(fig for fig, path in self.figures if path.name == "integration_ess_by_step.png")
        line = next(line for line in fig.axes[0].lines if line.get_label() == "M=64 median")
        np.testing.assert_array_equal(line.get_xdata(), [1, 2])
        np.testing.assert_allclose(line.get_ydata(), [1., .25])

    def test_short_sample_error_cannot_be_diluted_by_appending_longest_trial(self):
        cases = (
            ("short_nll_mean", 64, [.003] * 5),
            ("short_top1", 64, [.003] * 5),
            ("short_nll_mean", 64, [.0016, -.0016, .0016, -.0016, 0.]),
            ("short_nll_mean", 4096, [.0016, -.0016, .0016, -.0016, 0.]),
            ("short_top1", 4096, [.003, -.003, 0., 0., 0.]),
            ("short_nll_mean", None, None),
        )
        for field, particles, offsets in cases:
            with self.subTest(field=field, particles=particles, offsets=offsets):
                def results(task):
                    result = self.mock_result(task)
                    result.update(short_nll_mean=1., short_top1=.5, stress_nll_mean=1., stress_top1=.5)
                    if offsets is None:
                        result.update(short_nll_mean=None, short_top1=None)
                    elif task[3] == particles:
                        result[field] += offsets[task[4] - 991]
                    return result

                output, _ = self.run_gate(results)
                by_particles = {row["particles"]: row for row in output["gate"]}
                self.assertFalse(by_particles[64]["passed"])
                if particles == 64:
                    self.assertTrue(by_particles[256]["passed"])
                else:
                    self.assertTrue(all(not row["passed"] for row in output["gate"]))
                if offsets is None:
                    self.assertTrue(np.isinf(by_particles[64]["short_nll_error"]))


class CalibrationCausalityTests(CalibrationFixture):
    def test_sampled_policy_mixture_is_causal_and_satisfies_joint_probability_identity(self):
        kernels = latent.prepare_observation_kernels(self.geometry, self.config, self.params)
        values = np.arange(14) % 6

        def forward(targets):
            history, _ = latent.sample_perception_history(values, targets, self.config.prior, kernels,
                                                          particles=3, integration_seed=992, trial_id=73)
            current = np.r_[0, targets[:-1]]
            logits = np.array([[core.policy_logits(history[t, m], int(current[t]), self.geometry,
                                                   self.config, self.params) for m in range(3)]
                               for t in range(len(targets))])
            return history, logits, latent.mixture_loss_gradient(logits, targets, accuracy_lambda=0.)

        targets = np.array([1, 3, 1])
        history, logits, result = forward(targets)
        changed_history, _, changed = forward(np.array([1, 14, 2]))
        np.testing.assert_array_equal(history[:2], changed_history[:2])
        np.testing.assert_array_equal(result[2][:2], changed[2][:2])
        np.testing.assert_array_equal(result[4][:2], changed[4][:2])
        _, _, prefix = forward(targets[:2])
        np.testing.assert_array_equal(result[2][:2], prefix[2])
        log_policy = logits - logsumexp(logits, axis=2, keepdims=True)
        log_joint = log_policy[np.arange(3), :, targets - 1].sum(axis=0)
        self.assertAlmostEqual(result[1], np.log(3) - logsumexp(log_joint), places=12)
        self.assertAlmostEqual(result[0], result[1])
        self.assertAlmostEqual(result[4][0], 3.)


if __name__ == "__main__":
    unittest.main()
