from __future__ import annotations

import contextlib
import copy
import io
import tempfile
import unittest
from unittest.mock import patch
from dataclasses import asdict, replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from PIL import Image

from scripts.descriptive.categorical import plot_diagnostics as plot
from scripts.descriptive.categorical.fit_multiseed import load_data
from test_categorical_model import _configuration
from uncertainty.categorical import CategoricalParams, parse_model_config, run_model
from uncertainty.task import make_geometry


class CategoricalPlotTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = _configuration()
        self.config["model"].update(switch_mode="exponential", switch_center=2.66,
                                    switch_tau=1.762726437)
        self.geometry = make_geometry(1.0)
        self.model = parse_model_config(self.config["model"])
        self.params = CategoricalParams(.85, .35, 1.2, .8, 1.1, .3, .2, -.1, (.1, -.2, .05), .15)
        frame = pd.DataFrame({
            "trial_uid": [11, 12, 13],
            "node_values": [tuple(np.resize(np.arange(1, 7), 14))] * 3,
            "fixation_seq": [(1, 3, 7), (2,), ()],
            "chosen_path": [(1, 3, 7)] * 3,
            "optimal_path": [(1, 3, 7)] * 3,
            "choice_valid": [True] * 3,
        })
        joblib.dump(frame, self.root / "Example.joblib")
        self.data = load_data(self.root / "Example.joblib", self.geometry, self.model)
        self.run = run_model(self.data, self.geometry, self.model, self.params)
        self.payload = {
            "schema_version": "categorical-exploration-v4-accuracy", "dataset": "Example",
            "fit_seed": 1234, "trial_ids": self.data.trial_ids, "config": self.config,
            "fit_result": {"params": asdict(self.params), "score": asdict(self.run.score),
                           "free_parameter_names": tuple(self.config["fit"]["parameters"])},
        }

    def test_selection_uses_first_jump_and_can_select_only_one(self):
        def records(losses):
            return [{"fit_result": {"score": {"exploration_nll": loss}}} for loss in losses]
        self.assertEqual(len(plot._select_first_basin(records([10, 10.1, 10.2, 30, 30.1, 100, 100.1]))), 3)
        self.assertEqual(len(plot._select_first_basin(records([40, 54, 54.1, 54.2, 54.3]))), 1)
        self.assertEqual(len(plot._select_first_basin(records([10, 10.1, 10.2]))), 3)

    def test_regularized_selection_uses_objective_not_raw_nll(self):
        records = [{"fit_result": {"score": {"exploration_nll": nll},
                                  "regularization_penalty": penalty}}
                   for nll, penalty in [(1, 49), (10, 0), (10.1, 0), (10.2, 0)]]
        selected = plot._select_first_basin(records)
        self.assertEqual([plot._nll(r) for r in selected], [10, 10.1, 10.2])

    def test_accuracy_selection_includes_penalty(self):
        records = [{"fit_result": {"score": {"exploration_nll": nll}, "accuracy_penalty": penalty}}
                   for nll, penalty in [(1., 49.), (10., 0.), (10.1, 0.), (10.2, 0.)]]
        del records[1]["fit_result"]["accuracy_penalty"]
        selected = plot._select_first_basin(records)
        self.assertEqual([plot._nll(r) for r in selected], [10., 10.1, 10.2])

    def test_replay_alignment_accuracy_and_uncertainty(self):
        metrics = plot.replay_metrics([self.payload], self.data, self.geometry, self.model)
        np.testing.assert_array_equal(metrics["step_count"], [2, 1, 1])
        np.testing.assert_array_equal(metrics["node_counts"], [1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(metrics["state_count"], [3, 3, 2, 1, 1])
        active = np.arange(3)[None, :] < self.data.lengths[:, None]
        correct = np.argmax(self.run.fixation_probabilities[active], axis=1) + 1 == self.data.fixations[active]
        self.assertEqual(metrics["overall_accuracy"][0], correct.mean())
        probabilities = self.run.fixation_probabilities[active]
        targets = self.data.fixations[active] - 1
        hit = probabilities.max(axis=1) - probabilities[np.arange(len(targets)), targets] <= .05
        self.assertEqual(metrics["overall_set"][0], hit.mean())
        self.assertAlmostEqual(np.average(metrics["set_accuracy"][0], weights=metrics["step_count"]), hit.mean())
        weighted_nll = (metrics["step_nll"][0] * metrics["step_count"]).sum()
        self.assertAlmostEqual(weighted_nll, self.run.score.exploration_nll, places=10)

    def test_prediction_plot_shows_observed_node_shares_and_counts(self):
        metrics = plot.replay_metrics([self.payload, self.payload], self.data, self.geometry, self.model)
        self.assertEqual(metrics["node_counts"].sum(), 4)
        with patch.object(plot, "_save") as save:
            plot.plot_predictions(metrics, self.root, "Example", "Test")
        figure = save.call_args.args[0]
        self.addCleanup(plot.plt.close, figure)
        axis = figure.axes[2]
        np.testing.assert_allclose([bar.get_height() for bar in axis.patches], metrics["node_counts"] / 4)
        np.testing.assert_array_equal(axis.get_xticks(), np.arange(1, 15))
        self.assertEqual(axis.get_ylabel(), "Share of all fixations")
        self.assertEqual([text.get_text() for text in axis.texts],
                         ["25.0%\n(1)" if n else "0.0%\n(0)" for n in metrics["node_counts"]])
        accuracy_axis = figure.axes[0]
        for line, key, overall in zip(accuracy_axis.lines[:3],
                                     ("accuracy", "top2_accuracy", "set_accuracy"),
                                     ("overall_accuracy", "overall_top2", "overall_set")):
            np.testing.assert_allclose(line.get_ydata(), metrics[key].mean(axis=0))
            self.assertIn(f"{metrics[overall].mean():.2%}", line.get_label())
        self.assertIn("gap <= 0.05", accuracy_axis.lines[2].get_label())

    def test_set_accuracy_uses_gap_including_boundary_not_absolute_probability(self):
        probabilities = self.run.fixation_probabilities.copy()
        active = np.arange(probabilities.shape[1])[None, :] < self.data.lengths[:, None]
        targets = self.data.fixations[active] - 1
        rows = np.empty((4, 14))
        for index, (target, true_probability) in enumerate(zip(targets, (.45, .449, .5, .45))):
            rows[index] = (1. - .5 - true_probability) / 12
            rows[index, target] = true_probability
            rows[index, (target + 1) % 14] = .5
        probabilities[active] = rows
        nll = -np.log(rows[np.arange(4), targets]).sum()
        run = replace(self.run, fixation_probabilities=probabilities,
                      score=replace(self.run.score, exploration_nll=nll))
        payload = copy.deepcopy(self.payload)
        payload["fit_result"]["score"]["exploration_nll"] = nll
        with patch.object(plot, "run_model", return_value=run):
            metrics = plot.replay_metrics([payload], self.data, self.geometry, self.model)
        self.assertEqual(metrics["overall_set"][0], .75)
        np.testing.assert_array_equal(metrics["set_accuracy"][0], [1., 0., 1.])

    def test_normalization_legacy_and_normalized_replay(self):
        legacy = copy.deepcopy(self.payload)
        legacy["config"]["model"].pop("normalize_features", None)
        metrics = plot.replay_metrics([legacy, self.payload], self.data, self.geometry, self.model)
        np.testing.assert_array_equal(metrics["replay_nll"], [self.run.score.exploration_nll] * 2)
        normalized = copy.deepcopy(self.payload)
        normalized["config"]["model"]["normalize_features"] = True
        model = parse_model_config(normalized["config"]["model"])
        run = run_model(self.data, self.geometry, model, self.params)
        normalized["fit_result"]["score"] = asdict(run.score)
        metrics = plot.replay_metrics([normalized], self.data, self.geometry, model)
        self.assertAlmostEqual(metrics["replay_nll"][0], run.score.exploration_nll, places=12)
        joblib.dump(legacy, self.root / "raw.joblib")
        joblib.dump(normalized, self.root / "normalized.joblib")
        # The processed-data file is not a fit, so remove it from this result-only directory.
        (self.root / "Example.joblib").unlink()
        with self.assertRaisesRegex(ValueError, "Mixed normalize_features"):
            plot._load_results(self.root)

    def test_best_fit_belief_metrics_use_trial_paths_and_bootstrap(self):
        chosen, optimal = plot._load_trial_paths(self.root / "Example.joblib", self.data.trial_ids)
        metrics = plot.belief_metrics(self.run, self.data, chosen, optimal)
        self.assertEqual(metrics["chosen_mean"].shape, (5, 3))
        self.assertEqual(metrics["optimal_mean"].shape, (5, 3))
        self.assertEqual(metrics["node_mean"].shape, (5, 14))
        np.testing.assert_allclose(metrics["terminal_mean"].sum(axis=1), 1)
        self.assertTrue(np.all(metrics["overall_low"] <= metrics["overall_mean"]))
        self.assertTrue(np.all(metrics["overall_mean"] <= metrics["overall_high"]))
        np.testing.assert_allclose(metrics["chosen_mean"], metrics["optimal_mean"])
        np.testing.assert_allclose(metrics["node_mean"][0], 1.0)
        np.testing.assert_allclose(metrics["node_mean"][2],
                                   self.run.uncertainty_trajectory[:2, 2].mean(axis=0))
        with patch.object(plot, "run_model", wraps=run_model) as replay:
            combined = plot.replay_metrics([self.payload], self.data, self.geometry,
                                           self.model, (chosen, optimal))
        self.assertEqual(replay.call_count, 1)
        for name in metrics:
            np.testing.assert_allclose(combined["beliefs"][name], metrics[name])

    def test_replay_rejects_mismatched_ids_and_saved_nll(self):
        for key in ("ids", "nll"):
            payload = copy.deepcopy(self.payload)
            if key == "ids":
                payload["trial_ids"] = np.array([99, 98, 97])
            else:
                payload["fit_result"]["score"]["exploration_nll"] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                plot.replay_metrics([payload], self.data, self.geometry, self.model)

    def test_single_seed_has_no_uncertainty_band(self):
        figure, axis = plot.plt.subplots()
        plot._seed_line(axis, np.arange(3), np.array([[1., 2., 3.]]), "single")
        self.assertEqual(len(axis.collections), 0)
        plot.plt.close(figure)

    def test_old_observation_model_results_cannot_be_replayed(self):
        payload = copy.deepcopy(self.payload)
        payload["schema_version"] = "categorical-exploration-v1"
        payload["fit_result"]["score"]["exploration_nll"] += 100
        directory = self.root / "old"
        directory.mkdir()
        joblib.dump(payload, directory / "fit.joblib")
        with self.assertRaises(ValueError):
            plot._load_results(directory)
        with self.assertRaises(ValueError):
            plot.replay_metrics([payload], self.data, self.geometry, self.model)
        payload["schema_version"] = "categorical-exploration-v2-entropy"
        joblib.dump(payload, directory / "fit.joblib")
        with self.assertRaises(ValueError):
            plot._load_results(directory)

    def test_old_static_switch_replays_but_cannot_mix_with_dynamic(self):
        payload = copy.deepcopy(self.payload)
        for field in ("switch_mode", "switch_center", "switch_tau"):
            payload["config"]["model"].pop(field)
        model = parse_model_config(payload["config"]["model"])
        old = run_model(self.data, self.geometry, model, self.params)
        payload["fit_result"]["score"] = asdict(old.score)
        directory = self.root / "switch_results"
        directory.mkdir()
        joblib.dump(payload, directory / "static.joblib")
        loaded = plot._load_results(directory)
        metrics = plot.replay_metrics(loaded, self.data, self.geometry, model)
        self.assertAlmostEqual(metrics["replay_nll"][0], old.score.exploration_nll, delta=1e-8)
        joblib.dump(self.payload, directory / "dynamic.joblib")
        with self.assertRaisesRegex(ValueError, "Mixed switch"):
            plot._load_results(directory)

    def test_cli_writes_all_diagnostics_for_selected_results(self):
        directory = self.root / "results" / "Example"
        directory.mkdir(parents=True)
        joblib.dump(self.payload, directory / "Example_seed-1234.joblib")
        # Deliberately unreplayable discarded fits prove they are not included in any plot.
        for index in range(1, 5):
            payload = copy.deepcopy(self.payload)
            payload["fit_seed"] = 1234 + index
            payload["fit_result"]["score"]["exploration_nll"] += 20 + index * .1
            joblib.dump(payload, directory / f"Example_seed-{1234 + index}.joblib")
        output = self.root / "figs"
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            self.assertEqual(plot.main(["--datasets", "Example", "--results-dir", str(self.root / "results"),
                                        "--data-dir", str(self.root), "--output-dir", str(output)]), 0)
        self.assertIn("selected seeds = [1234]", stdout.getvalue())
        files = list(output.rglob("*.*"))
        self.assertEqual(len(files), 5)
        for path in files:
            self.assertEqual(path.suffix, ".png")
            with Image.open(path) as image:
                self.assertGreater(image.width, 1500)
                self.assertGreaterEqual(image.height, 850)
                self.assertGreater(np.asarray(image).std(), 1)

    def test_dynamic_switch_adds_switch_diagnostics(self):
        payload = copy.deepcopy(self.payload)
        payload["config"]["model"].update({
            "switch_mode": "exponential", "switch_center": 2.66, "switch_tau": 1.762726437,
        })
        model = parse_model_config(payload["config"]["model"])
        run = run_model(self.data, self.geometry, model, self.params)
        payload["fit_result"]["score"] = asdict(run.score)
        directory = self.root / "dynamic_results" / "Example"
        directory.mkdir(parents=True)
        joblib.dump(payload, directory / "Example_seed-1234.joblib")
        output = self.root / "dynamic_figs"
        self.assertEqual(plot.main([
            "--datasets", "Example", "--results-dir", str(self.root / "dynamic_results"),
            "--data-dir", str(self.root), "--output-dir", str(output),
        ]), 0)
        self.assertTrue((output / "Example" / "dynamic_switch_diagnostics.png").exists())
        self.assertEqual(len(list((output / "Example").glob("*.png"))), 5)

    def test_first_bias_compatibility_and_parameter_plot(self):
        legacy = copy.deepcopy(self.payload)
        legacy["config"]["model"].pop("separate_first_biases", None)
        for name in list(legacy["fit_result"]["params"]):
            if name.startswith("beta_first_"):
                del legacy["fit_result"]["params"][name]
        explicit = copy.deepcopy(legacy)
        explicit["config"]["model"]["separate_first_biases"] = False
        metrics = plot.replay_metrics([legacy, explicit], self.data, self.geometry, self.model)
        np.testing.assert_array_equal(metrics["replay_nll"], [self.run.score.exploration_nll] * 2)
        payload = copy.deepcopy(legacy)
        payload["config"]["model"]["separate_first_biases"] = True
        params = replace(self.params, beta_first_distance=.2, beta_first_side=.3,
                         beta_first_vertical=-.1, beta_first_class=(.1, .2, .3))
        model = parse_model_config(payload["config"]["model"])
        run = run_model(self.data, self.geometry, model, params)
        payload["fit_result"].update(params=asdict(params), score=asdict(run.score))
        names = ("beta_first_distance", "beta_first_side", "beta_first_vertical",
                 "beta_first_class1", "beta_first_class2", "beta_first_class3")
        payload["fit_result"]["free_parameter_names"] += names
        payload["config"]["fit"]["parameters"].update({n: {"bounds": [-10., 10.]} for n in names})
        self.assertEqual(plot._params(payload), params)
        self.assertEqual(plot._flat_params(payload)["beta_first_class3"], .3)
        plot.replay_metrics([payload], self.data, self.geometry, model)
        with patch.object(plot, "_save", wraps=plot._save) as save:
            plot.plot_parameters([payload], self.root, "Example", "one seed")
        figure = save.call_args.args[0]
        labels = [label.get_text() for ax in figure.axes for label in ax.get_yticklabels()]
        self.assertTrue(any(label.startswith("First:") for label in labels))
        self.assertTrue(any(label.startswith("Later:") for label in labels))
        with Image.open(self.root / "parameter_diagnostics.png") as image:
            image.verify()
        directory = self.root / "mixed_first"
        directory.mkdir()
        joblib.dump(legacy, directory / "old.joblib")
        joblib.dump(payload, directory / "new.joblib")
        with self.assertRaisesRegex(ValueError, "Mixed separate_first_biases"):
            plot._load_results(directory)

if __name__ == "__main__":
    unittest.main()
