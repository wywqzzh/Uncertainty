"""Stage 2 sidecar checks using only synthetic fits and synthetic trials."""

from contextlib import ExitStack, redirect_stderr, redirect_stdout
from copy import deepcopy
from dataclasses import asdict, replace
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.descriptive.sequence.attention import plot
from scripts.descriptive.sequence.evaluation import metrics
from uncertainty.categorical import CategoricalParams, parse_model_config, prepare_data, run_model
from uncertainty.task import make_geometry, prepare_trials


class AttentionPlotTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.addCleanup(plot.plt.close, "all")
        self.root = Path(temporary.name)
        self.stage = self.root / "02_attention"
        self.anchor = self.root / "01_joint/joint-c03"
        self.config = yaml.safe_load((ROOT / "scripts/descriptive/sequence/configs/attention.yaml").read_text())
        self.geometry = make_geometry(1.)
        self.model = parse_model_config(self.config["model"])
        self.params = CategoricalParams(
            q_near=.8, a_far=.2, gamma=2., beta_value=.1, beta_uncertainty=-.2,
            beta_distance=.3, beta_side=.4, beta_switch=.5, beta_class=(.1, .2, .3),
            beta_tree=.6, beta_descendant=.7, beta_ancestor=.8, beta_same_level=.9,
            beta_vertical_left=1., beta_vertical_right=1.1,
            choice_beta_value=1.2, choice_beta_uncertainty=-1.3,
            attention_retention=.6, attention_bias=2., choice_attention_bias=1.,
        )
        self.data = SimpleNamespace(
            trial_count=6, max_fixations=4, lengths=np.array([4, 2, 1, 3, 0, 2]),
            fixations=np.array([[1, 3, 4, 7], [2, 5, 0, 0], [8, 0, 0, 0],
                                [9, 10, 11, 0], [0, 0, 0, 0], [14, 12, 0, 0]]),
            trial_ids=np.arange(10, 70, 10), chosen_paths=self.geometry.paths[:6],
        )
        prior = np.full((6, 4, 8), 1 / 8)
        posterior = np.zeros((6, 4, 8))
        posterior[:, :, 3] = 1.
        self.run = SimpleNamespace(
            attention_prior=prior, attention_posterior=posterior,
            fixation_probabilities=np.full((6, 4, 14), 1 / 14),
            choice_probabilities=np.full((6, 8), 1 / 8),
            choice_log_probabilities=np.full((6, 8), -np.log(8)),
            score=SimpleNamespace(exploration_nll=float(self.data.lengths.sum() * np.log(14))),
        )
        self.summary = metrics(self.run, self.data, self.geometry, ["validation-session"] * 6)
        self.split = {"dataset": "synthetic", "train_sessions": ["train-session"],
                      "validation_sessions": ["validation-session"], "test_sessions": ["synthetic-test"]}

    def payload(self, seed=1, objective=10., validation=3., attention=True):
        config = deepcopy(self.config)
        config["model"]["path_attention"] = attention
        values = deepcopy(self.summary)
        values["selection_score"] = validation
        return {"schema_version": "categorical-sequence-v1", "dataset": "synthetic",
                "fit_seed": seed, "config": config, "evaluation_config": deepcopy(config),
                "evaluation_params": asdict(self.params), "split": deepcopy(self.split),
                "fit_result": {"objective_value": objective, "success": True},
                "train": deepcopy(self.summary), "validation": values}

    def write(self, payload, setting="attention"):
        base = self.anchor if setting == plot.ANCHOR else self.stage / setting
        path = base / "data/synthetic" / f"synthetic_seed-{payload['fit_seed']}.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(payload, path)
        return path

    def comparison(self):
        self.write(self.payload(attention=False), plot.ANCHOR)
        self.write(self.payload(), "attention-iid")
        self.write(self.payload())

    def args(self):
        return ["--result-dir", str(self.stage), "--anchor-dir", str(self.anchor)]

    def test_selection_all_finite_and_joint_helper_reuse(self):
        self.comparison()
        for seed, objective in enumerate([10., 10.1, 10.2, 50., 50.1, 50.2], 1):
            self.write(self.payload(seed, objective, 4. - seed / 10))
        self.write(self.payload(7, np.inf, 0.))
        self.write(self.payload(8, 1., np.nan))
        with ExitStack() as stack:
            replay = stack.enter_context(patch.object(plot.joint, "replay_selected"))
            attention = stack.enter_context(patch.object(plot, "replay_attention"))
            parameters = stack.enter_context(patch.object(plot, "plot_attention_parameters"))
            stack.enter_context(patch.object(plot.joint, "plot_parameters"))
            stack.enter_context(redirect_stdout(StringIO()))
            self.assertEqual(plot.main(self.args()), 0)
        self.assertEqual(replay.call_count, 2)
        self.assertEqual(attention.call_count, 2)
        call = next(call for call in parameters.call_args_list if call.args[2] == "attention")
        self.assertEqual([result["fit_seed"] for result in call.args[0]], [1, 2, 3])
        self.assertEqual(call.args[1]["fit_seed"], 6)
        self.assertTrue((self.stage / "figs/comparison/attention_comparison.png").is_file())
        self.assertTrue((self.stage / "figs/comparison/step_comparison.png").is_file())
        self.assertTrue((self.stage / "figs/comparison/attention_error_types.png").is_file())
        self.assertFalse(list(self.anchor.rglob("*.png")))

    def test_error_types_use_second_step_and_full_observed_node_denominators(self):
        selected = {name: {"fit_seed": seed} for seed, name in
                    enumerate((plot.ANCHOR, "attention-iid", "attention"), 1)}
        for main in selected.values():
            for subset, scale in (("train", 1), ("validation", 2)):
                confusion = np.zeros((14, 14), dtype=int)
                confusion[2, [2, 3, 6]] = [6, 3, 1]
                confusion[4, [4, 5]] = [15, 5]
                confusion[9, [9, 8]] = [8, 2]
                confusion[3, 2] = 100  # Transposed cells must not enter 3 -> 4.
                main[subset] = {"step_count": np.array([50, 8]) * scale,
                                "step_top1": [1., .25 * scale], "step_top2": [1., .375 * scale],
                                "confusion": confusion * scale}
        with patch.object(plot, "load_subset", side_effect=AssertionError("No data loading")), \
                patch.object(plot, "run_model", side_effect=AssertionError("No replay")), \
                patch.object(plot.joint, "save_figure") as save:
            plot.plot_attention_error_types(selected, "synthetic", self.root)
        figure = save.call_args.args[0]
        for row, scale in enumerate((1, 2)):
            for column, (rate, n) in enumerate(zip((.25 * scale, .375 * scale, .3, .25, .2),
                                                   (8 * scale, 8 * scale, 10 * scale, 20 * scale, 10 * scale))):
                axis = figure.axes[row * 5 + column]
                np.testing.assert_allclose([bar.get_height() for bar in axis.patches], [rate] * 3)
                self.assertEqual([text.get_text() for text in axis.texts], [f"{rate:.1%}\nn={n}"] * 3)
                self.assertIn(("TRAIN", "VALIDATION")[row], axis.get_title())
        self.assertEqual(save.call_args.args[1], self.root / "attention_error_types.png")

    def test_error_types_no_support_is_missing_not_zero(self):
        payload = self.payload()
        for subset in ("train", "validation"):
            payload[subset].update(step_count=np.array([1]), step_top1=np.array([1.]),
                                   step_top2=np.array([1.]), confusion=np.zeros((14, 14), dtype=int))
            payload[subset]["confusion"][2, 2] = 7
        with patch.object(plot.joint, "save_figure") as save:
            plot.plot_attention_error_types({"attention": payload}, "synthetic", self.root)
        for row in range(2):
            for column in range(5):
                axis = save.call_args.args[0].axes[row * 5 + column]
                if column == 2:
                    self.assertEqual(axis.patches[0].get_height(), 0.)
                    self.assertEqual(axis.texts[0].get_text(), "0.0%\nn=7")
                else:
                    self.assertTrue(np.isnan(axis.patches[0].get_height()))
                    self.assertEqual(axis.texts[0].get_text(), "N/A\nn=0")

    def test_defaults_are_current_stage_and_anchor(self):
        with patch.object(plot.joint, "discover_results", side_effect=ValueError("stop")) as discover:
            with self.assertRaisesRegex(ValueError, "stop"):
                plot.main([])
        self.assertEqual(discover.call_args.args, (ROOT / "exploration/categorical_sequence/02_attention", plot.SETTINGS))
        with patch.object(plot.joint, "discover_results", side_effect=[{}, ValueError("stop")]) as discover:
            with self.assertRaisesRegex(ValueError, "stop"):
                plot.main([])
        self.assertEqual(discover.call_args.args, (ROOT / "exploration/categorical_sequence/01_joint/joint-c03", [plot.ANCHOR]))

    def test_mismatched_split_or_trials_rejected_before_replay(self):
        self.comparison()
        for change in ("split", "trial_ids", "sessions", "trial_prediction_count"):
            invalid = self.payload()
            if change == "split":
                invalid["split"]["validation_sessions"] = ["different"]
            else:
                invalid["validation"][change] = np.array([-1])
            self.write(invalid)
            with patch.object(plot, "replay_attention") as replay, patch.object(plot.joint, "replay_selected") as generic:
                with self.assertRaisesRegex(ValueError, "different"):
                    plot.main(self.args())
                replay.assert_not_called()
                generic.assert_not_called()

    def test_test_subset_rejected_before_loading(self):
        with patch.object(plot, "load_subset") as load:
            with self.assertRaisesRegex(ValueError, "only validation"):
                plot.replay_attention(self.payload(), "attention", self.root, "test")
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                plot.main(["--subset", "test"])
            self.assertEqual(error.exception.code, 2)
            load.assert_not_called()

    def test_fixed_five_trials_ignore_labels_and_row_order(self):
        indices = plot.fixed_trials(self.data)
        self.assertEqual(len(indices), 5)
        self.assertEqual(len(set(indices)), 5)
        altered = deepcopy(self.data)
        altered.chosen_paths[:] = self.geometry.paths[7]
        np.testing.assert_array_equal(plot.fixed_trials(altered), indices)
        altered.trial_ids = altered.trial_ids[::-1]
        np.testing.assert_array_equal(altered.trial_ids[plot.fixed_trials(altered)], self.data.trial_ids[indices])

    def test_state_shape_probability_validation_and_padding(self):
        prior, posterior = plot.attention_states(self.run, self.data)
        self.assertTrue(np.isnan(prior[4]).all())
        self.assertTrue(np.isnan(posterior[1, 2:]).all())
        np.testing.assert_allclose(plot.normalized_entropy(prior)[0], 1.)
        np.testing.assert_allclose(plot.normalized_entropy(posterior)[0], 0.)
        for invalid, message in ((None, "must expose"), (np.zeros((6, 6, 8)), "shape"),
                                 (np.zeros((6, 4, 8)), "distributions"),
                                 (np.full((6, 4, 8), np.nan), "distributions")):
            run = deepcopy(self.run)
            run.attention_prior = invalid
            with self.assertRaisesRegex(ValueError, message):
                plot.attention_states(run, self.data)

    def test_parameter_distributions_exclude_main_outside_basin(self):
        basin = [self.payload(1), self.payload(2)]
        selected = self.payload(3, 50.)
        selected["evaluation_params"]["attention_bias"] = 9.
        basin[1]["evaluation_params"]["attention_bias"] = 3.
        with patch.object(plot.joint, "save_figure") as save:
            plot.plot_attention_parameters(basin, selected, "attention", self.root)
        figure = save.call_args.args[0]
        for axis in figure.axes[:3]:
            self.assertEqual(sum(bar.get_height() for bar in axis.patches), 2)
        np.testing.assert_allclose(figure.axes[3].collections[0].get_offsets()[:, 1], [2., 3.])
        self.assertIn("not added", save.call_args.args[2])

    def test_iid_fixed_retention_is_labeled_not_treated_as_correlation(self):
        payload = self.payload()
        payload["config"]["fit"]["parameters"]["attention_retention"] = {"fixed": 0.}
        payload["evaluation_params"]["attention_retention"] = 0.
        with patch.object(plot.joint, "save_figure") as save:
            plot.plot_attention_parameters([payload], payload, "attention-iid", self.root)
        figure = save.call_args.args[0]
        self.assertIn("fixed = 0", figure.axes[0].get_title())
        self.assertIn("undefined", figure.axes[3].get_title())
        np.testing.assert_allclose(figure.axes[3].collections[0].get_offsets()[:, 0], [0.])

    def test_trajectory_geometry_actual_steps_and_observed_nodes(self):
        states = plot.attention_states(self.run, self.data)
        with patch.object(plot.joint, "save_figure") as save:
            plot.plot_attention_trajectories(states, self.data, self.geometry, "VALIDATION", self.root)
        figure = save.call_args.args[0]
        indices = plot.fixed_trials(self.data)
        for row, trial in enumerate(indices):
            length = self.data.lengths[trial]
            axes = figure.axes[row * 3:row * 3 + 3]
            if not length:
                self.assertFalse(axes[0].axison)
                continue
            self.assertIn("Prior BEFORE", axes[0].get_title())
            self.assertIn("Posterior AFTER", axes[1].get_title())
            labels = [tick.get_text() for tick in axes[0].get_yticklabels()]
            self.assertEqual(labels, ["-".join(map(str, path)) for path in self.geometry.paths])
            np.testing.assert_array_equal(axes[0].get_xticks(), np.arange(1, length + 1))
            self.assertEqual([tick.get_text() for tick in axes[0].get_xticklabels()],
                             [f"{step}\nn{node}" for step, node in enumerate(self.data.fixations[trial, :length], 1)])
            np.testing.assert_array_equal(axes[2].lines[0].get_xdata(), np.arange(1, length + 1))
            np.testing.assert_allclose(axes[0].images[0].get_array(), states[0][trial, :length].T)

    def test_entropy_averages_supported_rows_only(self):
        self.data.max_fixations = 5
        self.run.attention_prior = np.pad(self.run.attention_prior, ((0, 0), (0, 1), (0, 0)))
        self.run.attention_posterior = np.pad(self.run.attention_posterior, ((0, 0), (0, 1), (0, 0)))
        states = plot.attention_states(self.run, self.data)
        with patch.object(plot.joint, "save_figure") as save:
            plot.plot_attention_entropy(states, self.data, "VALIDATION", self.root)
        figure = save.call_args.args[0]
        for line, expected in zip(figure.axes[0].lines, (1., 0.)):
            np.testing.assert_allclose(line.get_ydata()[:4], expected)
            self.assertTrue(np.isnan(line.get_ydata()[4]))
            np.testing.assert_array_equal(line.get_xdata(), [1, 2, 3, 4, 5])
        self.assertEqual([bar.get_height() for bar in figure.axes[1].patches], [5, 4, 2, 1, 0])

    def test_replay_saved_evaluation_api_and_png_pixels(self):
        payload = self.payload()
        payload["config"]["model"]["path_attention"] = False
        loaded = []
        def load(config, split, subset):
            self.assertIs(config, payload["evaluation_config"])
            self.assertIs(split, payload["split"])
            self.assertEqual(subset, "validation")
            loaded.append(subset)
            return self.data, self.geometry, self.model, None
        with patch.object(plot, "load_subset", side_effect=load), \
                patch.object(plot, "run_model", return_value=self.run) as replay, redirect_stdout(StringIO()):
            plot.replay_attention(payload, "attention", self.root)
            plot.plot_attention_parameters([payload], payload, "attention", self.root)
        self.assertEqual(loaded, ["validation"])
        self.assertEqual(asdict(replay.call_args.args[3]), payload["evaluation_params"])
        self.assertEqual(replay.call_args.kwargs, {"include_attention": True})
        images = list(self.root.rglob("*.png"))
        self.assertEqual(len(images), 3)
        for path in images:
            pixels = plot.plt.imread(path)
            self.assertGreater(pixels.shape[0], 700)
            self.assertGreater(pixels.shape[1], 1200)
            self.assertGreater(float(np.std(pixels[:, :, :3])), .04)
        self.assertFalse(list(self.root.rglob("*.joblib")))

    def test_real_core_states_causal_and_choice_label_independent(self):
        trials = [{"trial_id": i, "node_values": (np.arange(14) % 6 + 1).tolist(),
                   "fixation_seq": sequence, "chosen_path": self.geometry.paths[i].tolist(),
                   "optimal_path": self.geometry.paths[0].tolist()}
                  for i, sequence in enumerate(([1, 3, 4], [2], []))]
        data = prepare_data(prepare_trials(trials, self.geometry), self.model)
        default = run_model(data, self.geometry, self.model, self.params)
        self.assertIsNone(default.attention_prior)
        self.assertIsNone(default.attention_posterior)
        self.assertIsNotNone(default.fixation_losses)
        summary = metrics(default, data, self.geometry, ["synthetic-validation"] * 3)
        np.testing.assert_allclose(summary["trial_eye_nll"], default.fixation_losses.sum(axis=1))
        self.assertAlmostEqual(summary["trial_eye_nll"].sum(), default.score.exploration_nll)
        before = run_model(data, self.geometry, self.model, self.params, include_attention=True)
        changed = replace(data, chosen_paths=self.geometry.paths[[7, 6, 5]])
        after = run_model(changed, self.geometry, self.model, self.params, include_attention=True)
        for left, right in zip(plot.attention_states(before, data), plot.attention_states(after, changed)):
            np.testing.assert_allclose(left, right, atol=1e-12, rtol=0, equal_nan=True)
        future = data.fixations.copy()
        future[0, 2] = 14
        after = run_model(replace(data, fixations=future), self.geometry, self.model, self.params,
                          include_attention=True)
        np.testing.assert_allclose(before.attention_prior[0], after.attention_prior[0], atol=1e-12, rtol=0)
        np.testing.assert_allclose(before.attention_posterior[0, :2], after.attention_posterior[0, :2], atol=1e-12, rtol=0)


if __name__ == "__main__":
    unittest.main()
