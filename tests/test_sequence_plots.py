"""Synthetic payload and raster checks; no optimization or full model replay."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from dataclasses import asdict
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.descriptive.sequence.baseline import plot
from scripts.descriptive.sequence.evaluation import metrics
from uncertainty.categorical import CategoricalParams, parse_model_config
from uncertainty.task import make_geometry


class SequencePlotTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(plot.plt.close, "all")
        self.root = Path(self.temp.name)
        self.config = yaml.safe_load((ROOT / "scripts/descriptive/sequence/configs/baseline.yaml").read_text())
        self.geometry = make_geometry(1.)
        self.evaluation_config = deepcopy(self.config)
        self.evaluation_config["model"]["choice_model"] = True
        self.model = parse_model_config(self.evaluation_config["model"])
        self.params = CategoricalParams(
            q_near=.8, a_far=.2, gamma=2., beta_value=.1, beta_uncertainty=-.2,
            beta_distance=.3, beta_side=.4, beta_switch=.5, beta_class=(.1, .2, .3),
            beta_tree=.6, beta_descendant=.7, beta_ancestor=.8, beta_same_level=.9,
            beta_vertical_left=1., beta_vertical_right=1.1,
            choice_beta_value=1.2, choice_beta_uncertainty=-1.3,
        )
        self.data = SimpleNamespace(
            trial_count=3, max_fixations=2, lengths=np.array([2, 1, 0]),
            fixations=np.array([[1, 2], [2, 0], [0, 0]]), trial_ids=np.array([10, 20, 30]),
            chosen_paths=self.geometry.paths[[0, 1, 2]],
            value_indices=np.tile(np.arange(14) % 6, (3, 1)),
        )
        eye = np.full((3, 2, 14), .2 / 13)
        eye[:, :, 0] = .8
        choice = np.full((3, 8), .2 / 7)
        choice[:, 0] = .8
        eye_nll = -np.log([.8, .2 / 13, .2 / 13]).sum()
        self.run = SimpleNamespace(
            fixation_probabilities=eye, choice_probabilities=choice,
            choice_log_probabilities=np.log(choice),
            score=SimpleNamespace(exploration_nll=eye_nll),
            uncertainty_trajectory=np.full((3, 4, 14), .7),
            belief_trajectory=np.full((3, 4, 14, 6), 1 / 6),
        )
        self.frame = pd.DataFrame({"optimal_path": list(self.geometry.paths[[1, 2, 3]])})
        self.summary = metrics(self.run, self.data, self.geometry, ["01"] * 3)
        self.split = {"dataset": "synthetic", "train_sessions": ["01"],
                      "validation_sessions": ["02"], "test_sessions": ["03"]}

    def payload(self, seed=1, objective=10., validation=3.):
        summary = deepcopy(self.summary)
        summary["selection_score"] = validation
        exploration_params = asdict(self.params)
        exploration_params.update(choice_beta_value=None, choice_beta_uncertainty=None)
        return {
            "schema_version": "categorical-sequence-v1", "dataset": "synthetic",
            "fit_seed": seed, "config": deepcopy(self.config),
            "evaluation_config": deepcopy(self.evaluation_config), "split": deepcopy(self.split),
            "evaluation_params": asdict(self.params),
            "fit_result": {"params": exploration_params, "objective_value": objective,
                           "score": {"exploration_nll": 1.}, "gamma_penalty": objective - 1.,
                           "success": seed != 6, "converged": None},
            "readout": {"success": True, "message": "synthetic readout",
                        "nll": self.summary["choice_nll"], "params": np.array([1.2, -1.3])},
            "train": deepcopy(self.summary), "validation": summary,
        }

    def write(self, payload, setting="baseline"):
        path = self.root / setting / "data" / "synthetic" / f"synthetic_seed-{payload['fit_seed']}.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(payload, path)
        return path

    def test_atomic_discovery_optional_settings_and_no_catalogs(self):
        self.write(self.payload(), "baseline")
        self.write(self.payload(2), "new-setting")
        joblib.dump({"not": "a result"}, self.root / "catalog.joblib")
        temporary = self.root / "baseline/data/synthetic/.unfinished.joblib.tmp"
        temporary.write_bytes(b"not complete")
        groups = plot.discover_results(self.root)
        self.assertEqual(set(groups), {("baseline", "synthetic"), ("new-setting", "synthetic")})
        self.assertEqual(list(plot.discover_results(self.root, ["baseline"])), [("baseline", "synthetic")])
        with self.assertRaisesRegex(ValueError, "No atomic results"):
            plot.discover_results(self.root, ["missing"])

    def test_cli_selects_validation_from_all_finite_not_training_basin(self):
        for index, objective in enumerate([10., 10.1, 10.2, 50., 50.1, 50.2], 1):
            self.write(self.payload(index, objective, 4. - index / 10))
        invalid = self.payload(7, np.inf, 0.)
        self.write(invalid)
        invalid = self.payload(8, 9., np.nan)
        self.write(invalid)
        with patch.object(plot, "replay_selected") as replay, \
                patch.object(plot, "plot_parameters") as parameters, \
                patch.object(plot, "plot_tradeoff"), patch.object(plot, "plot_step_comparison"), \
                redirect_stdout(StringIO()) as terminal:
            self.assertEqual(plot.main(["--result-dir", str(self.root)]), 0)
        self.assertEqual(replay.call_count, 1)
        self.assertEqual(replay.call_args.args[0]["fit_seed"], 6)
        finite, basin, main = parameters.call_args.args[:3]
        self.assertEqual(len(finite), 6)
        self.assertEqual([r["fit_seed"] for r in basin], [1, 2, 3])
        self.assertEqual(main["fit_seed"], 6)
        text = terminal.getvalue()
        self.assertIn("total=8 finite=6 basin=3 converged=5/6", text)
        self.assertIn("TRAIN objective=50.2", text)
        self.assertIn("eye_top2", text)
        self.assertIn("choice_nll_mean", text)
        self.assertIn("VALIDATION", text)

    def test_selection_ties_use_full_objective_then_seed(self):
        results = [self.payload(3, 20.), self.payload(2, 10.), self.payload(1, 10.)]
        self.assertEqual(plot.select_main(results)["fit_seed"], 1)

    def test_confusion_is_row_normalized_and_unsupported_rows_missing(self):
        counts = np.array([[3, 1, 0], [0, 0, 0], [1, 1, 8]])
        normalized, support = plot.row_normalize(counts)
        np.testing.assert_allclose(normalized[0], [.75, .25, 0])
        np.testing.assert_allclose(normalized[2], [.1, .1, .8])
        self.assertTrue(np.isnan(normalized[1]).all())
        np.testing.assert_array_equal(support, [4, 0, 10])
        figure, axis = plot.plt.subplots()
        plot.confusion_plot(axis, counts, [1, 2, 3], "Example")
        self.assertIn("2 (n=0)", [tick.get_text() for tick in axis.get_yticklabels()])

    def test_parameters_show_all_names_bounds_and_actual_objective(self):
        payload = self.payload(objective=50.)
        payload["config"]["fit"]["parameters"]["beta_side"] = {"fixed": .4}
        figures = []
        with patch.object(plot, "save_figure", side_effect=lambda fig, *args: figures.append(fig)):
            plot.plot_parameters([payload], [payload], payload, "generic", self.root)
        self.assertEqual(len(figures), 4)
        axes = [axis for figure in figures[1:] for axis in figure.axes if axis.get_visible()]
        self.assertEqual(len(axes), len(plot.flat_params(payload)))
        names = {axis.get_title().splitlines()[0] for axis in axes}
        self.assertEqual(names, set(plot.flat_params(payload)))
        for axis in axes:
            np.testing.assert_allclose(axis.collections[0].get_offsets()[:, 0], [50.])
        for name in ("choice_beta_value", "choice_beta_uncertainty"):
            axis = next(axis for axis in axes if axis.get_title().splitlines()[0] == name)
            self.assertEqual(axis.get_title(), f"{name}\nreadout / parameter; no saved bounds")
            self.assertEqual(len(axis.lines), 0)
        self.assertTrue(any("beta_value\nbounds [-100, 100]" == axis.get_title() for axis in axes))
        self.assertTrue(any("beta_side\nfixed = 0.4" == axis.get_title() for axis in axes))
        np.testing.assert_allclose(figures[0].axes[0].collections[0].get_offsets()[:, 1], [50.])

    def test_prediction_plot_masks_unsupported_steps_and_keeps_support(self):
        summary = deepcopy(self.summary)
        summary.update(step_count=np.array([2, 1, 0]), step_top1=np.array([.5, 0., 99.]),
                       step_top2=np.array([1., 1., 99.]))
        with patch.object(plot, "save_figure") as save:
            plot.plot_prediction_diagnostics(summary, self.geometry.paths, "VALIDATION", self.root)
        figure = save.call_args.args[0]
        self.assertTrue(np.isnan(figure.axes[0].lines[0].get_ydata()[-1]))
        self.assertEqual([bar.get_height() for bar in figure.axes[1].patches], [2, 1, 0])

    def test_replay_uses_evaluation_config_and_params_exactly_twice(self):
        payload = self.payload()
        self.assertNotIn("choice_model", payload["config"]["model"])
        self.assertTrue(payload["evaluation_config"]["model"]["choice_model"])
        self.assertIsNone(payload["fit_result"]["params"]["choice_beta_value"])
        self.assertIsNone(payload["fit_result"]["params"]["choice_beta_uncertainty"])
        loaded = []
        def load(config, split, subset):
            self.assertIs(config, payload["evaluation_config"])
            self.assertIs(split, payload["split"])
            self.assertIn(subset, ("train", "validation"))
            loaded.append(subset)
            return self.data, self.geometry, self.model, self.frame
        with patch.object(plot, "load_subset", side_effect=load), \
                patch.object(plot, "run_model", return_value=self.run) as replay, \
                patch.object(plot, "plot_prediction_diagnostics"), patch.object(plot, "plot_choice_diagnostics"), \
                patch.object(plot, "plot_observation"), patch.object(plot, "plot_beliefs") as beliefs:
            plot.replay_selected(payload, "baseline", self.root)
        self.assertEqual(loaded, ["train", "validation"])
        self.assertEqual(replay.call_count, 2)
        self.assertIs(replay.call_args_list[0].args[3], replay.call_args_list[1].args[3])
        self.assertEqual(replay.call_args.args[3].choice_beta_value, 1.2)
        self.assertEqual(replay.call_args.args[3].choice_beta_uncertainty, -1.3)
        self.assertEqual(asdict(replay.call_args.args[3]), payload["evaluation_params"])
        self.assertEqual(beliefs.call_count, 2)
        self.assertIn("VALIDATION", beliefs.call_args.args[3])
        self.assertIn("validation score", beliefs.call_args.args[3])
        self.assertIn("Same selected parameters", beliefs.call_args.args[3])

    def test_test_subset_forbidden_before_any_loading(self):
        with patch.object(plot, "load_subset") as load:
            with self.assertRaisesRegex(ValueError, "Only train and validation"):
                plot.replay_selected(self.payload(), "baseline", self.root, ("train", "test"))
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                plot.main(["--subset", "test"])
            self.assertEqual(error.exception.code, 2)
            load.assert_not_called()

    def test_mixed_splits_fail_before_replay(self):
        self.write(self.payload(), "first")
        second = self.payload()
        second["split"]["validation_sessions"] = ["different"]
        self.write(second, "second")
        with patch.object(plot, "replay_selected") as replay:
            with self.assertRaisesRegex(ValueError, "different splits"):
                plot.main(["--result-dir", str(self.root)])
            replay.assert_not_called()

    def test_end_to_end_pngs_with_synthetic_run_and_real_belief_helpers(self):
        self.write(self.payload())
        with patch.object(plot, "load_subset", return_value=(self.data, self.geometry, self.model, self.frame)) as load, \
                patch.object(plot, "run_model", return_value=self.run) as replay, redirect_stdout(StringIO()):
            self.assertEqual(plot.main(["--result-dir", str(self.root)]), 0)
        self.assertEqual([call.args[2] for call in load.call_args_list], ["train", "validation"])
        self.assertEqual(replay.call_count, 2)
        figures = self.root / "figs/comparison"
        for name in ("prediction_tradeoff.png", "step_comparison.png"):
            self.assertTrue((figures / name).is_file())
        model_dir = self.root / "baseline/figs/synthetic"
        for subset in ("train", "validation"):
            for name in ("prediction_diagnostics.png", "choice_diagnostics.png", "belief_diagnostics.png"):
                self.assertTrue((model_dir / subset / name).is_file())
        images = list(self.root.rglob("*.png"))
        self.assertEqual(len(images), 13)
        for path in images:
            pixels = plot.plt.imread(path)
            self.assertGreaterEqual(pixels.shape[0], 700, path)
            self.assertGreaterEqual(pixels.shape[1], 1200, path)
            self.assertGreater(float(np.std(pixels[:, :, :3])), .04, path)
        self.assertFalse(list(self.root.rglob("*.csv")))
        self.assertFalse(list(self.root.rglob("*.json")))


if __name__ == "__main__":
    unittest.main()
