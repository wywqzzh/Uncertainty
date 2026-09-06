from __future__ import annotations

from concurrent.futures import Future
import contextlib
from copy import deepcopy
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from PIL import Image
import yaml

from scripts.descriptive.categorical import fit_multiseed, fit_gamma_profile as script
from scripts.descriptive.categorical import plot_gamma_profile as plot
from uncertainty.categorical import decode_parameters, parse_model_config, run_model, score_model
from uncertainty.categorical.fitting import FitResult
from uncertainty.task import make_geometry


def score_without_optimization(data, geometry, model, fit):
    values = np.array([(p.lower + p.upper) / 2 for p in fit.free_parameters])
    params = decode_parameters(values, model, fit)
    return FitResult(params, score_model(data, geometry, model, params),
                     tuple(p.name for p in fit.free_parameters), values,
                     dict(fit.fixed_parameters), True, "test: no optimization", 1, fit.seed)


class GammaProfileTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / "experiment"
        self.path = self.root / "Xixi_mask_8_mask-20.joblib"
        frame = pd.DataFrame({
            "trial_uid": [90, 8, 17, 31],
            "node_values": [tuple(np.resize(np.arange(1, 7), 14))] * 4,
            "fixation_seq": [(), (1, 3, 7), (2,), (7,)],
            "chosen_path": [(1, 3, 7)] * 4, "optimal_path": [(1, 3, 7)] * 4,
            "choice_valid": [True, True, True, False],
        })
        joblib.dump(frame, self.path)
        self.configuration = yaml.safe_load((script.ROOT / "scripts/descriptive/categorical_gamma_profile.yaml").read_text())
        self.config_path = self.root / "config.yaml"
        self.config_path.write_text(yaml.safe_dump(self.configuration))
        self.geometry = make_geometry(1.)
        self.model = parse_model_config(self.configuration["model"])
        self.data = script.load_data(self.path, self.geometry, self.model)
        self.arguments = ["--data-dir", str(self.root), "--output-dir", str(self.output),
                          "--config", str(self.config_path), "--gammas", "1", "40",
                          "--n-seeds", "3", "--max-workers", "1"]

    def execute(self, action, *extra):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            if action == "fit":
                result = script.main([*self.arguments, *extra])
            else:
                result = plot.main(["--data-dir", str(self.root), "--results-dir", str(self.output),
                                    "--gammas", "1", "40", "--n-seeds", "3", *extra])
        self.assertEqual(result, 0)
        return output.getvalue()

    def tasks(self):
        return script.build_tasks(self.configuration, [1., 40.], [1234, 1235, 1236], self.path, self.output)

    def fit_mock_results(self):
        with patch.object(fit_multiseed, "fit_exploration", side_effect=score_without_optimization):
            self.execute("fit")

    def test_grid_has_900_paired_tasks_and_only_gamma_is_fixed(self):
        before = deepcopy(self.configuration)
        gammas = [.2, 1., 3., 5., 10., 20., 40., 70., 100.]
        seeds = list(range(1234, 1334))
        tasks = script.build_tasks(self.configuration, gammas, seeds, self.path, self.output)
        self.assertEqual(len(tasks), 900)
        self.assertEqual(len({task[1] for task in tasks}), 900)
        self.assertEqual(self.configuration, before)
        for gamma in gammas:
            self.assertEqual({t[2] for t in tasks if t[3]["fit"]["parameters"]["gamma"]["fixed"] == gamma}, set(seeds))
        for task in tasks:
            config = task[3]
            without_gamma = deepcopy(config)
            without_gamma["fit"]["parameters"]["gamma"] = before["fit"]["parameters"]["gamma"]
            self.assertEqual(without_gamma, before)
            self.assertNotIn("__", task[1].name)
        self.assertFalse(self.output.exists())

    def test_dry_run_does_not_fit_or_create_output(self):
        with patch.object(script, "fit_one") as fit:
            text = self.execute("fit", "--max-workers", "220", "--dry-run")
        fit.assert_not_called()
        self.assertIn("total=6, pending=6, workers=6", text)
        self.assertIn("gamma-40", text)
        self.assertFalse(self.output.exists())

    def test_profile_rejects_regularized_main_configuration(self):
        for regularization in ({"gamma_lambda": .01}, {"rank_lambda": .1}):
            config = deepcopy(self.configuration)
            config["fit"]["regularization"] = regularization
            self.config_path.write_text(yaml.safe_dump(config))
            with patch.object(script, "fit_one") as fit, contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit):
                self.execute("fit", "--dry-run")
            fit.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_one_pool_contains_every_gamma_and_worker_count_is_capped(self):
        with patch.object(fit_multiseed, "fit_exploration", side_effect=score_without_optimization), \
                patch.object(script, "ProcessPoolExecutor") as pool:
            def submit(function, task):
                future = Future()
                future.set_result(function(task))
                return future
            pool.return_value.__enter__.return_value.submit.side_effect = submit
            self.execute("fit", "--max-workers", "220")
        pool.assert_called_once()
        self.assertEqual(pool.call_args.kwargs["max_workers"], 6)
        self.assertEqual(pool.call_args.kwargs["mp_context"].get_start_method(), "spawn")
        self.assertEqual(pool.return_value.__enter__.return_value.submit.call_count, 6)
        self.assertEqual(len(list(self.output.rglob("*.joblib"))), 6)
        self.assertEqual(list(self.output.rglob("*.tmp")), [])

    def test_save_and_resume_validate_ids_configuration_and_free_keys(self):
        self.fit_mock_results()
        with patch.object(script, "fit_one") as fit:
            self.assertIn("pending=0", self.execute("fit"))
        fit.assert_not_called()
        task = self.tasks()[0]
        original = script.read_result(task, self.data, self.model)
        self.assertEqual(original["fit_result"]["params"]["gamma"], 1.)
        self.assertEqual(len(original["fit_result"]["free_parameter_names"]), 11)
        self.assertNotIn("gamma", original["fit_result"]["free_parameter_names"])
        np.testing.assert_array_equal(original["trial_ids"], [90, 8, 17])
        for key in ("ids", "gamma", "config", "vector"):
            changed = deepcopy(original)
            if key == "ids":
                changed["trial_ids"] = np.array([1, 2, 3])
            elif key == "gamma":
                changed["fit_result"]["params"]["gamma"] = 5.
            elif key == "config":
                changed["config"]["fit"]["optimizer_options"]["de_maxiter"] = 12
            else:
                changed["fit_result"]["free_parameter_values"][0] = -1.
            joblib.dump(changed, task[1])
            with self.subTest(key=key), self.assertRaises(ValueError):
                script.read_result(task, self.data, self.model)
        self.assertNotIn("belief_trajectory", original)

    def test_plot_requires_complete_grid(self):
        self.fit_mock_results()
        self.tasks()[-1][1].unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            self.execute("plot")
        self.assertFalse((self.output / "figs").exists())

    def test_replay_top2_padding_entropy_and_single_basin(self):
        self.fit_mock_results()
        payload = script.read_result(self.tasks()[0], self.data, self.model)
        run = run_model(self.data, self.geometry, self.model, plot._params(payload))
        active = np.arange(self.data.max_fixations)[None, :] < self.data.lengths[:, None]
        p = run.fixation_probabilities[active]
        targets = self.data.fixations[active] - 1
        ranking = np.argsort(-p, axis=1, kind="stable")
        expected2 = np.any(ranking[:, :2] == targets[:, None], axis=1).mean()
        results = [payload]
        # Excluded fits have inconsistent saved losses, proving they are not replayed.
        for index in range(4):
            other = deepcopy(payload)
            other["fit_seed"] += index + 1
            other["fit_result"]["score"]["exploration_nll"] += 20 + index * .1
            results.append(other)
        group = plot.replay_group(results, self.data, self.geometry, self.model)
        self.assertEqual(len(group["selected"]), 1)
        self.assertEqual(group["top2"][0], expected2)
        self.assertGreaterEqual(group["top2"][0], group["top1"][0])
        np.testing.assert_allclose(group["entropy"][0, 0], 1.)
        np.testing.assert_array_equal(group["best_entropy"], run.uncertainty_trajectory[:, 1:-1][active])
        counts = np.array([(self.data.lengths > step).sum() for step in range(self.data.max_fixations)])
        self.assertAlmostEqual(np.dot(group["step2"][0], counts) / counts.sum(), expected2)
        wrong = deepcopy(payload)
        wrong["fit_result"]["score"]["exploration_nll"] += 1
        with self.assertRaisesRegex(ValueError, "Replay differs"):
            plot.replay_group([wrong], self.data, self.geometry, self.model)

    def test_plot_writes_only_five_readable_figures(self):
        self.fit_mock_results()
        with patch.object(script, "fit_one") as fit:
            self.execute("plot")
        fit.assert_not_called()
        images = sorted((self.output / "figs").glob("*.png"))
        self.assertEqual(len(images), 5)
        for path in images:
            with Image.open(path) as image:
                self.assertGreater(image.width, 1500)
                self.assertGreater(np.asarray(image).std(), 1)
        self.assertEqual(len(list(self.output.rglob("*.*"))), 11)

    def test_invalid_gamma_or_worker_arguments_do_not_run(self):
        for extra in [("--gammas", "0"), ("--gammas", "1", "1"),
                      ("--gammas", "nan"), ("--n-seeds", "0"), ("--max-workers", "0")]:
            with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.execute("fit", *extra)

    def test_fit_import_does_not_load_analysis_or_matplotlib(self):
        completed = subprocess.run(
            [sys.executable, "-c", "import sys; from scripts.descriptive.categorical import fit_gamma_profile; "
             "assert 'matplotlib' not in sys.modules; "
             "assert 'scripts.descriptive.categorical.plot_gamma_profile' not in sys.modules; "
             "assert 'scripts.descriptive.categorical.plot_diagnostics' not in sys.modules"],
            cwd=script.ROOT, capture_output=True, text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_plot_reads_saved_config_and_does_not_start_optimization(self):
        self.fit_mock_results()
        self.config_path.unlink()
        with patch.object(script, "fit_one") as worker, \
                patch.object(fit_multiseed, "fit_exploration") as optimizer, \
                patch.object(plot, "replay_group") as replay:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(plot.main(["--data-dir", str(self.root), "--results-dir", str(self.output),
                                            "--gammas", "1", "40", "--n-seeds", "3", "--dry-run"]), 0)
        worker.assert_not_called()
        optimizer.assert_not_called()
        replay.assert_not_called()
        self.assertFalse((self.output / "figs").exists())


if __name__ == "__main__":
    unittest.main()
