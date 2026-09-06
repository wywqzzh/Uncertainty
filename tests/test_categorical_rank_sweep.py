"""Rank-sweep tests use temporary results and mocked optimizers, never real fits."""

import contextlib
from copy import deepcopy
from dataclasses import asdict
from concurrent.futures import Future
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.descriptive.categorical import fit_rank_sweep as fit
from scripts.descriptive.categorical import plot_rank_sweep as plot

import joblib
import numpy as np
import yaml

from uncertainty.categorical import decode_parameters, parse_fit_config, parse_model_config


class RankSweepTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / "results"
        self.config = yaml.safe_load(fit.DEFAULT_CONFIG.read_text())
        self.config_path = self.root / "config.yaml"
        self.config_path.write_text(yaml.safe_dump(self.config))
        self.model = parse_model_config(self.config["model"])
        self.start = self.config["fit"]["seed"]
        self.data = SimpleNamespace(trial_ids=np.array([4, 7]), lengths=np.array([2, 1]), trial_count=2)
        self.name = "Xixi_mask_8_mask-20"
        self.arguments = ["--config", str(self.config_path), "--data-dir", str(self.root),
                          "--output-dir", str(self.output), "--rank-lambdas", ".1", ".3",
                          "--seed-batch-size", "6", "--min-effective", "2", "--max-workers", "1"]

    def fake_fit(self, task):
        data_path, output, seed, configuration, _ = task
        config = deepcopy(configuration)
        config["fit"]["seed"] = seed
        parsed = parse_fit_config(config["fit"], self.model)
        values = np.array([(p.lower + p.upper) / 2 for p in parsed.free_parameters])
        params = decode_parameters(values, self.model, parsed)
        offset = seed - self.start
        # Weight .1 has one good fit in batch one, another in batch two.
        nll = 10. + .01 * offset
        if parsed.rank_lambda == .1 and offset not in (0, 6):
            nll += 20.
        gamma_penalty = 3 * parsed.gamma_lambda * params.gamma
        payload = {"schema_version": "categorical-exploration-v3-uniform", "dataset": data_path.stem,
                   "fit_seed": seed, "trial_ids": self.data.trial_ids, "config": config,
                   "fit_result": {"params": asdict(params),
                                  "score": {"exploration_nll": nll, "prediction_count": 3, "ranking_loss": 2.},
                                  "regularization_penalty": gamma_penalty,
                                  "ranking_penalty": parsed.rank_lambda * 2.,
                                  "objective_value": nll + gamma_penalty + parsed.rank_lambda * 2.}}
        output.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(payload, output)
        return output

    def execute(self, *extra):
        stdout = io.StringIO()
        with patch.object(fit, "load_data", return_value=self.data), contextlib.redirect_stdout(stdout):
            self.assertEqual(fit.main([*self.arguments, *extra]), 0)
        return stdout.getvalue()

    def test_default_weights_and_paired_first_batch(self):
        configs = {w: fit.weight_config(self.config, w) for w in fit.DEFAULT_WEIGHTS}
        tasks = fit.build_tasks(configs, {w: 100 for w in configs}, self.start,
                               self.root / f"{self.name}.joblib", self.output, {w: {} for w in configs})
        self.assertEqual(fit.DEFAULT_WEIGHTS, (.1, .3, .5, .7, 1.))
        self.assertEqual(len(tasks), 500)
        self.assertEqual(len({t[1] for t in tasks}), 500)
        self.assertEqual([t[3]["fit"]["regularization"]["rank_lambda"] for t in tasks[:5]], list(configs))
        for weight in configs:
            seeds = {t[2] for t in tasks if t[3]["fit"]["regularization"]["rank_lambda"] == weight}
            self.assertEqual(seeds, set(range(self.start, self.start + 100)))
            changed = deepcopy(configs[weight])
            changed["fit"]["regularization"]["rank_lambda"] = self.config["fit"]["regularization"]["rank_lambda"]
            self.assertEqual(changed, self.config)
        self.assertFalse(self.output.exists())

    def test_dry_run_does_not_fit_or_write(self):
        with patch.object(fit, "fit_one") as worker:
            output = self.execute("--dry-run")
            worker.assert_not_called()
        self.assertIn("pending=12", output)
        self.assertFalse(self.output.exists())

    def test_extend_only_low_basin_weight_and_resume_missing_second_fit(self):
        with patch.object(fit, "fit_one", side_effect=self.fake_fit) as worker:
            self.execute()
        self.assertEqual(worker.call_count, 18)
        a = self.output / "data/rank-0.1" / self.name
        b = self.output / "data/rank-0.3" / self.name
        self.assertEqual(len(list(a.glob("*.joblib"))), 12)
        self.assertEqual(len(list(b.glob("*.joblib"))), 6)
        missing = a / f"{self.name}_seed-{self.start + 7}.joblib"
        missing.unlink()
        with patch.object(fit, "fit_one", side_effect=self.fake_fit) as worker:
            self.execute()
            self.assertEqual(worker.call_count, 1)
            self.assertEqual(worker.call_args.args[0][2], self.start + 7)
        with patch.object(fit, "fit_one") as worker:
            self.execute()
            worker.assert_not_called()
        self.assertFalse((self.output / "figs").exists())

    def test_no_third_batch_even_when_effective_target_is_unmet(self):
        with patch.object(fit, "fit_one", side_effect=self.fake_fit) as worker:
            output = self.execute("--min-effective", "3")
        self.assertEqual(worker.call_count, 18)
        self.assertIn("two-batch limit reached, no third batch", output)

    def test_single_global_pool_caps_workers_to_pending_tasks(self):
        with patch.object(fit, "ProcessPoolExecutor") as pool:
            def submit(function, task):
                future = Future()
                future.set_result(self.fake_fit(task))
                return future
            pool.return_value.__enter__.return_value.submit.side_effect = submit
            self.execute("--max-workers", "200")
        self.assertEqual([call.kwargs["max_workers"] for call in pool.call_args_list], [12, 6])
        self.assertTrue(all(call.kwargs["mp_context"].get_start_method() == "spawn" for call in pool.call_args_list))

    def test_analysis_requires_complete_batches_and_matching_loss(self):
        with patch.object(fit, "fit_one", side_effect=self.fake_fit):
            self.execute()
        config = fit.weight_config(self.config, .1)
        directory = self.output / "data/rank-0.1" / self.name
        ordered, selected = plot.load_group(directory, config, self.data, self.model, self.name, 6, 2)
        self.assertEqual(len(ordered), 12)
        self.assertEqual(len(selected), 2)
        path = directory / f"{self.name}_seed-{self.start + 8}.joblib"
        path.unlink()
        with self.assertRaisesRegex(ValueError, "Incomplete rank group"):
            plot.load_group(directory, config, self.data, self.model, self.name, 6, 2)
        path = directory / f"{self.name}_seed-{self.start}.joblib"
        payload = joblib.load(path)
        payload["fit_result"]["ranking_penalty"] += 1
        joblib.dump(payload, path)
        with self.assertRaisesRegex(ValueError, "loss components"):
            fit.read_result(path, config, self.data, self.model, self.name)

    def test_baseline_uses_first_batch_without_copying_extra_seeds(self):
        configs = {0.: fit.weight_config(self.config, 0.)}
        tasks = fit.build_tasks(configs, {0.: 12}, self.start, self.root / f"{self.name}.joblib",
                                self.root / "baseline", {0.: {}})
        for task in tasks:
            self.fake_fit(task)
        directory = self.root / "baseline/data/rank-0" / self.name
        before = {p: p.read_bytes() for p in directory.glob("*.joblib")}
        ordered, selected = plot.load_group(directory, configs[0.], self.data, self.model, self.name, 6, 2, baseline=True)
        self.assertEqual(len(ordered), 6)
        self.assertEqual(len(selected), 6)
        self.assertEqual(before, {p: p.read_bytes() for p in directory.glob("*.joblib")})

    def test_accuracy_scopes_weight_decisions_not_time_bins(self):
        metrics = {"overall_accuracy": np.array([.6]), "accuracy": np.array([[.5, .25, .75]]),
                   "overall_top2": np.array([.8]), "top2_accuracy": np.array([[1., .5, 1.]]),
                   "step_count": np.array([4, 2, 1])}
        np.testing.assert_allclose(plot.accuracy_scopes(metrics), [[.6, .5, 1.25 / 3]])
        np.testing.assert_allclose(plot.accuracy_scopes(metrics, True), [[.8, 1., 2 / 3]])


if __name__ == "__main__":
    unittest.main()
