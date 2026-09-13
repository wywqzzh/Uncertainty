"""Exercise the sequence runner without optimizers, real data or worker processes."""

from concurrent.futures import Future
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import asdict
import importlib.util
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import yaml

from uncertainty.categorical import (
    CategoricalData, CategoricalScore, FitResult, decode_parameters,
    generate_lbfgsb_starts, parse_fit_config, parse_model_config,
)
from uncertainty.task import make_geometry


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "scripts/descriptive/sequence/configs"
spec = importlib.util.spec_from_file_location(
    "sequence_runner", ROOT / "scripts/descriptive/sequence/baseline/fit.py"
)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class SequenceRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name) / "results"
        self.split = yaml.safe_load((CONFIGS / "split.yaml").read_text())
        self.geometry = make_geometry(1.0)
        self.train = CategoricalData(
            value_indices=np.zeros((3, 14), dtype=np.int8),
            fixations=np.array([[-1, -1], [1, 2], [3, -1]]),
            lengths=np.array([0, 2, 1]), trial_ids=np.array([90, 31, 19]),
            chosen_paths=self.geometry.paths[[0, 2, 5]],
        )
        self.validation = CategoricalData(
            value_indices=np.ones((2, 14), dtype=np.int8),
            fixations=np.array([[8], [9]]), lengths=np.array([1, 1]),
            trial_ids=np.array([2, 6]), chosen_paths=self.geometry.paths[[1, 3]],
        )
        self.frames = {
            "train": pd.DataFrame({"trial_uid": self.train.trial_ids, "session_id": ["01", "01", "02"]}),
            "validation": pd.DataFrame({"trial_uid": self.validation.trial_ids, "session_id": ["03", "03"]}),
        }
        self.loader = self.mock("load_subset", side_effect=self.load_subset)
        self.optimizer = self.mock("fit_exploration", side_effect=self.optimized_result)
        self.replay = self.mock("run_model", side_effect=self.synthetic_run)
        self.readout = self.mock("fit_readout", return_value=SimpleNamespace(
            x=np.array([0.4, -0.2]), success=True, message="mock readout", fun=2.0,
        ))
        self.metrics = self.mock("metrics", wraps=runner.metrics)
        commit = patch.object(runner.subprocess, "check_output", return_value="test-commit\n")
        commit.start()
        self.addCleanup(commit.stop)

    def mock(self, name, **kwargs):
        replacement = patch.object(runner, name, **kwargs)
        value = replacement.start()
        self.addCleanup(replacement.stop)
        return value

    def load_subset(self, config, split, subset, trial_limit=None):
        self.assertIn(subset, ("train", "validation"), "Fitting must never load test")
        data = self.train if subset == "train" else self.validation
        return data, self.geometry, parse_model_config(config["model"]), self.frames[subset]

    def optimized_result(self, data, geometry, model, fit, *, initial_values):
        self.assertIs(data, self.train, "Only training data may reach the optimizer")
        return FitResult(
            params=decode_parameters(initial_values, model, fit),
            score=CategoricalScore(exploration_nll=4.0, prediction_count=3),
            free_parameter_names=tuple(p.name for p in fit.free_parameters),
            free_parameter_values=initial_values.copy(), fixed_parameters=fit.fixed_parameters,
            success=True, message="mock optimizer", evaluations=0, seed=fit.seed,
            initial_parameter_values=initial_values.copy(),
        )

    def synthetic_run(self, data, geometry, model, params):
        eye_nll = 4.0 if data is self.train else 3.0
        target_probability = np.exp(-eye_nll / data.lengths.sum())
        probabilities = np.full((data.trial_count, data.max_fixations, 14),
                                (1.0 - target_probability) / 13)
        for row, length in enumerate(data.lengths):
            for step in range(length):
                probabilities[row, step, data.fixations[row, step] - 1] = target_probability
        return SimpleNamespace(
            data=data,
            score=CategoricalScore(exploration_nll=eye_nll, prediction_count=int(data.lengths.sum())),
            fixation_probabilities=probabilities,
            choice_probabilities=np.full((data.trial_count, 8), 1.0 / 8),
            choice_log_probabilities=np.full((data.trial_count, 8), -np.log(8.0)),
            value_trajectory=np.full((data.trial_count, data.max_fixations + 2, 14), 3.5),
            uncertainty_trajectory=np.ones((data.trial_count, data.max_fixations + 2, 14)),
        )

    def task(self, name="baseline", index=0, smoke=False):
        config = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())
        fit = parse_fit_config(config["fit"], parse_model_config(config["model"]))
        initial = generate_lbfgsb_starts(fit, 200)[index]
        seed = fit.seed + index
        output = self.output / name / "data" / self.split["dataset"] / f"{self.split['dataset']}_seed-{seed}.joblib"
        return config, self.split, seed, initial, output, smoke

    def run_main(self, names=("baseline",), count=1, workers=100, extra=()):
        """Capture real scheduler submissions with completed, inert futures."""
        tasks = []

        def record(task):
            tasks.append(task)
            return {"seed": task[2]}

        def submit(function, task):
            self.assertIs(function, fit_one)
            future = Future()
            future.set_result(record(task))
            return future

        original_read = Path.read_text

        def read_text(path, *args, **kwargs):
            if path == Path("/proc/meminfo"):
                return "MemAvailable: 1073741824 kB\n"
            return original_read(path, *args, **kwargs)

        argv = [
            "--configs", *(str(CONFIGS / f"{name}.yaml") for name in names),
            "--split-config", str(CONFIGS / "split.yaml"),
            "--output-dir", str(self.output), "--count", str(count),
            "--max-workers", str(workers), *extra,
        ]
        stdout = StringIO()
        with patch.object(runner, "fit_one", side_effect=record) as fit_one, \
                patch.object(runner, "ProcessPoolExecutor") as executor, \
                patch.object(Path, "read_text", read_text), redirect_stdout(stdout):
            executor.return_value.__enter__.return_value.submit.side_effect = submit
            self.assertEqual(runner.main(argv), 0)
        return tasks, executor, stdout.getvalue()

    def test_baseline_optimizes_train_and_only_replays_train_validation(self):
        task = self.task(index=1)
        original = deepcopy(task[0])
        result = runner.fit_one(task)
        self.assertEqual([call.args[2] for call in self.loader.call_args_list], ["train", "validation"])
        self.optimizer.assert_called_once()
        self.assertIs(self.optimizer.call_args.args[0], self.train)
        self.assertEqual(self.optimizer.call_args.args[3].seed, task[2])
        np.testing.assert_array_equal(self.optimizer.call_args.kwargs["initial_values"], task[3])
        self.assertEqual([call.args[0] is self.train for call in self.replay.call_args_list],
                         [True, True, False])
        self.assertIs(self.replay.call_args_list[2].args[0], self.validation)
        self.readout.assert_called_once()
        saved = joblib.load(task[4])
        self.assertEqual(saved["fit_seed"], task[2])
        self.assertEqual(saved["config"]["fit"]["seed"], task[2])
        self.assertEqual(saved["initial_total"], 200)
        np.testing.assert_array_equal(saved["trial_ids"], self.train.trial_ids)
        np.testing.assert_array_equal(saved["chosen_paths"], self.train.chosen_paths)
        np.testing.assert_array_equal(saved["validation"]["trial_ids"], self.validation.trial_ids)
        self.assertEqual(saved["train"]["trial_count"], 3)
        self.assertEqual(saved["train"]["prediction_count"], 3)
        self.assertEqual(task[0], original)
        self.assertEqual(result["seed"], task[2])

    def test_baseline_choice_readout_fits_train_including_empty_trials(self):
        task = self.task("baseline")
        runner.fit_one(task)
        self.readout.assert_called_once()
        run, data, geometry = self.readout.call_args.args
        self.assertIs(run.data, self.train)
        self.assertIs(data, self.train)
        self.assertEqual(data.lengths[0], 0)
        self.assertIs(geometry, self.geometry)
        self.assertEqual(len(self.replay.call_args_list), 3)
        first, train_replay, val_replay = self.replay.call_args_list
        self.assertIs(first.args[0], self.train)
        self.assertFalse(first.args[2].choice_model)
        self.assertIs(train_replay.args[0], self.train)
        self.assertIs(val_replay.args[0], self.validation)
        for call in (train_replay, val_replay):
            self.assertTrue(call.args[2].choice_model)
            self.assertEqual(call.args[3].choice_beta_value, 0.4)
            self.assertEqual(call.args[3].choice_beta_uncertainty, -0.2)
        self.assertIs(train_replay.args[3], val_replay.args[3])
        exploration_params = asdict(first.args[3])
        evaluation_params = asdict(train_replay.args[3])
        for name, value in exploration_params.items():
            if name not in ("choice_beta_value", "choice_beta_uncertainty"):
                self.assertEqual(evaluation_params[name], value, name)
        self.assertIsNone(first.args[3].choice_beta_value)
        self.assertIsNone(first.args[3].choice_beta_uncertainty)
        self.assertFalse(self.optimizer.call_args.args[2].choice_model)
        self.assertFalse(any(p.name.startswith("choice_")
                             for p in self.optimizer.call_args.args[3].free_parameters))
        saved = joblib.load(task[4])
        self.assertNotIn("choice_model", saved["config"]["model"])
        self.assertTrue(saved["evaluation_config"]["model"]["choice_model"])
        self.assertEqual(saved["fit_result"]["params"], exploration_params)
        self.assertEqual(saved["evaluation_params"], evaluation_params)
        self.assertTrue(saved["readout"]["success"])
        self.assertEqual(saved["readout"]["message"], "mock readout")
        self.assertEqual(saved["readout"]["nll"], 2.0)
        np.testing.assert_array_equal(saved["readout"]["params"], [0.4, -0.2])

    def test_saved_metrics_use_exact_choice_log_probabilities(self):
        def extreme_run(data, geometry, model, params):
            run = self.synthetic_run(data, geometry, model, params)
            run.choice_log_probabilities.fill(-np.log(7.0))
            for row, chosen in enumerate(data.chosen_paths):
                target = np.flatnonzero(np.all(geometry.paths == chosen, axis=1))[0]
                run.choice_log_probabilities[row, target] = -1000.0
            run.choice_probabilities = np.exp(run.choice_log_probabilities)
            return run

        self.replay.side_effect = extreme_run
        task = self.task()
        runner.fit_one(task)
        saved = joblib.load(task[4])
        self.assertEqual(saved["train"]["choice_nll"], 3000.0)
        self.assertEqual(saved["validation"]["choice_nll"], 2000.0)
        self.assertEqual(saved["train"]["choice_nll_mean"], 1000.0)

    def test_baseline_lhs_50_prefix_survives_extension_to_200(self):
        with patch.object(runner, "generate_lbfgsb_starts", wraps=generate_lbfgsb_starts) as starts:
            prefix, _, _ = self.run_main(count=50)
            extended, _, _ = self.run_main(count=200)
        self.assertEqual(starts.call_count, 2)
        self.assertTrue(all(call.args[1] == 200 for call in starts.call_args_list))
        self.assertEqual(len(prefix), 50)
        self.assertEqual(len(extended), 200)
        for tasks, count in ((prefix, 50), (extended, 200)):
            self.assertEqual([task[2] for task in tasks], list(range(1234, 1234 + count)))
            self.assertEqual(np.stack([task[3] for task in tasks]).shape, (count, 17))
            self.assertTrue(all(task[4].parents[2].name == "baseline" for task in tasks))
        for first, later in zip(prefix, extended):
            np.testing.assert_array_equal(first[3], later[3])
            self.assertEqual(first[4], later[4])
        self.optimizer.assert_not_called()
        self.assertTrue(all(call.args[2] == "train" for call in self.loader.call_args_list))
        self.assertFalse(self.output.exists())

    def test_resume_matching_saved_tasks_skips_all_work(self):
        runner.fit_one(self.task(index=0))
        runner.fit_one(self.task(index=1))
        self.optimizer.reset_mock()
        self.readout.reset_mock()
        self.replay.reset_mock()
        tasks, executor, _ = self.run_main(count=2)
        self.assertEqual(tasks, [])
        executor.assert_not_called()
        self.optimizer.assert_not_called()
        self.readout.assert_not_called()
        self.replay.assert_not_called()

    def test_resume_extension_keeps_original_seed_and_initial_values(self):
        task = self.task()
        runner.fit_one(task)
        original = task[4].read_bytes()
        self.optimizer.reset_mock()
        self.readout.reset_mock()
        tasks, executor, _ = self.run_main(count=3)
        self.assertEqual([pending[2] for pending in tasks], [1235, 1236])
        for index, pending in enumerate(tasks, 1):
            expected = self.task(index=index)
            np.testing.assert_array_equal(pending[3], expected[3])
            self.assertEqual(pending[4], expected[4])
        self.assertEqual(executor.call_args.kwargs["max_workers"], 2)
        self.assertEqual(task[4].read_bytes(), original)
        self.optimizer.assert_not_called()
        self.readout.assert_not_called()

    def test_resume_rejects_config_seed_split_initial_ids_and_choices(self):
        task = self.task()
        runner.fit_one(task)
        saved = joblib.load(task[4])
        mutations = {
            "config": lambda p: p["config"]["fit"]["regularization"].update(gamma_lambda=0.1),
            "config_seed": lambda p: p["config"]["fit"].update(seed=999),
            "seed": lambda p: p.update(fit_seed=999),
            "split_hash": lambda p: p["split"].update(sha256="0" * 64),
            "split_sessions": lambda p: p["split"]["train_sessions"].reverse(),
            "initial": lambda p: p["initial_values"].__setitem__(0, p["initial_values"][0] + 0.01),
            "ids": lambda p: p["trial_ids"].__setitem__(0, 999),
            "choices": lambda p: p["chosen_paths"].__setitem__(0, self.geometry.paths[7]),
        }
        for name, mutate in mutations.items():
            with self.subTest(field=name):
                changed = deepcopy(saved)
                mutate(changed)
                joblib.dump(changed, task[4])
                with self.assertRaisesRegex(ValueError, "[Rr]esume.*mismatch"):
                    self.run_main()

    def test_worker_count_never_exceeds_pending_tasks(self):
        tasks, executor, _ = self.run_main(count=2, workers=100)
        self.assertEqual(len(tasks), 2)
        self.assertEqual(executor.call_args.kwargs["max_workers"], 2)
        tasks, executor, _ = self.run_main(count=5, workers=2)
        self.assertEqual(len(tasks), 5)
        self.assertEqual(executor.call_args.kwargs["max_workers"], 2)
        runner.fit_one(self.task())
        tasks, executor, _ = self.run_main(count=2, workers=100)
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0][2], 1235)
        executor.assert_not_called()

    def test_dry_run_never_optimizes_saves_or_starts_workers(self):
        tasks, executor, output = self.run_main(count=50, extra=("--dry-run",))
        self.assertEqual(tasks, [])
        executor.assert_not_called()
        self.optimizer.assert_not_called()
        self.assertFalse(self.output.exists())
        self.assertIn("pending=50", output)

    def test_smoke_never_saves_or_mutates_config(self):
        task = self.task(smoke=True)
        original = deepcopy(task[0])
        with patch.object(runner.joblib, "dump") as dump:
            runner.fit_one(task)
            dump.assert_not_called()
        self.assertFalse(task[4].parent.exists())
        self.assertEqual(task[0], original)
        self.assertEqual(self.optimizer.call_args.args[3].optimizer_options["lbfgsb_maxiter"], 2)
        self.readout.assert_called_once()
        self.assertTrue(all(call.kwargs["trial_limit"] == 3 for call in self.loader.call_args_list))

    def test_smoke_uses_one_of_200_starts_and_ignores_existing_fit(self):
        task = self.task()
        runner.fit_one(task)
        original = task[4].read_bytes()
        with patch.object(runner, "generate_lbfgsb_starts", wraps=generate_lbfgsb_starts) as starts:
            tasks, executor, _ = self.run_main(count=200, extra=("--smoke-test",))
        self.assertEqual(len(tasks), 1)
        self.assertTrue(tasks[0][5])
        self.assertEqual(tasks[0][2], 1234)
        np.testing.assert_array_equal(tasks[0][3], task[3])
        self.assertEqual(starts.call_args.args[1], 200)
        executor.assert_not_called()
        runner.fit_one(tasks[0])
        self.assertEqual(task[4].read_bytes(), original)

    def test_successful_save_is_atomic_and_cleans_temporary(self):
        task = self.task()
        output = task[4]
        output.parent.mkdir(parents=True)
        output.write_bytes(b"existing result")
        original_dump = joblib.dump
        temporary_paths = []

        def dump(payload, temporary, **kwargs):
            temporary = Path(temporary)
            self.assertNotEqual(temporary, output)
            self.assertEqual(temporary.parent, output.parent)
            self.assertEqual(output.read_bytes(), b"existing result")
            temporary_paths.append(temporary)
            return original_dump(payload, temporary, **kwargs)

        with patch.object(runner.joblib, "dump", side_effect=dump) as mocked_dump:
            runner.fit_one(task)
        mocked_dump.assert_called_once()
        self.assertEqual(joblib.load(output)["fit_seed"], task[2])
        self.assertTrue(all(not path.exists() for path in temporary_paths))
        self.assertEqual(set(output.parent.iterdir()), {output})

    def test_failed_dump_or_replace_cleans_temp_and_preserves_existing_result(self):
        for stage in ("dump", "replace"):
            with self.subTest(stage=stage):
                task = self.task()
                output = task[4]
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(b"existing result")

                def partial_dump(payload, temporary, **kwargs):
                    Path(temporary).write_bytes(b"partial result")
                    raise OSError("simulated disk failure")

                failing = (patch.object(runner.joblib, "dump", side_effect=partial_dump)
                           if stage == "dump" else patch.object(Path, "replace", side_effect=OSError("rename failure")))
                with failing, self.assertRaises(OSError):
                    runner.fit_one(task)
                self.assertEqual(output.read_bytes(), b"existing result")
                self.assertEqual(set(output.parent.iterdir()), {output})


if __name__ == "__main__":
    unittest.main()
