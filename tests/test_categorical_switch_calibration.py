"""Dataset-level switch calibration and multiseed integration."""

import contextlib
import io
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import yaml

from uncertainty.task import make_geometry
from uncertainty.categorical.switch_calibration import switch_statistics, estimate_switch_parameters
from scripts.descriptive.categorical import fit_multiseed as script
import test_categorical_fit_script as script_tests


def padded(sequences):
    lengths = np.array([len(s) for s in sequences], dtype=np.int64)
    fixations = np.full((len(sequences), int(lengths.max(initial=0))), -1, dtype=np.int64)
    for row, sequence in enumerate(sequences):
        fixations[row, :len(sequence)] = sequence
    return fixations, lengths


def sample_runs(tau, count=10000):
    sequences = []
    remaining = count
    for r in range(1, 9):
        probability = .04 + .008 * np.exp(r / tau)
        switched = int(round(remaining * min(probability, .95)))
        sequences.extend([[1] * r + [2] for _ in range(switched)])
        remaining -= switched
    sequences.extend([[1] * 9 for _ in range(remaining)])
    return sequences


class SwitchCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.side = make_geometry(1.).side

    def test_counts_censoring_empty_trials_and_no_cross_trial_transition(self):
        fixations, lengths = padded([[1, 3, 2, 5, 6, 1], [], [2], [2, 5, 6, 11]])
        result = switch_statistics(fixations, lengths, self.side)
        self.assertEqual(result["completed_runs"], 2)
        self.assertEqual(result["center"], 2.5)
        self.assertEqual(result["run_lengths"], [1, 2, 3])
        self.assertEqual(result["opportunities"], [3, 3, 2])
        self.assertEqual(result["switches"], [0, 1, 1])

    def test_recovers_exponential_shape_and_is_deterministic(self):
        for tau in (2., 3.):
            sequences = sample_runs(tau)
            fixations, lengths = padded(sequences)
            result = estimate_switch_parameters(fixations, lengths, self.side)
            self.assertAlmostEqual(result["tau"], tau, delta=.03)
            completed = [len(s)-1 for s in sequences if s[-1] == 2]
            self.assertEqual(result["center"], np.mean(completed))
            self.assertEqual(result, estimate_switch_parameters(fixations, lengths, self.side))
            rates = np.array(result["fitted_rates"])
            self.assertTrue(np.all(np.diff(rates) > 0))
            self.assertTrue(np.all((rates >= 0) & (rates <= 1)))

    def test_insufficient_or_flat_data_is_not_silently_replaced(self):
        for sequences in ([[1, 3, 7]], [[1, 2], [2, 1]]):
            with self.assertRaises(ValueError):
                estimate_switch_parameters(*padded(sequences), self.side)
        sequences = []
        for r in range(1, 9):
            sequences.extend([[1]*r+[2]] * (256 // 2**r))
        sequences.append([1]*9)
        with self.assertRaisesRegex(ValueError, "not identifiable"):
            estimate_switch_parameters(*padded(sequences), self.side)

    def test_fits_all_r_with_count_weights(self):
        fixations, lengths = padded(sample_runs(2.))
        result = estimate_switch_parameters(fixations, lengths, self.side)
        n = np.array(result["opportunities"])
        observed = np.array(result["switches"]) / n
        error = np.sum(n * (np.array(result["fitted_rates"])-observed)**2) / n.sum()
        self.assertAlmostEqual(error, result["weighted_squared_error"], places=14)


class SwitchCalibrationScriptTests(unittest.TestCase):
    def setUp(self):
        self.fixture = script_tests.CategoricalFitScriptTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        for name, tau in zip(self.fixture.names, (2., 3.)):
            sequences = sample_runs(tau, count=300)
            frame = self.fixture.frame.iloc[[0]*len(sequences)].copy()
            frame["trial_uid"] = np.arange(len(frame))
            frame["fixation_seq"] = [tuple(s) for s in sequences]
            joblib.dump(frame, self.fixture.directory / f"{name}.joblib")

    def test_calibrates_once_per_dataset_saves_shared_values_and_resumes(self):
        with patch.object(script, "estimate_switch_parameters", wraps=estimate_switch_parameters) as estimate:
            with patch.object(script, "fit_exploration", side_effect=script_tests.mock_fit) as optimizer:
                self.fixture.run_script("--calibrate-switch", "--n-seeds", "2")
                self.assertEqual(estimate.call_count, 2)
                self.assertEqual(optimizer.call_count, 4)
        outputs = []
        for name in self.fixture.names:
            a = joblib.load(self.fixture.result_path(name))
            b = joblib.load(self.fixture.result_path(name, 1235))
            self.assertEqual(a["switch_calibration"], b["switch_calibration"])
            self.assertEqual(a["config"]["model"], b["config"]["model"])
            self.assertEqual(a["config"]["model"]["switch_center"], a["switch_calibration"]["center"])
            self.assertEqual(a["config"]["model"]["switch_tau"], a["switch_calibration"]["tau"])
            self.assertNotIn("switch_calibration", a["config"])
            outputs.append(a)
        self.assertNotEqual(outputs[0]["config"]["model"]["switch_center"], outputs[1]["config"]["model"]["switch_center"])
        with patch.object(script, "fit_exploration") as optimizer:
            self.assertIn("pending=0", self.fixture.run_script("--calibrate-switch", "--n-seeds", "2"))
            optimizer.assert_not_called()
            with self.assertRaisesRegex(ValueError, "does not match"):
                self.fixture.run_script("--n-seeds", "2")

    def test_dry_run_and_smoke_use_full_dataset_calibration_without_saving(self):
        with patch.object(script, "fit_exploration") as optimizer:
            self.fixture.run_script("--calibrate-switch", "--dry-run")
            optimizer.assert_not_called()
        self.assertFalse(self.fixture.output.exists())
        with patch.object(script, "fit_exploration", side_effect=script_tests.mock_fit) as optimizer:
            self.fixture.run_script("--calibrate-switch", "--smoke-test")
            self.assertEqual(optimizer.call_count, 2)
            for call in optimizer.call_args_list:
                self.assertEqual(call.args[0].trial_count, 3)
                self.assertGreater(call.args[2].switch_center, 1.)
        self.assertFalse(self.fixture.output.exists())

    def test_disabled_switch_rejects_calibration(self):
        config = self.fixture.configuration
        config["model"]["switch_mode"] = "static"
        self.fixture.config_path.write_text(yaml.safe_dump(config))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.fixture.run_script("--calibrate-switch", "--dry-run")


if __name__ == "__main__":
    unittest.main()
