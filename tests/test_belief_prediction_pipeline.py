"""Synthetic pipeline checks; no optimizer or experimental dataset is used."""

import contextlib
from copy import deepcopy
from dataclasses import replace
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import yaml

from scripts.descriptive.belief_prediction import common
from scripts.descriptive.belief_prediction.baseline import evaluate
from scripts.descriptive.belief_prediction.baseline import fit as script
from uncertainty.categorical import (
    decode_parameters, generate_lbfgsb_starts, parse_fit_config,
    parse_model_config, run_model, score_model,
)
from uncertainty.categorical.fitting import FitResult
from uncertainty.categorical.generative import CategoricalScore
from uncertainty.task import make_geometry


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "scripts/descriptive/sequence/configs/baseline.yaml"


def mock_run(data, geometry, model, params):
    probabilities = np.full((data.trial_count, data.max_fixations, 14), 1 / 14)
    losses = np.full((data.trial_count, data.max_fixations), np.log(14))
    return SimpleNamespace(fixation_probabilities=probabilities, fixation_losses=losses)


def mock_fit(data, geometry, model, fit, *, initial_values):
    values = np.asarray(initial_values, dtype=np.float64)
    params = decode_parameters(values, model, fit)
    count = int(data.lengths.sum())
    return FitResult(
        params=params, score=CategoricalScore(count * np.log(14), count, 0.5 * count),
        free_parameter_names=tuple(p.name for p in fit.free_parameters),
        free_parameter_values=values.copy(), fixed_parameters=dict(fit.fixed_parameters),
        success=True, converged=False, lbfgsb_converged=False,
        message="synthetic iteration limit", evaluations=1, seed=fit.seed,
        regularization_penalty=count * fit.gamma_lambda * params.gamma,
        accuracy_penalty=fit.accuracy_lambda * 0.5 * count,
        initial_parameter_values=values.copy(),
    )


def candidate(seed, nll=1.0, top1=0.5, parameters=17):
    return dict(fit_seed=seed, parameter_count=parameters,
                validation=dict(eye_nll_mean=nll, eye_top1=top1))


class StudyConfigTests(unittest.TestCase):
    def test_frozen_session_ids_and_forward_folds_match_plan(self):
        study = common.load_study()
        sessions = ["260717", "260719", "260721", "260722", "260723", "260724",
                    "260725", "260726", "260727", "260729", "260730", "260731", "260801"]
        self.assertEqual(study["excluded_test_sessions"], ["260805", "260806", "260807"])
        development = []
        for fold, end in (("F1", 5), ("F2", 7), ("F3", 9)):
            split = study["folds"][fold]
            self.assertEqual(split["train"], sessions[:end])
            self.assertEqual(split["validation"], sessions[end:end + 2])
            self.assertEqual(split["development"], sessions[end + 2:end + 4])
            development.extend(split["development"])
        self.assertEqual(len(development), len(set(development)))
        self.assertEqual(study["nll_tolerance"], 0.01)
        self.assertEqual(study["initial_total"], 100)
        self.assertEqual(study["seed"], 1234)


class SyntheticPipelineTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for module in (common, script):
            root_patch = patch.object(module, "ROOT", self.root)
            root_patch.start()
            self.addCleanup(root_patch.stop)
        self.config = yaml.safe_load(CONFIG.read_text())
        self.config_path = self.root / "baseline.yaml"
        self.config_path.write_text(yaml.safe_dump(self.config))
        self.study = dict(
            dataset="synthetic", path="synthetic.joblib", sha256="",
            base_config="baseline.yaml", output="results", seed=1234,
            initial_total=100, nll_tolerance=0.01,
            folds={"F1": dict(train=["260717", "260719"],
                              validation=["260721", "260722"],
                              development=["260723", "260724"])},
            excluded_test_sessions=["260805", "260806", "260807"],
        )
        paths = make_geometry(1.0).paths
        self.frame = pd.DataFrame([
            dict(trial_uid=uid, session_id=session, choice_valid=valid,
                 node_values=np.resize(np.arange(1, 7, dtype=np.float64), 14),
                 fixation_seq=sequence, chosen_path=paths[uid % 8].copy(),
                 optimal_path=paths[0].copy())
            for uid, session, valid, sequence in [
                (90, "260717", True, []), (2, "260721", True, []),
                (31, "260717", True, [1, 2]), (4, "260723", True, [8, 9, 10]),
                (19, "260719", True, [3]), (6, "260721", True, [1, 4]),
                (7, "260722", True, [2]), (5, "260724", True, [14]),
                (100, "260717", False, [0]),
                (101, "260805", True, [0]), (102, "260806", True, [0]),
                (103, "260807", True, [0]), (104, "2607170", True, [0]),
            ]
        ])
        self.study_path = self.root / "study.yaml"
        self.write_data()
        optimizer = patch.object(script, "fit_exploration", side_effect=mock_fit)
        self.optimizer = optimizer.start()
        self.addCleanup(optimizer.stop)
        for mocked in (patch.object(script, "run_model", side_effect=mock_run),
                       patch.object(common, "code_commit", return_value="synthetic-commit")):
            mocked.start()
            self.addCleanup(mocked.stop)

    def write_data(self):
        path = self.root / self.study["path"]
        joblib.dump(self.frame, path)
        self.study["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.write_study()

    def write_study(self):
        self.study_path.write_text(yaml.safe_dump(self.study))

    def load(self, subset="train", **kwargs):
        return common.load_data(self.study, "F1", subset, self.config, **kwargs)

    def task(self, smoke=False, index=0):
        config = deepcopy(self.config)
        config["fit"]["seed"] = self.study["seed"] + index
        fit = parse_fit_config(self.config["fit"], parse_model_config(self.config["model"]))
        initial = generate_lbfgsb_starts(fit, self.study["initial_total"])[index]
        return self.study, "F1", "anchor", config["fit"]["seed"], config, initial, smoke

    def result_path(self, index=0):
        return common.result_path(self.study, "00_baseline", "anchor", "F1", 1234 + index)

    def main(self, *args):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = script.main(["--study", str(self.study_path), "--folds", "F1",
                                  "--count", "1", "--max-workers", "1", *args])
        self.assertEqual(result, 0)
        return output.getvalue()

    def test_load_preserves_exact_ids_order_empty_trials_and_terminal_labels(self):
        for subset, ids, lengths in (
            ("train", [90, 31, 19], [0, 2, 1]),
            ("validation", [2, 6, 7], [0, 2, 1]),
            ("development", [4, 5], [3, 1]),
        ):
            with self.subTest(subset=subset):
                data, _, _, frame = self.load(subset)
                np.testing.assert_array_equal(data.trial_ids, ids)
                np.testing.assert_array_equal(frame.trial_uid, ids)
                np.testing.assert_array_equal(data.lengths, lengths)
                np.testing.assert_array_equal(data.chosen_paths, np.stack(frame.chosen_path))
        with self.assertRaises((KeyError, ValueError)):
            self.load("test")

    def test_nonselected_and_invalid_choice_labels_are_never_prepared(self):
        before = self.load()[0]
        for index in self.frame.index[~self.frame.trial_uid.isin([90, 31, 19])]:
            for column in ("node_values", "fixation_seq", "chosen_path", "optimal_path"):
                self.frame.at[index, column] = None
        self.write_data()
        after = self.load()[0]
        for field in ("trial_ids", "fixations", "value_indices", "lengths", "chosen_paths"):
            np.testing.assert_array_equal(getattr(before, field), getattr(after, field))

    def test_trial_limit_keeps_empty_trial_and_does_not_renumber(self):
        data, _, _, _ = self.load(trial_limit=1)
        np.testing.assert_array_equal(data.trial_ids, [90])
        self.assertEqual(data.fixations.shape, (1, 0))

    def test_hash_guard_precedes_joblib_deserialization(self):
        self.study["sha256"] = "0" * 64
        with patch.object(common.joblib, "load") as load:
            with self.assertRaisesRegex(ValueError, "hash"):
                self.load()
            load.assert_not_called()

    def test_missing_eligible_session_is_rejected(self):
        self.frame.loc[self.frame.session_id == "260719", "choice_valid"] = False
        self.write_data()
        with self.assertRaisesRegex(ValueError, "session"):
            self.load()

    def test_yaml_rejects_overlap_reverse_chronology_and_old_test(self):
        for subset, sessions in (
            ("train", ["260717", "260717"]),
            ("validation", ["260719", "260722"]),
            ("train", ["260725"]),
            ("development", ["260720"]),
            ("development", ["260805"]),
        ):
            with self.subTest(subset=subset, sessions=sessions):
                study = deepcopy(self.study)
                study["folds"]["F1"][subset] = sessions
                self.study_path.write_text(yaml.safe_dump(study))
                with self.assertRaisesRegex(ValueError, "chronological"):
                    common.load_study(self.study_path)

    def test_atomic_save_replaces_only_after_success_and_cleans_partial_dump(self):
        path = self.result_path()
        common.atomic_save({"version": 1}, path)
        before = path.read_bytes()
        dump = joblib.dump

        def partial_dump(payload, temporary, **kwargs):
            dump(payload, temporary, **kwargs)
            self.assertEqual(path.read_bytes(), before)
            raise OSError("synthetic disk full")

        with patch.object(common.joblib, "dump", side_effect=partial_dump):
            with self.assertRaisesRegex(OSError, "disk full"):
                common.atomic_save({"version": 2}, path)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(list(path.parent.iterdir()), [path])
        common.atomic_save({"version": 3}, path)
        self.assertEqual(joblib.load(path), {"version": 3})

    def test_fit_payload_has_full_study_initialization_ids_and_no_development(self):
        with patch.object(common, "load_data", wraps=common.load_data) as load:
            summary = script.fit_one(self.task())
        self.assertEqual([call.args[2] for call in load.call_args_list], ["train", "validation"])
        payload = joblib.load(self.result_path())
        self.assertEqual(payload["study"], self.study)
        self.assertEqual(payload["config"], self.config)
        self.assertEqual(payload["code_commit"], "synthetic-commit")
        self.assertEqual(payload["fit_seed"], 1234)
        self.assertEqual(payload["schema"], "belief-prediction-v1")
        self.assertEqual(payload["parameter_count"], 17)
        self.assertEqual(payload["fit_result"]["free_parameter_names"],
                         tuple(self.config["fit"]["parameters"]))
        np.testing.assert_array_equal(payload["initial_values"], self.task()[5])
        np.testing.assert_array_equal(payload["fit_result"]["initial_parameter_values"], self.task()[5])
        np.testing.assert_array_equal(payload["train"]["trial_ids"], [90, 31, 19])
        np.testing.assert_array_equal(payload["validation"]["trial_ids"], [2, 6, 7])
        self.assertNotIn("development", payload)
        self.assertNotIn("test", payload)
        self.assertFalse(summary["converged"])
        self.assertFalse(payload["fit_result"]["converged"])
        self.assertAlmostEqual(payload["objective_mean"], payload["objective"] / 3)
        self.assertGreater(payload["objective"], payload["train"]["eye_nll"])
        self.assertGreaterEqual(payload["fit_seconds"], 0)
        self.assertGreater(payload["peak_rss_gib"], 0)
        self.assertEqual(list((self.root / "results").rglob("*.*")), [self.result_path()])

    def test_smoke_task_loads_three_trials_per_subset_and_never_saves(self):
        with patch.object(common, "load_data", wraps=common.load_data) as load:
            with patch.object(common, "atomic_save") as save:
                script.fit_one(self.task(smoke=True))
        self.assertEqual([call.kwargs["trial_limit"] for call in load.call_args_list], [3, 3])
        save.assert_not_called()
        self.optimizer.assert_called_once()
        self.assertFalse((self.root / "results").exists())

    def test_smoke_cli_runs_one_seed_and_never_freezes_or_saves(self):
        read_text = Path.read_text

        def fake_memory(path, *args, **kwargs):
            if path == Path("/proc/meminfo"):
                return "MemAvailable: 1073741824 kB\n"
            return read_text(path, *args, **kwargs)

        with patch.object(Path, "read_text", fake_memory):
            with patch.object(common, "freeze_selection") as freeze:
                self.main("--count", "2", "--smoke-test", "--select")
        self.optimizer.assert_called_once()
        self.assertEqual(self.optimizer.call_args.args[3].optimizer_options["lbfgsb_maxiter"], 2)
        freeze.assert_not_called()
        self.assertFalse((self.root / "results").exists())

    def test_score_disagreement_or_nonfinite_objective_never_saves(self):
        for bad in ("disagreement", "nonfinite"):
            with self.subTest(bad=bad):
                def invalid_fit(*args, **kwargs):
                    result = mock_fit(*args, **kwargs)
                    if bad == "nonfinite":
                        return replace(result, regularization_penalty=np.inf)
                    return replace(result, score=replace(result.score, exploration_nll=99.0))

                with patch.object(script, "fit_exploration", side_effect=invalid_fit):
                    with self.assertRaisesRegex(ValueError, "disagree"):
                        script.fit_one(self.task())
                self.assertFalse(self.result_path().exists())

    def test_resume_skips_matching_fit_without_rewriting(self):
        script.fit_one(self.task())
        before = self.result_path().read_bytes()
        self.optimizer.reset_mock()
        self.assertIn("pending=0", self.main("--dry-run"))
        self.optimizer.assert_not_called()
        self.assertEqual(self.result_path().read_bytes(), before)

    def test_resume_rejects_full_study_config_and_initial_mismatches(self):
        script.fit_one(self.task())
        original = joblib.load(self.result_path())
        for changed in ("study", "config", "initial_values"):
            with self.subTest(changed=changed):
                payload = deepcopy(original)
                if changed == "study":
                    payload["study"]["folds"]["F1"]["development"] = ["260725"]
                elif changed == "config":
                    payload["config"]["fit"]["regularization"]["accuracy_lambda"] = 0.0
                else:
                    payload["initial_values"][0] += 0.01
                common.atomic_save(payload, self.result_path())
                with self.assertRaisesRegex(ValueError, "Resume mismatch"):
                    self.main("--dry-run")

    def test_expanding_count_keeps_initialization_prefix_and_dry_run_does_not_fit(self):
        script.fit_one(self.task())
        before = self.result_path().read_bytes()
        self.optimizer.reset_mock()
        self.assertIn("pending=2", self.main("--dry-run", "--count", "3"))
        self.optimizer.assert_not_called()
        self.assertEqual(self.result_path().read_bytes(), before)
        self.assertEqual(len(list((self.root / "results").rglob("*.joblib"))), 1)

    def save_candidates(self):
        for index, top1 in enumerate((0.4, 0.6)):
            payload = {**candidate(1234 + index, top1=top1), "study": deepcopy(self.study)}
            common.atomic_save(payload, self.result_path(index))

    def test_freeze_selects_only_validation_and_detects_changed_checkpoint(self):
        self.save_candidates()
        selected = common.freeze_selection(self.study, "00_baseline", "anchor", "F1", 2)
        self.assertEqual(selected["fit_seed"], 1235)
        frozen = joblib.load(common.selection_path(self.study, "00_baseline", "anchor", "F1"))
        self.assertEqual(frozen["study"], self.study)
        self.assertEqual(frozen["sha256"], hashlib.sha256(self.result_path(1).read_bytes()).hexdigest())
        self.assertEqual(common.load_selected(self.study, "00_baseline", "anchor", "F1"), selected)
        common.freeze_selection(self.study, "00_baseline", "anchor", "F1", 2)
        common.atomic_save({**selected, "tampered": True}, self.result_path(1))
        with self.assertRaisesRegex(ValueError, "changed"):
            common.load_selected(self.study, "00_baseline", "anchor", "F1")
        with self.assertRaisesRegex(ValueError, "frozen differently"):
            common.freeze_selection(self.study, "00_baseline", "anchor", "F1", 2)

    def test_frozen_selection_rejects_changed_full_study(self):
        self.save_candidates()
        common.freeze_selection(self.study, "00_baseline", "anchor", "F1", 2)
        self.study["folds"]["F1"]["development"] = ["260725"]
        with self.assertRaisesRegex(ValueError, "changed"):
            common.load_selected(self.study, "00_baseline", "anchor", "F1")

    def test_r0_uses_fold_selected_anchor_observation_parameters(self):
        script.fit_one(self.task())
        selected = common.freeze_selection(self.study, "00_baseline", "anchor", "F1", 1)
        with patch.object(script, "parse_fit_config", wraps=parse_fit_config) as parse:
            self.main("--mode", "R0", "--dry-run")
        fit = parse_fit_config(parse.call_args.args[0], parse.call_args.args[1])
        self.assertEqual(fit.fixed_parameters,
                         {name: selected["params"][name] for name in ("q_near", "a_far", "gamma")})
        self.assertEqual(len(fit.free_parameters), 14)

    def test_freeze_rejects_candidates_from_different_study(self):
        self.save_candidates()
        payload = joblib.load(self.result_path(1))
        payload["study"]["folds"]["F1"]["validation"] = ["260725"]
        common.atomic_save(payload, self.result_path(1))
        with self.assertRaises(ValueError):
            common.freeze_selection(self.study, "00_baseline", "anchor", "F1", 2)

    def test_current_score_matches_replay_and_metrics_without_optimization(self):
        data, geometry, model, frame = self.load()
        fit = parse_fit_config(self.config["fit"], model)
        values = np.array([(p.lower + p.upper) / 2 for p in fit.free_parameters])
        params = decode_parameters(values, model, fit)
        replay = run_model(data, geometry, model, params)
        score = score_model(data, geometry, model, params, include_accuracy=True)
        metrics = common.eye_metrics(replay.fixation_probabilities, replay.fixation_losses, data, frame.session_id)
        self.assertEqual(score.prediction_count, 3)
        self.assertAlmostEqual(score.exploration_nll, replay.score.exploration_nll, places=11)
        self.assertAlmostEqual(score.exploration_nll, metrics["eye_nll"], places=11)
        self.assertTrue(np.isfinite(score.accuracy_loss))
        np.testing.assert_array_equal(metrics["trial_prediction_count"], [0, 2, 1])

    def test_current_replay_is_causal_for_current_target_future_and_terminal_choice(self):
        selected = self.frame.index[self.frame.trial_uid.isin([90, 31, 19])]
        for index, sequence in zip(selected, ([1, 3, 7], [1, 4, 9], [1])):
            self.frame.at[index, "fixation_seq"] = sequence
        self.write_data()
        data, geometry, model, _ = self.load()
        fit = parse_fit_config(self.config["fit"], model)
        values = np.array([(p.lower + p.upper) / 2 for p in fit.free_parameters])
        for index, parameter in enumerate(fit.free_parameters):
            if parameter.name == "gamma":
                values[index] = 1.0
            elif parameter.name == "beta_value":
                values[index] = 1.0
        params = decode_parameters(values, model, fit)
        replay = run_model(data, geometry, model, params)
        np.testing.assert_allclose(replay.fixation_probabilities[0, :2],
                                   replay.fixation_probabilities[1, :2], rtol=0, atol=1e-13)
        np.testing.assert_allclose(replay.fixation_probabilities[0, 0],
                                   replay.fixation_probabilities[2, 0], rtol=0, atol=1e-13)
        self.assertGreater(np.max(np.abs(replay.fixation_probabilities[0, 2]
                                        - replay.fixation_probabilities[1, 2])), 1e-7)
        for index in selected:
            self.frame.at[index, "fixation_seq"] = [1, 14]
            self.frame.at[index, "chosen_path"] = geometry.paths[7].copy()
            self.frame.at[index, "optimal_path"] = geometry.paths[6].copy()
        self.write_data()
        changed = run_model(self.load()[0], geometry, model, params)
        np.testing.assert_allclose(replay.fixation_probabilities[:2, :2],
                                   changed.fixation_probabilities[:2, :2], rtol=0, atol=1e-13)

    def freeze_r0(self):
        script.fit_one(self.task())
        payload = joblib.load(self.result_path())
        payload["model"] = "R0"
        path = common.result_path(self.study, "00_baseline", "R0", "F1", 1234)
        common.atomic_save(payload, path)
        common.freeze_selection(self.study, "00_baseline", "R0", "F1", 1)
        return common.selection_path(self.study, "00_baseline", "R0", "F1").with_name("evaluation.joblib")

    def test_evaluate_requires_every_r0_fold_frozen_before_loading_any_development(self):
        self.study["folds"]["F2"] = deepcopy(self.study["folds"]["F1"])
        self.write_study()
        evaluation_path = self.freeze_r0()
        with patch.object(common, "load_data") as load:
            with patch.object(evaluate, "run_model") as replay:
                with self.assertRaises(FileNotFoundError):
                    evaluate.main(["--study", str(self.study_path)])
        load.assert_not_called()
        replay.assert_not_called()
        self.assertFalse(evaluation_path.exists())

    def test_evaluate_only_scores_development_and_reuses_identical_selection(self):
        path = self.freeze_r0()
        with patch.object(common, "load_data", wraps=common.load_data) as load:
            with patch.object(evaluate, "run_model", side_effect=mock_run) as replay:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(evaluate.main(["--study", str(self.study_path)]), 0)
                    before = path.read_bytes()
                    self.assertEqual(evaluate.main(["--study", str(self.study_path)]), 0)
        self.assertEqual([call.args[2] for call in load.call_args_list], ["development"])
        replay.assert_called_once()
        self.assertEqual(path.read_bytes(), before)
        payload = joblib.load(path)
        self.assertEqual(payload["study"], self.study)
        self.assertEqual(payload["fit_seed"], 1234)
        self.assertEqual(payload["development"]["prediction_count"], 4)
        np.testing.assert_array_equal(payload["development"]["trial_ids"], [4, 5])
        self.assertNotIn("test", payload)

    def test_evaluate_rejects_existing_output_for_different_selection(self):
        path = self.freeze_r0()
        common.atomic_save({"selection": {"fit_seed": 999}}, path)
        with patch.object(common, "load_data") as load:
            with self.assertRaisesRegex(ValueError, "different selection"):
                evaluate.main(["--study", str(self.study_path)])
        load.assert_not_called()


class EyeMetricTests(unittest.TestCase):
    def setUp(self):
        self.data = SimpleNamespace(
            trial_count=4, max_fixations=3, lengths=np.array([0, 2, 1, 1]),
            fixations=np.array([[-1, -1, -1], [1, 2, -1], [3, -1, -1], [14, -1, -1]]),
            trial_ids=np.array([90, 31, 19, 22]),
        )
        self.sessions = ["A", "A", "A", "B"]
        self.prob = np.full((4, 3, 14), np.nan)
        self.loss = np.full((4, 3), np.nan)
        self.prob[1, 0] = [0.5, 0.5] + [0.0] * 12
        self.prob[1, 1] = [0.5, 0.5] + [0.0] * 12
        self.prob[2, 0] = [0.5, 0.25, 0.25] + [0.0] * 11
        self.prob[3, 0] = [0.0] * 13 + [1.0]
        self.loss[1, :2] = np.log(2)
        self.loss[2, 0] = np.log(4)
        self.loss[3, 0] = 0.0

    def metrics(self):
        return common.eye_metrics(self.prob, self.loss, self.data, self.sessions)

    def test_top1_top2_stable_ties_brier_and_prediction_vs_session_weighting(self):
        metrics = self.metrics()
        self.assertEqual(metrics["prediction_count"], 4)
        self.assertEqual(metrics["trial_count"], 4)
        self.assertEqual(metrics["eye_top1"], 0.5)
        self.assertEqual(metrics["eye_top2"], 0.75)
        self.assertAlmostEqual(metrics["eye_nll"], 4 * np.log(2))
        self.assertAlmostEqual(metrics["eye_nll_mean"], np.log(2))
        self.assertAlmostEqual(metrics["brier"], (0.5 + 0.5 + 0.875) / 4)
        self.assertAlmostEqual(metrics["session_mean_top1"], (1 / 3 + 1) / 2)
        np.testing.assert_array_equal(metrics["trial_prediction_count"], [0, 2, 1, 1])
        np.testing.assert_array_equal(metrics["trial_eye_hits1"], [0, 1, 0, 1])
        np.testing.assert_array_equal(metrics["trial_eye_hits2"], [0, 2, 0, 1])
        np.testing.assert_allclose(metrics["trial_eye_nll"], [0, 2 * np.log(2), np.log(4), 0])
        np.testing.assert_array_equal(metrics["step_count"], [3, 1, 0])
        np.testing.assert_allclose(metrics["step_top1"], [2 / 3, 0, np.nan])
        np.testing.assert_allclose(metrics["step_top2"], [2 / 3, 1, np.nan])

    def test_calibration_includes_probability_one_and_confusion_has_fixed_orientation(self):
        metrics = self.metrics()
        np.testing.assert_array_equal(metrics["calibration_count"], [0, 0, 0, 0, 0, 3, 0, 0, 0, 1])
        self.assertEqual(metrics["calibration_confidence_sum"][5], 1.5)
        self.assertEqual(metrics["calibration_hit_sum"][5], 1)
        self.assertEqual(metrics["calibration_confidence_sum"][9], 1)
        confusion = metrics["confusion"]
        self.assertEqual(confusion.shape, (14, 14))
        self.assertEqual(confusion.sum(), 4)
        for row, col in ((0, 0), (1, 0), (2, 0), (13, 13)):
            self.assertEqual(confusion[row, col], 1)

    def test_padding_nan_inf_and_arbitrary_values_do_not_contribute(self):
        before = self.metrics()
        active = np.arange(3)[None, :] < self.data.lengths[:, None]
        self.prob[~active] = np.inf
        self.loss[~active] = -999.0
        after = self.metrics()
        for key in ("prediction_count", "eye_nll", "eye_top1", "eye_top2", "brier"):
            self.assertEqual(before[key], after[key])

    def test_all_empty_data_and_nonfinite_active_predictions_are_rejected(self):
        for field in ("probability", "loss", "empty"):
            with self.subTest(field=field):
                prob, loss = self.prob.copy(), self.loss.copy()
                data = deepcopy(self.data)
                if field == "probability":
                    prob[1, 0, 0] = np.nan
                elif field == "loss":
                    loss[1, 0] = np.inf
                else:
                    data.lengths[:] = 0
                with self.assertRaisesRegex(ValueError, "nonempty"):
                    common.eye_metrics(prob, loss, data, self.sessions)

    def test_empty_only_session_does_not_poison_session_equal_mean(self):
        self.sessions[0] = "empty-only"
        metrics = self.metrics()
        self.assertAlmostEqual(metrics["session_mean_top1"], (1 / 3 + 1) / 2)


class SelectionTests(unittest.TestCase):
    def test_nll_guard_is_inclusive_at_point_zero_one(self):
        minimum = candidate(1234, 1.0, 0.1)
        boundary = candidate(1235, 1.01, 0.6)
        outside = candidate(1236, np.nextafter(1.01, np.inf), 1.0)
        self.assertIs(common.select_result([outside, minimum, boundary]), boundary)

    def test_ties_use_nll_parameter_count_then_seed(self):
        cases = [
            (candidate(1234, 1.005), candidate(1235, 1.0)),
            (candidate(1234, parameters=18), candidate(1235, parameters=17)),
            (candidate(1235), candidate(1234)),
        ]
        for loser, winner in cases:
            with self.subTest(loser=loser, winner=winner):
                self.assertIs(common.select_result([loser, winner]), winner)
                self.assertIs(common.select_result([winner, loser]), winner)

    def test_train_development_choice_and_objective_cannot_select_seed(self):
        winner, loser = candidate(1234, top1=0.6), candidate(1235, top1=0.5)
        winner.update(development=dict(eye_top1=0.0), train=dict(eye_top1=0.0), objective=999)
        loser.update(development=dict(eye_top1=1.0), train=dict(eye_top1=1.0), objective=0)
        winner["validation"]["choice_nll"] = 999
        loser["validation"]["choice_nll"] = 0
        self.assertIs(common.select_result([loser, winner]), winner)


if __name__ == "__main__":
    unittest.main()
