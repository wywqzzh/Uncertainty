"""Temporary-data readout integration tests with mocked optimization only."""

import contextlib
from dataclasses import asdict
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
from scipy.special import logsumexp
import yaml

from scripts.descriptive.belief_prediction import common
from scripts.descriptive.belief_prediction.readout import evaluate, fit as script
from uncertainty.benchmarks import belief_readout as br
from uncertainty.categorical import (
    CategoricalParams, decode_parameters, parse_fit_config, parse_model_config, run_model,
)
from uncertainty.task import make_geometry

try:
    import torch
except ImportError:
    torch = None


ROOT = Path(__file__).resolve().parents[1]
TRAIN_NETWORK = script.train_network


def no_optimize(objective, initial, **kwargs):
    value, gradient = objective(initial)
    return SimpleNamespace(x=initial.copy(), fun=value, jac=gradient, success=False,
                           message="mock iteration limit", nit=1, nfev=1)


class PipelineFixture(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for module in (common, script, evaluate):
            mocked = patch.object(module, "ROOT", self.root)
            mocked.start()
            self.addCleanup(mocked.stop)
        self.config = yaml.safe_load((ROOT / "scripts/descriptive/sequence/configs/baseline.yaml").read_text())
        model = parse_model_config(self.config["model"])
        fit = parse_fit_config(self.config["fit"], model)
        chosen = dict(q_near=.78, a_far=.16, gamma=1.3)
        values = np.array([chosen.get(p.name, .1) for p in fit.free_parameters])
        self.params = asdict(decode_parameters(values, model, fit))
        self.study = dict(
            dataset="synthetic", path="synthetic.joblib", sha256="", output="results",
            seed=1234, initial_total=100, nll_tolerance=.01,
            folds={
                "F1": dict(train=["260717", "260719"], validation=["260721", "260722"],
                           development=["260723", "260724"]),
                "F2": dict(train=["260717", "260719", "260721", "260722"],
                           validation=["260723", "260724"], development=["260725", "260726"]),
            }, excluded_test_sessions=["260805", "260806", "260807"],
        )
        paths = make_geometry(1).paths
        self.frame = pd.DataFrame([
            dict(trial_uid=uid, session_id=session, choice_valid=valid,
                 node_values=np.resize(np.arange(1, 7, dtype=np.float64), 14),
                 fixation_seq=sequence, chosen_path=paths[uid % 8].copy(), optimal_path=paths[0].copy())
            for uid, session, valid, sequence in [
                (90, "260717", True, []), (2, "260721", True, []),
                (31, "260717", True, [1, 3, 1]), (41, "260723", True, [2, 5]),
                (19, "260719", True, [2]), (6, "260721", True, [1, 4]),
                (7, "260722", True, [3]), (42, "260724", True, [14]),
                (51, "260725", True, [1, 7]), (52, "260726", True, [8]),
                (100, "260717", False, [0]), (101, "260805", True, [0]),
            ]
        ])
        self.study_path = self.root / "study.yaml"
        self.write_source()
        self.anchor = dict(config=self.config, params=self.params)
        for fold in self.study["folds"]:
            payload = dict(self.anchor, study=self.study, fit_seed=1234,
                           validation=dict(eye_nll_mean=1., eye_top1=.5), parameter_count=17)
            for kind in ("anchor", "R0"):
                path = common.result_path(self.study, "00_baseline", kind, fold, 1234)
                common.atomic_save(payload, path)
                common.freeze_selection(self.study, "00_baseline", kind, fold, 1)
        optimizer = patch.object(script, "minimize", side_effect=no_optimize)
        self.optimizer = optimizer.start()
        self.addCleanup(optimizer.stop)
        neural = patch.object(script, "train_network", side_effect=self.fake_network)
        self.neural = neural.start()
        self.addCleanup(neural.stop)
        commit = patch.object(common, "code_commit", return_value="synthetic-commit")
        commit.start()
        self.addCleanup(commit.stop)

    def write_source(self):
        path = self.root / self.study["path"]
        joblib.dump(self.frame, path)
        self.study["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.study_path.write_text(yaml.safe_dump(self.study))

    def state(self, subset="train", fold="F1"):
        return script.states(self.study, fold, subset, self.anchor)

    def task(self, kind="R1", reg=0., index=0, fold="F1", smoke=False):
        return str(self.study_path), fold, kind, reg, index, smoke, "cpu"

    def result_path(self, kind="R1", reg=0., index=0, fold="F1"):
        return common.result_path(self.study, script.stage_for(kind), script.variant_name(kind, reg),
                                  fold, self.study["seed"] + index)

    def fake_network(self, kind, train, validation, table, bounds, seed, regularization, device, epochs,
                     *, checkpoint_epoch=None):
        width, hidden = br.NETWORK_SIZES[kind]
        selected_epoch = 1 if checkpoint_epoch is None else checkpoint_epoch
        rng = np.random.default_rng(seed + 100 * selected_epoch)
        weights = {"0.weight": rng.normal(0, .1, (hidden, width)), "0.bias": rng.normal(0, .1, hidden),
                   "2.weight": rng.normal(0, .1, (14, hidden)), "2.bias": rng.normal(0, .1, 14)}
        fitted = dict(weights=weights, bias_weights=np.zeros(len(bounds)), selected_epoch=selected_epoch,
                      history=np.array([[selected_epoch, 2.5, .1]]), parameter_count=sum(w.size for w in weights.values())
                      + len(bounds), converged=False, iterations=1, message="mock network")
        logits = [evaluate.predict(dict(fitted, model=kind), state) for state in (train, validation)]
        return fitted, logits, 5.0

    def run_main(self, *args):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(script.main([
                "--study", str(self.study_path), "--models", "R1", "--folds", "F1", "--count", "1",
                "--max-workers", "1", "--regularizations", "0", *args,
            ]), 0)
        return output.getvalue()

    def save_candidate(self, kind, reg, index, nll, top1, fold="F1", **extra):
        payload = dict(study=self.study, model=kind, fold=fold, fit_seed=1234 + index,
                       regularization=reg, parameter_count=20,
                       validation=dict(eye_nll_mean=nll, eye_top1=top1), **extra)
        common.atomic_save(payload, self.result_path(kind, reg, index, fold))
        return payload

    def save_neural_candidate(self, reg, index, history):
        train, validation = self.state(), self.state("validation")
        table, names = br.categorical_bias_features(train["geometry"], train["config"])
        bounds = [self.config["fit"]["parameters"][name]["bounds"] for name in names]
        epoch, nll, top1 = history[-1]
        fitted, _, _ = self.fake_network("R5", train, validation, table, bounds,
                                         1234 + index, reg, "cpu", epoch, checkpoint_epoch=epoch)
        return self.save_candidate(
            "R5", reg, index, nll, top1,
            config=self.config, anchor_params=self.params, device="cpu", iterations=epoch,
            selected_epoch=epoch, weights=fitted["weights"], bias_weights=fitted["bias_weights"],
            history=np.array(history), train=script.metrics(evaluate.predict(dict(fitted, model="R5"), train), train),
        )

    def selection_metrics(self, nll, top1):
        real_metrics = script.metrics

        def measured(logits, state):
            result = real_metrics(logits, state)
            if state["data"].trial_ids.tolist() == [2, 6, 7]:
                # Prescribed V scores isolate global selection from network fitting.
                result.update(eye_nll_mean=nll, eye_nll=nll * result["prediction_count"], eye_top1=top1)
            return result

        return measured


class ReadoutPipelineTests(PipelineFixture):
    def test_states_are_causal_trial_major_core_rows_with_empty_trials_and_padding(self):
        state = self.state()
        np.testing.assert_array_equal(state["data"].trial_ids, [90, 31, 19])
        np.testing.assert_array_equal(state["current"], [0, 1, 3, 0])
        np.testing.assert_array_equal(state["targets"], [1, 3, 1, 2])
        reference = run_model(state["data"], state["geometry"], state["config"], CategoricalParams(**self.params))
        for key, trajectory in (("means", reference.value_trajectory),
                                ("entropy", reference.uncertainty_trajectory),
                                ("belief", reference.belief_trajectory)):
            expected = np.concatenate([trajectory[row, 1:length + 1]
                                       for row, length in enumerate(state["data"].lengths)])
            np.testing.assert_array_equal(state[key], expected)
            self.assertEqual(state[key].dtype, np.float64)

    def test_current_future_fixations_and_terminal_choice_cannot_change_earlier_features(self):
        before = self.state()
        row = self.frame.index[self.frame.trial_uid == 31][0]
        self.frame.at[row, "fixation_seq"] = [1, 14]
        self.frame.at[row, "chosen_path"] = make_geometry(1).paths[7]
        self.frame.at[row, "optimal_path"] = make_geometry(1).paths[6]
        self.write_source()
        after = self.state()
        for key in ("means", "entropy", "belief", "current"):
            np.testing.assert_array_equal(before[key][:2], after[key][:2])
        np.testing.assert_array_equal(after["targets"], [1, 14, 2])

    def test_flat_metrics_reconstruct_real_trial_and_session_denominators(self):
        state = self.state()
        logits = np.zeros((4, 14))
        logits[np.arange(4), state["targets"] - 1] = 1
        values = script.metrics(logits, state)
        self.assertEqual(values["prediction_count"], 4)
        self.assertEqual(values["trial_count"], 3)
        self.assertEqual(values["eye_top1"], 1.)
        np.testing.assert_array_equal(values["trial_prediction_count"], [0, 3, 1])
        np.testing.assert_array_equal(values["trial_eye_hits1"], [0, 3, 1])
        np.testing.assert_array_equal(values["step_count"], [2, 1, 1])
        self.assertEqual(values["per_session"]["260717"]["prediction_count"], 3)
        self.assertEqual(values["per_session"]["260719"]["prediction_count"], 1)

    def test_interaction_center_and_rank_columns_are_fitted_on_train_only(self):
        with patch.object(common, "load_data", wraps=common.load_data) as load:
            with patch.object(br, "fit_interaction_center", wraps=br.fit_interaction_center) as center:
                with patch.object(br, "independent_feature_columns", wraps=br.independent_feature_columns) as rank:
                    prepared = script.prepare_fold(str(self.study_path), "F1", "R3", False)
        _, _, train, validation, _, _, fitted_center, columns = prepared
        self.assertEqual([call.args[2] for call in load.call_args_list], ["train", "validation"])
        center.assert_called_once()
        rank.assert_called_once()
        np.testing.assert_array_equal(center.call_args.args[0], train["means"])
        np.testing.assert_array_equal(center.call_args.args[1], train["entropy"])
        self.assertEqual(rank.call_args.args[0].shape[0], 4)
        for state in (train, validation):
            np.testing.assert_array_equal(state["prepared"].interaction_center, fitted_center)
            np.testing.assert_array_equal(state["prepared"].columns, columns)

    def test_structured_saved_replay_and_metadata_reproduce_train_validation(self):
        for kind in ("R1", "R2", "R3", "R4"):
            with self.subTest(kind=kind):
                script.fit_one(self.task(kind, reg=.001))
                payload = joblib.load(self.result_path(kind, .001))
                self.assertEqual(payload["study"], self.study)
                self.assertEqual(payload["config"], self.config)
                self.assertEqual(payload["anchor_params"], self.params)
                self.assertEqual(payload["code_commit"], "synthetic-commit")
                self.assertNotIn("development", payload)
                self.assertFalse(payload["converged"])
                for subset in ("train", "validation"):
                    state = self.state(subset)
                    actual = script.metrics(evaluate.predict(payload, state), state)
                    for key in ("eye_nll", "eye_top1", "eye_top2", "brier"):
                        self.assertAlmostEqual(actual[key], payload[subset][key], places=12)
                self.assertAlmostEqual(payload["objective"], payload["objective_mean"] * 4)

    def test_same_seed_initialization_is_paired_across_regularization(self):
        for reg in (0., .0001, .001):
            script.fit_one(self.task(reg=reg))
        starts = [joblib.load(self.result_path(reg=reg))["initial_values"] for reg in (0., .0001, .001)]
        for start in starts[1:]:
            np.testing.assert_array_equal(start, starts[0])
        np.testing.assert_array_equal(self.optimizer.call_args.args[1], starts[0])
        self.assertEqual(self.optimizer.call_args.kwargs["method"], "L-BFGS-B")

    def test_first_structured_seed_exactly_embeds_frozen_r0_prediction(self):
        state = self.state()
        baseline = run_model(state["data"], state["geometry"], state["config"],
                             CategoricalParams(**self.params))
        expected = baseline.fixation_probabilities[state["active"]]
        for kind in ("R1", "R2", "R3", "R4"):
            with self.subTest(kind=kind):
                script.fit_one(self.task(kind))
                payload = joblib.load(self.result_path(kind))
                np.testing.assert_array_equal(payload["initial_values"], payload["theta"])
                logits = evaluate.predict(payload, state)
                np.testing.assert_allclose(np.exp(logits - logsumexp(logits, axis=1, keepdims=True)),
                                           expected, rtol=0, atol=1e-12)

    def test_smoke_structured_and_neural_do_not_save_or_load_development(self):
        before = {path: path.read_bytes() for path in self.root.rglob("*.joblib")}
        for kind in ("R1", "R3", "R4", "R5", "B1", "B2", "B3"):
            with self.subTest(kind=kind):
                with patch.object(common, "load_data", wraps=common.load_data) as load:
                    with patch.object(common, "atomic_save") as save:
                        script.fit_one(self.task(kind, smoke=True))
                self.assertEqual([call.args[2] for call in load.call_args_list], ["train", "validation"])
                self.assertEqual([call.kwargs["trial_limit"] for call in load.call_args_list], [3, 3])
                save.assert_not_called()
        self.assertEqual(before, {path: path.read_bytes() for path in self.root.rglob("*.joblib")})
        self.assertEqual(self.optimizer.call_args.kwargs["options"]["maxiter"], 3)
        self.assertEqual(self.neural.call_args.args[-1], 3)

    def test_cli_smoke_cannot_freeze_even_with_select(self):
        read_text = Path.read_text

        def memory(path, *args, **kwargs):
            if path == Path("/proc/meminfo"):
                return "MemAvailable: 1073741824 kB\n"
            return read_text(path, *args, **kwargs)

        with patch.object(Path, "read_text", memory):
            with patch.object(script, "freeze") as freeze:
                output = self.run_main("--smoke-test", "--select", "--count", "20")
        self.assertIn("pending=1", output)
        self.optimizer.assert_called_once()
        freeze.assert_not_called()
        self.assertFalse(self.result_path().exists())

    def test_regularization_and_seed_pool_uses_one_inclusive_nll_guard_and_v_only(self):
        self.save_candidate("R1", 0., 0, 1., .2, development=dict(eye_top1=1.))
        self.save_candidate("R1", 0., 1, 1.011, 1.)
        self.save_candidate("R1", .001, 0, 1.01, .8, development=dict(eye_top1=0.))
        self.save_candidate("R1", .001, 1, 1.01, .8)
        best = script.freeze(self.study, "R1", "F1", 2, [0., .001])
        self.assertEqual((best["regularization"], best["fit_seed"]), (.001, 1234))
        selected = common.load_selected(self.study, "01_readout", "R1", "F1")
        self.assertEqual(selected, best)
        with self.assertRaisesRegex(ValueError, "frozen differently"):
            script.freeze(self.study, "R1", "F1", 1, [0.])

    def test_neural_pool_guard_uses_lowest_epoch_nll_not_only_saved_checkpoint_nll(self):
        first = self.save_neural_candidate(0., 0, [(1, 1., .7), (2, 1.009, .8)])
        self.save_neural_candidate(0., 1, [(1, 1.018, .9)])
        with patch.object(script, "metrics", side_effect=self.selection_metrics(1.009, .8)):
            best = script.freeze(self.study, "R5", "F1", 2, [0.])
        self.assertEqual(best["fit_seed"], 1234)
        self.assertEqual(best["selected_epoch"], 2)
        self.neural.assert_not_called()
        self.assertNotIn("checkpoints", first)
        self.assertNotIn("checkpoints", best)
        for name, weights in first["weights"].items():
            np.testing.assert_array_equal(best["weights"][name], weights)

    def test_global_neural_selection_restores_earlier_epoch_and_materializes_a_v_only(self):
        self.save_neural_candidate(0., 0, [(1, 1.015, .7)])
        self.save_neural_candidate(.001, 0, [(1, 1.02, .8), (2, 1.029, .9)])
        raw_path = self.result_path("R5", .001)
        raw_bytes = raw_path.read_bytes()
        measured = self.selection_metrics(1.02, .8)
        with patch.object(script, "metrics", side_effect=measured):
            with patch.object(script, "states", wraps=script.states) as states:
                best = script.freeze(self.study, "R5", "F1", 1, [0., .001])
        self.assertEqual(best["regularization"], .001)
        self.assertEqual(best["selected_epoch"], 1)
        self.assertNotIn("checkpoints", best)
        self.assertEqual([call.args[2] for call in states.call_args_list], ["train", "validation"])
        self.assertEqual(best["source_fit"], str(raw_path.relative_to(self.root)))
        self.assertEqual(best["source_fit_sha256"], hashlib.sha256(raw_bytes).hexdigest())
        self.assertEqual(raw_path.read_bytes(), raw_bytes)
        self.neural.assert_called_once()
        call = self.neural.call_args
        self.assertEqual(call.args[0], "R5")
        self.assertEqual(call.args[5:8], (1234, .001, "cpu"))
        self.assertGreaterEqual(call.args[8], 1)
        self.assertEqual(call.kwargs, {"checkpoint_epoch": 1})
        expected, _, _ = self.fake_network(*call.args, **call.kwargs)
        for name, weights in expected["weights"].items():
            np.testing.assert_array_equal(best["weights"][name], weights)
        for subset in ("train", "validation"):
            state = self.state(subset)
            actual = measured(evaluate.predict(best, state), state)
            self.assertAlmostEqual(best[subset]["eye_nll"], actual["eye_nll"], places=12)
            self.assertEqual(best[subset]["eye_top1"], actual["eye_top1"])
        selected = common.load_selected(self.study, "01_readout", "R5", "F1")
        self.assertEqual(selected["selected_epoch"], 1)
        self.assertNotIn("development", selected)
        self.assertAlmostEqual(selected["objective"], selected["objective_mean"] * 4)
        path = common.selection_path(self.study, "01_readout", "R5", "F1").with_name("selected_checkpoint.joblib")
        before = path.read_bytes()
        with patch.object(script, "metrics", side_effect=measured):
            script.freeze(self.study, "R5", "F1", 1, [0., .001])
        self.assertEqual(path.read_bytes(), before)

    def test_neural_replay_metric_drift_is_rejected_before_freezing(self):
        self.save_neural_candidate(0., 0, [(1, 1.015, .7)])
        self.save_neural_candidate(.001, 0, [(1, 1.02, .8), (2, 1.029, .9)])
        for nll, top1 in ((1.02 + 2e-10, .8), (1.02, .7)):
            with self.subTest(nll=nll, top1=top1):
                with patch.object(script, "metrics", side_effect=self.selection_metrics(nll, top1)):
                    with self.assertRaisesRegex(ValueError, "recorded validation"):
                        script.freeze(self.study, "R5", "F1", 1, [0., .001])
                path = common.selection_path(self.study, "01_readout", "R5", "F1")
                self.assertFalse(path.exists())
                self.assertFalse(path.with_name("selected_checkpoint.joblib").exists())

    def test_neural_fit_saves_one_weight_set_and_numeric_history_only(self):
        script.fit_one(self.task("R5"))
        saved = joblib.load(self.result_path("R5"))
        self.assertNotIn("checkpoints", saved)
        self.assertNotIn("frontier", saved)
        self.assertEqual(set(saved["weights"]), {"0.weight", "0.bias", "2.weight", "2.bias"})
        self.assertEqual(saved["history"].shape[1], 3)
        self.assertNotEqual(saved["history"].dtype, np.dtype(object))

    def test_nonfinite_optimizer_objective_is_rejected_without_saving(self):
        def invalid(*args, **kwargs):
            result = no_optimize(*args, **kwargs)
            result.fun = np.nan
            return result

        with patch.object(script, "minimize", side_effect=invalid):
            with self.assertRaises(ValueError):
                script.fit_one(self.task())
        self.assertFalse(self.result_path().exists())

    def test_resume_matching_result_is_read_only_and_anchor_change_rejected(self):
        script.fit_one(self.task())
        path = self.result_path()
        before = path.read_bytes()
        self.optimizer.reset_mock()
        self.assertIn("pending=0", self.run_main("--dry-run"))
        self.optimizer.assert_not_called()
        self.assertEqual(path.read_bytes(), before)
        old = joblib.load(path)
        old["anchor_selection"]["sha256"] = "0" * 64
        common.atomic_save(old, path)
        with self.assertRaisesRegex(ValueError, "Resume mismatch"):
            self.run_main("--dry-run")

    def test_evaluate_barrier_checks_all_requested_models_and_folds_before_any_d(self):
        models = ["R1", "R2"]
        for kind in models:
            for fold in self.study["folds"]:
                if (kind, fold) == ("R2", "F2"):
                    continue
                script.fit_one(self.task(kind, fold=fold))
                script.freeze(self.study, kind, fold, 1, [0.])
        with patch.object(evaluate, "states") as states:
            with patch.object(evaluate, "predict") as predict:
                with self.assertRaises(FileNotFoundError):
                    evaluate.main(["--study", str(self.study_path), "--models", *models])
        states.assert_not_called()
        predict.assert_not_called()
        self.assertEqual(list(self.root.rglob("evaluation.joblib")), [])

    def test_evaluate_scores_only_d_once_after_all_requested_models_and_folds_frozen(self):
        models = ["R1", "R2"]
        for kind in models:
            for fold in self.study["folds"]:
                script.fit_one(self.task(kind, fold=fold))
                script.freeze(self.study, kind, fold, 1, [0.])
        with patch.object(evaluate, "states", wraps=evaluate.states) as states:
            with contextlib.redirect_stdout(io.StringIO()):
                args = ["--study", str(self.study_path), "--models", *models]
                self.assertEqual(evaluate.main(args), 0)
                before = {p: p.read_bytes() for p in self.root.rglob("evaluation.joblib")}
                self.assertEqual(evaluate.main(args), 0)
        self.assertEqual(len(before), 4)
        self.assertEqual([call.args[2] for call in states.call_args_list], ["development"] * 4)
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob("evaluation.joblib")})
        for kind in models:
            for fold, ids in (("F1", [41, 42]), ("F2", [51, 52])):
                path = common.selection_path(self.study, "01_readout", kind, fold).with_name("evaluation.joblib")
                payload = joblib.load(path)
                np.testing.assert_array_equal(payload["development"]["trial_ids"], ids)
                self.assertNotIn("test", payload)


@unittest.skipIf(torch is None, "torch checks require the BayesianBrain environment")
class NeuralPipelineTests(PipelineFixture):
    def test_saved_numpy_neural_logits_match_torch_for_every_network_kind(self):
        state = self.state()
        table, names = br.categorical_bias_features(state["geometry"], state["config"])
        for kind in ("R5", "B1", "B2", "B3"):
            with self.subTest(kind=kind):
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(37)
                    network = br.make_network(kind)
                bias = np.linspace(-.2, .3, len(names))
                payload = dict(model=kind, weights={k: v.detach().numpy().copy()
                                                    for k, v in network.state_dict().items()},
                               bias_weights=bias)
                path = self.root / f"{kind}.joblib"
                joblib.dump(payload, path)
                loaded = joblib.load(path)
                inputs = br.network_inputs(kind, state["means"], state["entropy"], state["belief"])
                with torch.no_grad():
                    expected = br.torch_readout_logits(network, torch.tensor(inputs), torch.tensor(bias),
                                                       torch.tensor(table), torch.tensor(state["current"])).numpy()
                actual = evaluate.predict(loaded, state)
                self.assertEqual(actual.dtype, np.float64)
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
                self.assertAlmostEqual(script.metrics(actual, state)["eye_nll"],
                                       script.metrics(expected, state)["eye_nll"], places=12)

    def test_network_epoch_frontier_retains_earlier_checkpoint_after_nll_minimum_moves(self):
        prepared = script.prepare_fold(str(self.study_path), "F1", "R5", True)
        _, _, train, validation, table, names, _, _ = prepared
        bounds = [self.config["fit"]["parameters"][name]["bounds"] for name in names]
        original_logits = br.torch_readout_logits
        # Epochs 1/2/3: best Top1 becomes ineligible; epoch 1 must survive.
        nlls, correct = [1.02, 1.028, 1.015], [2, 3, 1]
        targets = validation["targets"] - 1
        val_logits = []
        for nll, count in zip(nlls, correct):
            probabilities = np.full((len(targets), 14), (1 - np.exp(-nll)) / 13)
            probabilities[np.arange(len(targets)), targets] = np.exp(-nll)
            for row in range(count, len(targets)):
                wrong = (targets[row] + 1) % 14
                probabilities[row] = (1 - np.exp(-nll) - .5) / 12
                probabilities[row, targets[row]] = np.exp(-nll)
                probabilities[row, wrong] = .5
            val_logits.append(torch.tensor(np.log(probabilities)))

        for checkpoint_epoch in (None, 2, 4):
            with self.subTest(checkpoint_epoch=checkpoint_epoch):
                calls, updates, active_network = 0, 0, None

                def scheduled(network, inputs, bias, features, current):
                    nonlocal calls, active_network
                    active_network = network
                    calls += 1
                    if calls in (3, 6, 9):
                        return val_logits[calls // 3 - 1]
                    return original_logits(network, inputs, bias, features, current)

                def marked_update(*args, **kwargs):
                    nonlocal updates
                    updates += 1
                    with torch.no_grad():
                        active_network[2].bias.fill_(updates)

                with patch.object(torch.optim.Adam, "step", side_effect=marked_update):
                    with patch.object(br, "torch_readout_logits", side_effect=scheduled):
                        if checkpoint_epoch == 4:
                            with self.assertRaisesRegex(ValueError, "selected epoch"):
                                TRAIN_NETWORK("R5", train, validation, table, bounds, 1234,
                                              .001, "cpu", 3, checkpoint_epoch=4)
                            continue
                        fitted, logits, objective = TRAIN_NETWORK(
                            "R5", train, validation, table, bounds, 1234, .001, "cpu", 3,
                            checkpoint_epoch=checkpoint_epoch)
                selected_epoch = 1 if checkpoint_epoch is None else checkpoint_epoch
                self.assertEqual(fitted["selected_epoch"], selected_epoch)
                np.testing.assert_array_equal(fitted["weights"]["2.bias"], np.full(14, selected_epoch))
                np.testing.assert_allclose(fitted["history"][:, 1], nlls, rtol=0, atol=1e-12)
                self.assertEqual(fitted['training_history'].shape, (3,))
                self.assertEqual(fitted['minimum_training_readout_objective'], fitted['training_history'].min())
                self.assertNotIn("checkpoints", fitted)
                self.assertNotIn("frontier", fitted)
                self.assertTrue(np.isfinite(objective))
                self.assertEqual(len(logits), 2)


if __name__ == "__main__":
    unittest.main()
