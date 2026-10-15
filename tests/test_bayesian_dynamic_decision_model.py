"""Bayesian dynamic decision model tests."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import joblib

import numpy as np
import yaml

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from uncertainty.bayesian_dynamic_decision import (
        BeliefFilter,
        CategoricalModel,
        TrialTensors,
        load_fitted_model,
        simulate_trial,
    )
    from uncertainty.task import make_geometry, prepare_trials
    from scripts.descriptive.bayesian_dynamic_decision.common import SCHEMA, evaluate_prediction, load_result


ROOT = Path(__file__).resolve().parents[1]


def manual_update(belief, true_index, kernel):
    joint = belief[:, None, :] * kernel
    denominator = joint.sum(-1, keepdims=True)
    weights = kernel[np.arange(belief.shape[0])[:, None], np.arange(6)[None, :], true_index[:, None]][..., None]
    posterior = (weights * joint / np.where(denominator == 0, 1, denominator)).sum(1)
    return posterior / posterior.sum(-1, keepdims=True)


@unittest.skipIf(torch is None, "Bayesian dynamic decision model requires PyTorch")
class BayesianDynamicDecisionModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(41)
        self.config = yaml.safe_load((ROOT / "tests/fixtures/bayesian_dynamic_decision.yaml").read_text())
        self.geometry = make_geometry(1.)
        self.trials = prepare_trials([
            dict(trial_id=i, node_values=np.resize(np.roll(np.arange(1., 7.), i), 14),
                 fixation_seq=sequence, chosen_path=self.geometry.paths[i], optimal_path=self.geometry.paths[0])
            for i, sequence in enumerate(([1, 3, 3, 7], [2], [], [2, 5]))
        ], self.geometry)
        self.batch = TrialTensors.from_trials(self.trials, self.geometry, range(1, 7))

    def model(self, readout="linear", initial=None, path_features=False, **stop_settings):
        settings = deepcopy(self.config["model"]["belief"])
        if initial is not None:
            settings["initial"] = initial
        belief = BeliefFilter(distances=self.geometry.distances, **settings)
        return CategoricalModel(belief, readout, geometry=self.geometry,
                                path_features=path_features, **stop_settings)

    def test_time_stop_baseline_and_single_steps_match_forward(self):
        baseline = [-4., -2., -.5, .3]
        for mode in ("time_only", "time_belief"):
            for readout in ("local", "linear", "mlp"):
                model = self.model(readout, stop_mode=mode, stop_baseline=baseline)
                fixation, stops, choice, beliefs = self.forward(model)
                for trial, length in enumerate(self.batch.lengths.tolist()):
                    for time in range(length + 1):
                        previous = 0 if time == 0 else int(self.batch.fixations[trial, time - 1])
                        step = model.decision_logits(beliefs[trial, time], previous, fixation_count=time)
                        torch.testing.assert_close(step[1], stops[trial, time])
                        self.assertAlmostEqual(float(stops[trial, time, 1] - stops[trial, time, 0]),
                                               baseline[min(time, len(baseline) - 1)], places=13)
                        if time < length:
                            torch.testing.assert_close(step[0], fixation[trial, time])
                        if time == length:
                            torch.testing.assert_close(step[2], choice[trial])

    def test_time_stop_loss_is_complete_trial_likelihood_and_ignores_alpha(self):
        model = self.model(stop_mode="time_only", stop_baseline=[-2., -1., 0., 1.], stop_smoothness=0.)
        model.accuracy_lambda = model.choice_lambda = model.gamma_lambda = 0.
        lengths = torch.tensor([3, 1, 0])
        fixations = torch.tensor([[1, 2, 3], [4, -999, -999], [-999, -999, -999]])
        fixation_logits = torch.full((3, 3, 14), -1000., dtype=torch.float64)
        for trial, length in enumerate(lengths):
            for time in range(int(length)):
                fixation_logits[trial, time, fixations[trial, time] - 1] = 1000.
        stops = torch.tensor([2., 0.], dtype=torch.float64).expand(3, 4, 2).clone()
        states = torch.arange(4)[None, :]
        stops[states > lengths[:, None]] = torch.tensor([-1000., 1000.], dtype=torch.float64)
        choice = torch.zeros((3, 8), dtype=torch.float64)
        logp = torch.tensor([2., 0.], dtype=torch.float64).log_softmax(0)
        expected = -(4 * logp[0] + 3 * logp[1]) / 3
        for alpha in (.1, .5, .9):
            model.stop_continue_weight = alpha
            loss = model.loss(fixation_logits, stops, choice, fixations, lengths, torch.zeros(3, dtype=torch.long), 1.)
            torch.testing.assert_close(loss, expected, rtol=0., atol=1e-14)
        loss = model.loss(fixation_logits[:, :0], stops[:, :1], choice, fixations[:, :0],
                          torch.zeros(3, dtype=torch.long), torch.zeros(3, dtype=torch.long), 1.)
        torch.testing.assert_close(loss, -logp[1], rtol=0., atol=1e-14)

    def test_time_belief_gradients_padding_and_smoothness(self):
        model = self.model(initial=dict(q_near=.81, a_far=.15, gamma=2.1),
                           stop_mode="time_belief", stop_baseline=[-3., -2., -.5, .4, 1.])
        with torch.no_grad():
            model.stop_head.weight.normal_(0., .1)
        parameters = tuple(model.parameters())
        loss = self.loss(model)
        expected = torch.autograd.grad(loss, parameters)
        self.assertTrue(all(torch.isfinite(g).all() for g in expected))
        for name in ("stop_baseline", "stop_encoder.0.weight", "stop_head.weight", "belief.log_gamma"):
            index = list(dict(model.named_parameters())).index(name)
            self.assertGreater(float(expected[index].abs().sum()), 0.)
        padded = deepcopy(self.batch)
        padded.fixations = torch.cat((padded.fixations, torch.full((4, 3), -999, dtype=torch.int64)), 1)
        padded_loss = self.loss(model, padded)
        torch.testing.assert_close(padded_loss, loss, rtol=0., atol=1e-14)
        for actual, target in zip(torch.autograd.grad(padded_loss, parameters), expected):
            torch.testing.assert_close(actual, target, rtol=1e-10, atol=1e-12)
        expected_penalty = .01 * model.stop_baseline.diff(n=2).square().mean()
        torch.testing.assert_close(model.stop_penalty(), expected_penalty)

    def test_time_stop_simulation_uses_completed_fixation_count(self):
        model = self.model(stop_mode="time_only", stop_baseline=[-100., -100., 100.])
        result = simulate_trial(model, self.trials.node_values[0], self.geometry,
                                max_fixations=5, policy="deterministic")
        self.assertEqual(len(result.fixations), 2)
        self.assertTrue(result.stopped)
        sequence = torch.tensor(result.fixations[None])
        replay = model(self.batch.value_indices[:1], sequence, torch.tensor([2]))
        np.testing.assert_allclose(result.stop_probabilities, replay[1][0].softmax(-1).detach().numpy(), atol=1e-14)
        np.testing.assert_allclose(result.beliefs, replay[3][0].detach().numpy(), atol=1e-13)

    def test_time_stop_checkpoint_roundtrip(self):
        for mode in ("time_only", "time_belief"):
            baseline = [-4., -2., -1., 0., .5]
            model = self.model(stop_mode=mode, stop_baseline=baseline)
            config = self.checkpoint_config()
            config["model"].update(stop_mode=mode, stop_baseline=baseline)
            result = {"config": config, "state_dict": {
                name: value.detach().numpy().copy() for name, value in model.state_dict().items()
            }}
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "fit.joblib"
                joblib.dump(result, path)
                restored, _, _ = load_fitted_model(path)
            for actual, expected in zip(self.forward(restored), self.forward(model)):
                torch.testing.assert_close(actual, expected, rtol=0., atol=0.)

    def forward(self, model, batch=None):
        batch = self.batch if batch is None else batch
        return model(batch.value_indices, batch.fixations, batch.lengths)

    def loss(self, model, batch=None, gamma_lambda=None):
        batch = self.batch if batch is None else batch
        fixation_logits, stop_logits, choice_logits, _ = self.forward(model, batch)
        original = model.gamma_lambda
        if gamma_lambda is not None:
            model.gamma_lambda = gamma_lambda
        try:
            return model.loss(fixation_logits, stop_logits, choice_logits, batch.fixations, batch.lengths,
                              batch.choices, float(self.batch.lengths.double().mean()))
        finally:
            model.gamma_lambda = original


    def checkpoint_config(self, readout="linear"):
        return {
            "task": {"scale": 1.0},
            "model": {"readout": readout, "stop_input": "belief",
                      "belief": deepcopy(self.config["model"]["belief"])},
            "training": {
                "choice_lambda": 1.0,
                "stop_lambda": 1.0,
                "accuracy_lambda": 0.0,
                "accuracy_tau": 0.02,
                "gamma_lambda": 0.01,
            },
        }

    def test_decision_logits_match_forward_states(self):
        for readout in ("local", "linear", "mlp"):
            model = self.model(readout)
            fixation_logits, stop_logits, choice_logits, beliefs = self.forward(model)
            for trial, length in enumerate(self.batch.lengths.tolist()):
                for time in range(length + 1):
                    previous = 0 if time == 0 else int(self.batch.fixations[trial, time - 1])
                    fixation, stop, choice = model.decision_logits(beliefs[trial, time], previous)
                    torch.testing.assert_close(stop, stop_logits[trial, time])
                    if time < length:
                        torch.testing.assert_close(fixation, fixation_logits[trial, time])
                    if time == length:
                        torch.testing.assert_close(choice, choice_logits[trial])

    def test_stop_reads_only_belief_for_every_readout(self):
        for readout in ("local", "linear", "mlp"):
            model = self.model(readout)
            belief = self.forward(model)[3][0, 1].detach()
            states = belief.expand(15, -1, -1)
            fixation, stop, choice = model.decision_logits(states, torch.arange(15))
            torch.testing.assert_close(stop, stop[:1].expand_as(stop), rtol=0., atol=1e-14)
            self.assertGreater(float((fixation - fixation[:1]).abs().max()), 0.)
            self.assertGreater(float((choice - choice[:1]).abs().max()), 0.)
            if readout == "mlp":
                self.assertEqual(model.stop_encoder[0].in_features, 28)
            else:
                self.assertEqual(model.stop_head.in_features, 28)

    def test_path_features_match_reward_means_and_variances(self):
        model = self.model(path_features=True)
        uniform = torch.full((2, 3, 14, 6), 1. / 6., dtype=torch.float64)
        features = model.path_features(uniform)
        self.assertEqual(features.shape, (2, 3, 16))
        torch.testing.assert_close(features[..., :8], torch.full((2, 3, 8), 10.5, dtype=torch.float64))
        torch.testing.assert_close(features[..., 8:], torch.full((2, 3, 8), 8.75, dtype=torch.float64))

        values = torch.arange(14) % 6 + 1
        certain = torch.nn.functional.one_hot(values - 1, 6).double()
        paths = torch.as_tensor(self.geometry.paths - 1)
        expected_means = values[paths].sum(-1).double()
        torch.testing.assert_close(model.path_features(certain)[:8], expected_means)
        torch.testing.assert_close(model.path_features(certain)[8:], torch.zeros(8, dtype=torch.float64))

        distribution_logits = torch.randn((2, 14, 6), dtype=torch.float64, requires_grad=True)
        belief = distribution_logits.softmax(-1)
        rewards = torch.arange(1., 7., dtype=torch.float64)
        means = (belief * rewards).sum(-1)
        variances = (belief * (rewards - means[..., None]).square()).sum(-1)
        expected = torch.cat((means[:, paths].sum(-1), variances[:, paths].sum(-1)), -1)
        actual = model.path_features(belief)
        torch.testing.assert_close(actual, expected, rtol=1e-13, atol=1e-13)
        gradient, = torch.autograd.grad(actual.square().sum(), distribution_logits)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.abs().sum()), 0.)

    def test_path_stop_and_choice_ignore_previous_fixation(self):
        for readout in ("local", "linear", "mlp"):
            model = self.model(readout, path_features=True)
            self.assertTrue(model.use_path_features)
            belief = self.forward(model)[3][0, 1].detach()
            states = belief.expand(15, -1, -1)
            fixation, stop, choice = model.decision_logits(states, torch.arange(15))
            torch.testing.assert_close(stop, stop[:1].expand_as(stop), rtol=0., atol=1e-14)
            torch.testing.assert_close(choice, choice[:1].expand_as(choice), rtol=0., atol=1e-14)
            self.assertGreater(float((fixation - fixation[:1]).abs().max()), 0.)
            if readout == "mlp":
                self.assertEqual(model.encoder[0].in_features, 43)
                self.assertEqual(model.stop_encoder[0].in_features, 16)
                self.assertEqual(model.choice_encoder[0].in_features, 16)
            else:
                self.assertEqual(model.stop_head.in_features, 16)
                self.assertEqual(model.choice_head.in_features, 16)

    def test_path_readout_forward_matches_step_and_handles_zero_fixations(self):
        for readout in ("local", "linear", "mlp"):
            model = self.model(readout, path_features=True)
            fixation_logits, stop_logits, choice_logits, beliefs = self.forward(model)
            self.assertEqual(fixation_logits.shape, (4, 4, 14))
            self.assertEqual(stop_logits.shape, (4, 5, 2))
            self.assertEqual(choice_logits.shape, (4, 8))
            self.assertEqual(beliefs.shape, (4, 5, 14, 6))
            for trial, length in enumerate(self.batch.lengths.tolist()):
                for time in range(length + 1):
                    previous = 0 if time == 0 else int(self.batch.fixations[trial, time - 1])
                    fixation, stop, choice = model.decision_logits(beliefs[trial, time], previous)
                    torch.testing.assert_close(stop, stop_logits[trial, time])
                    if time < length:
                        torch.testing.assert_close(fixation, fixation_logits[trial, time])
                    if time == length:
                        torch.testing.assert_close(choice, choice_logits[trial])

            empty = self.batch.select(slice(2, 3))
            empty.fixations = empty.fixations[:, :0]
            empty_output = self.forward(model, empty)
            self.assertEqual(empty_output[0].shape, (1, 0, 14))
            self.assertTrue(torch.isfinite(self.loss(model, empty)))

    def test_path_readout_joint_gradients_ignore_padding(self):
        for readout in ("local", "linear", "mlp"):
            model = self.model(readout, dict(q_near=.81, a_far=.15, gamma=2.1), path_features=True)
            model.accuracy_lambda = 0.
            model.choice_lambda = 1.
            parameters = tuple(model.parameters())
            loss = self.loss(model)
            expected = torch.autograd.grad(loss, parameters)
            for parameter, gradient in zip(parameters, expected):
                self.assertEqual(parameter.shape, gradient.shape)
                self.assertTrue(torch.isfinite(gradient).all())
            belief_parameters = (model.belief.q_near, model.belief.a_far, model.belief.log_gamma)
            for parameter in belief_parameters:
                index = next(index for index, item in enumerate(parameters) if item is parameter)
                self.assertGreater(float(expected[index].abs().sum()), 0.)

            padded = deepcopy(self.batch)
            padded.fixations = torch.cat((padded.fixations, torch.full((4, 3), -999, dtype=torch.int64)), 1)
            padded_loss = self.loss(model, padded)
            torch.testing.assert_close(padded_loss, loss, rtol=0., atol=1e-14)
            for actual, target in zip(torch.autograd.grad(padded_loss, parameters), expected):
                torch.testing.assert_close(actual, target, rtol=1e-10, atol=1e-12)

    def test_path_readout_checkpoint_roundtrip(self):
        for readout in ("local", "linear", "mlp"):
            model = self.model(readout, path_features=True)
            config = self.checkpoint_config(readout)
            config["model"]["path_features"] = True
            result = {
                "config": config,
                "state_dict": {name: value.detach().numpy().copy()
                               for name, value in model.state_dict().items()},
            }
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "fit.joblib"
                joblib.dump(result, path)
                restored, _, _ = load_fitted_model(path)
            self.assertTrue(restored.use_path_features)
            for actual, expected in zip(self.forward(restored), self.forward(model)):
                torch.testing.assert_close(actual, expected, rtol=0., atol=0.)

    def test_historical_state_stop_checkpoint_keeps_position_weights(self):
        config = self.checkpoint_config("linear")
        del config["model"]["stop_input"]
        model = CategoricalModel(self.model().belief, "linear", stop_input="state")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fit.joblib"
            joblib.dump({"config": config, "state_dict": {
                name: value.detach().numpy().copy() for name, value in model.state_dict().items()
            }}, path)
            restored, _, _ = load_fitted_model(path)
        self.assertEqual(restored.stop_head.in_features, 43)
        for actual, expected in zip(self.forward(restored), self.forward(model)):
            torch.testing.assert_close(actual, expected, rtol=0., atol=0.)

    def test_simulate_trial_stopping_max_fixations_and_belief_replay(self):
        model = self.model("linear")
        with torch.no_grad():
            model.stop_head.weight.zero_()
            model.stop_head.bias[:] = torch.tensor([100., -100.], dtype=torch.float64)
        result = simulate_trial(model, self.trials.node_values[0], self.geometry, max_fixations=3)
        self.assertFalse(result.stopped)
        self.assertEqual(result.stop_reason, "max_fixations")
        self.assertEqual(result.fixations.shape, (3,))
        self.assertEqual(result.beliefs.shape, (4, 14, 6))
        self.assertEqual(result.fixation_probabilities.shape, (3, 14))
        self.assertEqual(result.stop_probabilities.shape, (4, 2))
        self.assertEqual(result.choice_probabilities.shape, (8,))
        self.assertTrue(np.all((result.fixations >= 1) & (result.fixations <= 14)))
        self.assertTrue(np.array_equal(result.chosen_path, self.geometry.paths[result.choice_index]))

        replay_fixations = torch.as_tensor(result.fixations[None], dtype=torch.int64)
        replay_lengths = torch.tensor([len(result.fixations)])
        replay_beliefs = model.belief(self.batch.value_indices[:1], replay_fixations, replay_lengths)[0]
        np.testing.assert_allclose(result.beliefs, replay_beliefs.detach().numpy(), atol=1e-12)

        with torch.no_grad():
            model.stop_head.bias[:] = torch.tensor([-100., 100.], dtype=torch.float64)
        stopped = simulate_trial(model, self.trials.node_values[0], self.geometry, max_fixations=3)
        self.assertTrue(stopped.stopped)
        self.assertEqual(stopped.stop_reason, "policy_stop")
        self.assertEqual(stopped.fixations.shape, (0,))

        capped = simulate_trial(model, self.trials.node_values[0], self.geometry, max_fixations=0)
        self.assertFalse(capped.stopped)
        self.assertEqual(capped.stop_reason, "max_fixations")
        self.assertEqual(capped.fixations.shape, (0,))

    def test_stochastic_simulation_seed_is_reproducible(self):
        model = self.model("linear")
        with torch.no_grad():
            model.stop_head.weight.zero_()
            model.stop_head.bias[:] = torch.tensor([100., -100.], dtype=torch.float64)
        first = simulate_trial(model, self.trials.node_values[1], self.geometry, max_fixations=4,
                               policy="stochastic", seed=7)
        second = simulate_trial(model, self.trials.node_values[1], self.geometry, max_fixations=4,
                                policy="stochastic", seed=7)
        np.testing.assert_array_equal(first.fixations, second.fixations)
        np.testing.assert_array_equal(first.chosen_path, second.chosen_path)
        np.testing.assert_allclose(first.beliefs, second.beliefs)
        np.testing.assert_allclose(first.choice_probabilities, second.choice_probabilities)

    def test_load_fitted_model_roundtrip(self):
        model = self.model("linear")
        result = {
            "config": self.checkpoint_config("linear"),
            "state_dict": {name: value.detach().numpy().copy() for name, value in model.state_dict().items()},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fit.joblib"
            joblib.dump(result, path)
            restored, geometry, loaded = load_fitted_model(path)
        self.assertEqual(geometry.node_count, self.geometry.node_count)
        self.assertEqual(loaded["config"]["model"]["readout"], "linear")
        self.assertEqual(restored.stop_continue_weight, 0.5)
        before = self.forward(model)
        after = self.forward(restored)
        for actual, expected in zip(after, before):
            torch.testing.assert_close(actual, expected, rtol=0., atol=0.)

    def test_checkpoint_restores_stop_weight_and_loads_both_result_schemas(self):
        model = self.model("linear")
        config = self.checkpoint_config("linear")
        config["training"]["stop_continue_weight"] = 0.8
        result = {
            "config": config,
            "state_dict": {name: value.detach().numpy().copy() for name, value in model.state_dict().items()},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fit.joblib"
            for schema in (SCHEMA, "bayesian-dynamic-decision-weighted-stop-v1",
                           "bayesian-dynamic-decision-balanced-stop-v1"):
                result["schema_version"] = schema
                joblib.dump(result, path)
                self.assertEqual(load_result(path)["schema_version"], schema)
            restored, _, _ = load_fitted_model(path)
            self.assertEqual(restored.stop_continue_weight, 0.8)
            result["schema_version"] = "unsupported-model"
            joblib.dump(result, path)
            with self.assertRaises(ValueError):
                load_result(path)

    def test_checkpoint_preserves_bhv_observation_distances(self):
        from uncertainty.bayesian_dynamic_decision.checkpoint import build_model_from_config
        config = self.checkpoint_config("linear")
        config["task"]["layout"] = "bhv"
        geometry = make_geometry(**config["task"])
        model = build_model_from_config(config, geometry)
        result = {
            "config": config,
            "state_dict": {name: value.detach().numpy().copy()
                           for name, value in model.state_dict().items()},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fit.joblib"
            joblib.dump(result, path)
            restored, loaded_geometry, _ = load_fitted_model(path)
        np.testing.assert_array_equal(loaded_geometry.coordinates, geometry.coordinates)
        torch.testing.assert_close(restored.belief.observation_kernels(),
                                   model.belief.observation_kernels(), rtol=0., atol=0.)

    def test_observation_kernels_and_first_belief_state_match_manual_update(self):
        initial = dict(q_near=.81, a_far=.15, gamma=2.1)
        model = self.model("linear", initial)
        kernels = model.belief.observation_kernels().detach().numpy()
        q = initial["q_near"]
        confusion = np.asarray(self.config["model"]["belief"]["confusion"], dtype=float)
        expected_foveal = q * np.eye(6) + (1 - q) * confusion
        np.testing.assert_allclose(kernels[1, 0], expected_foveal, atol=1e-12)
        np.testing.assert_allclose(kernels.sum(2), 1., atol=1e-12)

        prior = np.asarray(self.config["model"]["belief"]["prior"], dtype=float)
        true_values = self.batch.value_indices.numpy()[0]
        belief = np.repeat(prior[None], 14, axis=0)
        expected = manual_update(belief, true_values, kernels[0])
        actual = self.forward(model)[3][0, 0].detach().numpy()
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-10)

    def test_features_mask_padding_causality_and_terminal_states(self):
        model = self.model("linear")
        fixation_logits, stop_logits, choice_logits, beliefs = self.forward(model)
        self.assertEqual(fixation_logits.shape, (4, 4, 14))
        self.assertEqual(stop_logits.shape, (4, 5, 2))
        self.assertEqual(choice_logits.shape, (4, 8))
        self.assertEqual(beliefs.shape, (4, 5, 14, 6))
        features = model.features(beliefs, self.batch.fixations, self.batch.lengths)
        self.assertEqual(features.shape, (4, 5, 43))
        active = torch.arange(5)[None, :] <= self.batch.lengths[:, None]
        self.assertTrue(torch.all(features[~active] == 0))
        previous = torch.cat((self.batch.fixations.new_zeros((4, 1)), self.batch.fixations), 1).masked_fill(~active, 0)
        torch.testing.assert_close(features[..., 28:], torch.nn.functional.one_hot(previous, 15).double().masked_fill(~active[..., None], 0.))

        changed = deepcopy(self.batch)
        changed.fixations[0, 2:] = torch.tensor([14, 13])
        future = self.forward(model, changed)
        torch.testing.assert_close(fixation_logits[0, :2], future[0][0, :2], rtol=0., atol=0.)
        torch.testing.assert_close(stop_logits[0, :2], future[1][0, :2], rtol=0., atol=0.)
        for index, length in enumerate(self.batch.lengths):
            single = self.batch.select(slice(index, index + 1))
            single.fixations = single.fixations[:, :length]
            single_output = self.forward(model, single)
            torch.testing.assert_close(choice_logits[index], single_output[2][0], rtol=1e-13, atol=1e-13)
            torch.testing.assert_close(beliefs[index, length:], beliefs[index, length].expand(5 - int(length), -1, -1))
            self.assertTrue(torch.isfinite(self.loss(model, single)))

    def test_all_readouts_have_finite_joint_gradients_and_ignore_padding(self):
        for readout in ("local", "linear", "mlp"):
            model = self.model(readout)
            model.stop_continue_weight = 0.8
            base = self.loss(model)
            parameters = tuple(model.parameters())
            expected = torch.autograd.grad(base, parameters)
            self.assertTrue(all(torch.isfinite(gradient).all() for gradient in expected))
            self.assertGreater(sum(gradient.abs().sum().item() for gradient in expected), 0.)

            padded = deepcopy(self.batch)
            padded.fixations = torch.cat((padded.fixations, torch.full((4, 3), -999, dtype=torch.int64)), 1)
            loss = self.loss(model, padded)
            torch.testing.assert_close(loss, base, rtol=0., atol=1e-14)
            for actual, target in zip(torch.autograd.grad(loss, parameters), expected):
                torch.testing.assert_close(actual, target, rtol=1e-10, atol=1e-12)

    def test_stop_loss_weights_continue_and_terminal_classes_and_ignores_padding(self):
        model = self.model("linear")
        model.accuracy_lambda = 0.
        model.choice_lambda = 0.
        model.gamma_lambda = 0.
        lengths = torch.tensor([3, 1, 0])
        fixations = torch.tensor([[1, 2, 3], [4, -999, -999], [-999, -999, -999]])
        choices = torch.tensor([0, 1, 2])
        fixation_logits = torch.full((3, 3, 14), -1000., dtype=torch.float64)
        for trial, length in enumerate(lengths):
            for time in range(int(length)):
                fixation_logits[trial, time, fixations[trial, time] - 1] = 1000.
        stop_logits = torch.zeros((3, 4, 2), dtype=torch.float64)
        states = torch.arange(4)[None, :]
        continue_mask = states < lengths[:, None]
        terminal_mask = states == lengths[:, None]
        stop_logits[continue_mask] = torch.tensor([2., 0.], dtype=torch.float64)
        stop_logits[terminal_mask] = torch.tensor([2., 0.], dtype=torch.float64)
        stop_logits[states > lengths[:, None]] = torch.tensor([-1000., 1000.], dtype=torch.float64)
        choice_logits = torch.zeros((3, 8), dtype=torch.float64)

        log_probability = torch.tensor([2., 0.], dtype=torch.float64).log_softmax(0)
        for weight in (0.5, 0.7, 0.8, 0.9):
            model.stop_continue_weight = weight
            actual = model.loss(fixation_logits, stop_logits, choice_logits, fixations, lengths, choices, 1.)
            expected = -weight * log_probability[0] - (1. - weight) * log_probability[1]
            torch.testing.assert_close(actual, expected, rtol=0., atol=1e-14)

        zero_lengths = torch.zeros(3, dtype=torch.long)
        actual = model.loss(fixation_logits[:, :0], stop_logits[:, :1], choice_logits,
                            fixations[:, :0], zero_lengths, choices, 1.)
        expected = -(1. - model.stop_continue_weight) * log_probability[1]
        torch.testing.assert_close(actual, expected, rtol=0., atol=1e-14)

    def test_observation_parameters_have_gradients_and_projection(self):
        model = self.model("mlp", dict(q_near=.81, a_far=.15, gamma=2.1))
        def objective():
            fixation_logits, stop_logits, choice_logits, _ = self.forward(model)
            active = torch.arange(4)[None, :] < self.batch.lengths[:, None]
            states = torch.arange(5)[None, :]
            continue_mask = states < self.batch.lengths[:, None]
            terminal_mask = states == self.batch.lengths[:, None]
            stop_log_probability = stop_logits.log_softmax(-1)
            stop_loss = (-0.5 * stop_log_probability[..., 0][continue_mask].mean()
                         -0.5 * stop_log_probability[..., 1][terminal_mask].mean())
            return (torch.nn.functional.cross_entropy(fixation_logits[active], self.batch.fixations[active] - 1)
                    + stop_loss
                    + torch.nn.functional.cross_entropy(choice_logits, self.batch.choices))
        parameters = (model.belief.q_near, model.belief.a_far, model.belief.log_gamma)
        gradients = torch.autograd.grad(objective(), parameters)
        self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
        for parameter, gradient in zip(parameters, gradients):
            original = parameter.item()
            with torch.no_grad():
                parameter.fill_(original + 1e-6)
            plus = objective().item()
            with torch.no_grad():
                parameter.fill_(original - 1e-6)
            minus = objective().item()
            with torch.no_grad():
                parameter.fill_(original)
            np.testing.assert_allclose(gradient.item(), (plus - minus) / 2e-6, rtol=2e-5, atol=2e-8)

        with torch.no_grad():
            model.belief.q_near.fill_(2.)
            model.belief.a_far.fill_(-1.)
            model.belief.log_gamma.fill_(9.)
        model.belief.project_parameters_()
        self.assertEqual(model.belief.q_near.item(), 1.)
        self.assertEqual(model.belief.a_far.item(), 0.)
        self.assertAlmostEqual(model.belief.gamma.item(), 100.)


    def test_evaluation_metrics_include_independent_stop_predictions(self):
        count, steps = self.trials.trial_count, self.trials.max_fixations
        fixation = np.full((count, steps, 14), 1e-6, dtype=float)
        for trial, length in enumerate(self.trials.lengths):
            for time in range(length):
                fixation[trial, time, self.trials.fixations[trial, time] - 1] = 1.
        fixation /= fixation.sum(-1, keepdims=True)

        stop = np.full((count, steps + 1, 2), 1e-6, dtype=float)
        states = np.arange(steps + 1)[None, :]
        targets = (states == self.trials.lengths[:, None]).astype(int)
        active = states <= self.trials.lengths[:, None]
        stop[active, targets[active]] = 1.
        stop /= stop.sum(-1, keepdims=True)

        choice = np.full((count, self.geometry.path_count), 1e-6, dtype=float)
        for trial, path in enumerate(self.trials.chosen_paths):
            index = np.flatnonzero(np.all(self.geometry.paths == path, axis=1))[0]
            choice[trial, index] = 1.
        choice /= choice.sum(-1, keepdims=True)
        prediction = SimpleNamespace(
            fixation_probabilities=fixation,
            stop_probabilities=stop,
            choice_probabilities=choice,
            choice_log_probabilities=np.log(choice),
        )
        metrics = evaluate_prediction(prediction, self.trials, self.geometry, np.array(["s"] * count))
        self.assertEqual(metrics["fixation_confusion"].shape, (14, 14))
        self.assertEqual(metrics["stop_confusion"].shape, (2, 2))
        self.assertEqual(metrics["fixation_top1"], 1.)
        self.assertEqual(metrics["stop_top1"], 1.)
        self.assertEqual(metrics["continue_top1"], 1.)
        self.assertEqual(metrics["choice_top1"], 1.)
        self.assertEqual(metrics["stop_confusion"][1, 1], count)
        self.assertEqual(metrics["balanced_stop_top1"], 1.)
        self.assertLess(metrics["balanced_stop_nll_mean"], 1e-4)

        terminal_mask = states == self.trials.lengths[:, None]
        prediction.stop_probabilities[terminal_mask] = [0.4, 0.6]
        weighted = evaluate_prediction(prediction, self.trials, self.geometry, np.array(["s"] * count),
                                       stop_continue_weight=0.8)
        expected_stop = 0.8 * weighted["continue_nll_mean"] + 0.2 * weighted["terminal_stop_nll_mean"]
        self.assertAlmostEqual(weighted["weighted_stop_nll_mean"], expected_stop)
        self.assertNotAlmostEqual(weighted["weighted_stop_nll_mean"], weighted["balanced_stop_nll_mean"])
        self.assertAlmostEqual(weighted["selection_score"],
                               weighted["fixation_nll_mean"] + expected_stop + weighted["choice_nll_mean"])
        timed = evaluate_prediction(prediction, self.trials, self.geometry, np.array(["s"] * count),
                                    stop_continue_weight=0.8, stop_mode="time_belief")
        self.assertAlmostEqual(timed["stopping_time_nll_mean"], timed["stop_nll"] / count)
        self.assertAlmostEqual(timed["selection_score"], timed["fixation_nll_mean"]
                               + timed["stop_nll"] / count + timed["choice_nll_mean"])

    def test_state_roundtrip_preserves_outputs(self):
        for readout in ("local", "linear", "mlp"):
            model = self.model(readout)
            restored = self.model(readout)
            restored.load_state_dict(model.state_dict())
            before = self.forward(model)
            after = self.forward(restored)
            for actual, expected in zip(after, before):
                torch.testing.assert_close(actual, expected, rtol=0., atol=0.)


if __name__ == "__main__":
    unittest.main()
