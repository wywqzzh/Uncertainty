"""Bayesian dynamic decision model tests."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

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


def force_stop_log_odds(model, value):
    """Set a constant hazard without adding a time or output-bias parameter."""
    with torch.no_grad():
        model.stop_encoder[0].weight.zero_()
        model.stop_encoder[0].bias.fill_(1.)
        model.stop_head.weight.zero_()
        model.stop_head.weight[1].fill_(value / (16 * np.tanh(1.)))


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






    def test_simulate_trial_stopping_max_fixations_and_belief_replay(self):
        model = self.model()
        with torch.no_grad():
            model.stop_head.weight.zero_()
            force_stop_log_odds(model, -100.)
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
            force_stop_log_odds(model, 100.)
        stopped = simulate_trial(model, self.trials.node_values[0], self.geometry, max_fixations=3)
        self.assertTrue(stopped.stopped)
        self.assertEqual(stopped.stop_reason, "policy_stop")
        self.assertEqual(stopped.fixations.shape, (0,))

        capped = simulate_trial(model, self.trials.node_values[0], self.geometry, max_fixations=0)
        self.assertFalse(capped.stopped)
        self.assertEqual(capped.stop_reason, "max_fixations")
        self.assertEqual(capped.fixations.shape, (0,))


    def test_stochastic_simulation_seed_is_reproducible(self):
        model = self.model()
        with torch.no_grad():
            model.stop_head.weight.zero_()
            force_stop_log_odds(model, -100.)
        first = simulate_trial(model, self.trials.node_values[1], self.geometry, max_fixations=4,
                               policy="stochastic", seed=7)
        second = simulate_trial(model, self.trials.node_values[1], self.geometry, max_fixations=4,
                                policy="stochastic", seed=7)
        np.testing.assert_array_equal(first.fixations, second.fixations)
        np.testing.assert_array_equal(first.chosen_path, second.chosen_path)
        np.testing.assert_allclose(first.beliefs, second.beliefs)
        np.testing.assert_allclose(first.choice_probabilities, second.choice_probabilities)


    def test_checkpoint_preserves_bhv_observation_distances(self):
        from uncertainty.bayesian_dynamic_decision.checkpoint import build_model_from_config
        config = self.checkpoint_config()
        config["task"]["layout"] = "bhv"
        geometry = make_geometry(**config["task"])
        model = build_model_from_config(config, geometry)
        result = {
            "schema_version": SCHEMA,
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
        model = self.model(initial=initial)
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
        model = self.model()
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


    def test_joint_gradients_ignore_padding(self):
        model = self.model()
        with torch.no_grad():
            model.stop_head.weight.normal_(std=.1)
        base = self.loss(model)
        parameters = tuple(model.parameters())
        expected = torch.autograd.grad(base, parameters)
        self.assertTrue(all(torch.isfinite(gradient).all() for gradient in expected))
        self.assertGreater(sum(gradient.abs().sum().item() for gradient in expected), 0.)

        padded = deepcopy(self.batch)
        padded.fixations = torch.cat((padded.fixations, torch.full((4, 3), 999, dtype=torch.int64)), 1)
        loss = self.loss(model, padded)
        torch.testing.assert_close(loss, base, rtol=0., atol=1e-14)
        for actual, target in zip(torch.autograd.grad(loss, parameters), expected):
            torch.testing.assert_close(actual, target, rtol=1e-10, atol=1e-12)


    def test_observation_parameters_have_gradients_and_projection(self):
        model = self.model(dict(q_near=.81, a_far=.15, gamma=2.1))
        def objective():
            fixation_logits, stop_logits, choice_logits, _ = self.forward(model)
            active = torch.arange(4)[None, :] < self.batch.lengths[:, None]
            states = torch.arange(5)[None, :]
            continue_mask = states < self.batch.lengths[:, None]
            terminal_mask = states == self.batch.lengths[:, None]
            stop_log_probability = stop_logits.log_softmax(-1)
            stop_loss = -(stop_log_probability[..., 0][continue_mask].sum()
                          + stop_log_probability[..., 1][terminal_mask].sum()) / len(self.batch.lengths)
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


    def test_state_roundtrip_preserves_outputs(self):
        model = self.model()
        restored = self.model()
        restored.load_state_dict(model.state_dict())
        before = self.forward(model)
        after = self.forward(restored)
        for actual, expected in zip(after, before):
            torch.testing.assert_close(actual, expected, rtol=0., atol=0.)

    def model(self, initial=None, **settings):
        belief_settings = deepcopy(self.config["model"]["belief"])
        if initial is not None:
            belief_settings["initial"] = initial
        belief = BeliefFilter(distances=self.geometry.distances, **belief_settings)
        return CategoricalModel(belief, **settings)

    def checkpoint_config(self):
        return {
            "task": {"scale": 1.0, "layout": "bhv"},
            "model": {"belief": deepcopy(self.config["model"]["belief"])},
            "training": {"gamma_lambda": .01},
        }

    def test_single_steps_match_forward(self):
        model = self.model()
        with torch.no_grad():
            model.stop_head.weight.normal_(std=.1)
        fixation, stops, choice, beliefs = self.forward(model)
        for trial, length in enumerate(self.batch.lengths.tolist()):
            for time in range(length + 1):
                previous = 0 if time == 0 else int(self.batch.fixations[trial, time - 1])
                step = model.decision_logits(beliefs[trial, time], previous)
                torch.testing.assert_close(step[1], stops[trial, time])
                if time < length:
                    torch.testing.assert_close(step[0], fixation[trial, time])
                if time == length:
                    torch.testing.assert_close(step[2], choice[trial])

    def test_stop_uses_only_node_beliefs(self):
        model = self.model()
        with torch.no_grad():
            model.stop_head.weight.normal_(std=.1)
        belief = self.forward(model)[3][0, 1].detach().expand(15, -1, -1)
        fixation, stop, choice = model.decision_logits(belief, torch.arange(15))
        torch.testing.assert_close(stop, stop[:1].expand_as(stop), rtol=0., atol=1e-14)
        self.assertGreater(float((fixation - fixation[:1]).abs().max()), 0.)
        torch.testing.assert_close(choice, choice[:1].expand_as(choice), rtol=0., atol=1e-14)
        self.assertEqual(model.stop_encoder[0].in_features, 28)
        self.assertEqual(model.stop_encoder[0].out_features, 16)
        self.assertIsNone(model.stop_head.bias)

    def test_complete_trial_loss_includes_terminal_and_ignores_padding(self):
        model = self.model(gamma_lambda=0.)
        lengths = torch.tensor([3, 1, 0])
        fixations = torch.tensor([[1, 2, 3], [4, -999, -999], [-999, -999, -999]])
        logits = torch.full((3, 3, 14), -1000., dtype=torch.float64)
        for trial, length in enumerate(lengths):
            for time in range(int(length)):
                logits[trial, time, fixations[trial, time] - 1] = 1000.
        stops = torch.tensor([2., 0.], dtype=torch.float64).expand(3, 4, 2).clone()
        states = torch.arange(4)[None, :]
        stops[states > lengths[:, None]] = torch.tensor([-1000., 1000.], dtype=torch.float64)
        choices = torch.full((3, 8), -1000., dtype=torch.float64)
        choices[:, 0] = 1000.
        targets = torch.zeros(3, dtype=torch.long)
        logp = torch.tensor([2., 0.], dtype=torch.float64).log_softmax(0)
        expected = -(4 * logp[0] + 3 * logp[1]) / 3
        actual = model.loss(logits, stops, choices, fixations, lengths, targets, 1.)
        torch.testing.assert_close(actual, expected, rtol=0., atol=1e-14)
        zero = torch.zeros(3, dtype=torch.long)
        actual = model.loss(logits[:, :0], stops[:, :1], choices, fixations[:, :0], zero, targets, 1.)
        torch.testing.assert_close(actual, -logp[1], rtol=0., atol=1e-14)

    def test_baseline_readouts_masks_and_joint_gradients(self):
        model = self.model()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1339)
        with torch.no_grad():
            model.choice_head.weight.normal_(std=.1)
            model.stop_head.weight.normal_(std=.1)
        fixation, stop, choice, beliefs = self.forward(model)
        self.assertEqual(fixation.shape, (4, 4, 14))
        self.assertEqual(stop.shape, (4, 5, 2))
        self.assertEqual(choice.shape, (4, 8))
        same_belief = beliefs[0, 1].detach().expand(15, -1, -1)
        _, stops, choices = model.decision_logits(same_belief, torch.arange(15))
        torch.testing.assert_close(stops, stops[:1].expand_as(stops), rtol=0., atol=1e-14)
        torch.testing.assert_close(choices, choices[:1].expand_as(choices), rtol=0., atol=1e-14)
        changed = self.batch.fixations.clone()
        padding = torch.arange(4)[None, :] >= self.batch.lengths[:, None]
        changed[padding] = 14
        padded = model(self.batch.value_indices, changed, self.batch.lengths)
        for actual, expected in zip(padded, (fixation, stop, choice, beliefs)):
            torch.testing.assert_close(actual, expected, rtol=0., atol=0.)
        self.loss(model).backward()
        for parameter in model.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
        for parameter in (model.belief.q_near, model.belief.a_far, model.belief.log_gamma,
                          model.stop_head.weight, model.stop_encoder[0].weight, model.choice_head.weight):
            self.assertGreater(float(parameter.grad.abs().sum()), 0.)

    def test_fixed_q_near_exact_observation_and_gradients(self):
        from uncertainty.bayesian_dynamic_decision.checkpoint import build_model_from_config
        config = self.checkpoint_config()
        config["model"]["belief"]["fixed_q_near"] = 1.
        model = build_model_from_config(config, self.geometry)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1338)
        self.assertNotIn("belief.q_near", dict(model.named_parameters()))
        kernels = model.belief.observation_kernels()
        torch.testing.assert_close(kernels[torch.arange(1, 15), torch.arange(14)],
                                   torch.eye(6, dtype=torch.float64).expand(14, -1, -1), rtol=0., atol=0.)
        with torch.no_grad():
            model.choice_head.weight.normal_(std=.1)
            model.stop_head.weight.normal_(std=.1)
        beliefs = self.forward(model)[3]
        known = torch.nn.functional.one_hot(self.batch.value_indices[0, 0], 6).double()
        torch.testing.assert_close(beliefs[0, 1:, 0], known.expand(4, -1), rtol=0., atol=1e-14)
        self.loss(model).backward()
        self.assertIsNone(model.belief.q_near.grad)
        for parameter in model.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        optimizer.step()
        model.belief.project_parameters_()
        self.assertEqual(model.belief.q_near.item(), 1.)
        result = dict(schema_version=SCHEMA, config=config,
                      state_dict={key: value.detach().numpy().copy() for key, value in model.state_dict().items()})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fit.joblib"
            joblib.dump(result, path)
            restored, _, _ = load_fitted_model(path)
        self.assertFalse(restored.belief.q_near.requires_grad)
        for actual, expected in zip(self.forward(restored), self.forward(model)):
            torch.testing.assert_close(actual, expected, rtol=0., atol=0.)

    def test_progress_checkpoint_and_requested_stop(self):
        from scripts.descriptive.bayesian_dynamic_decision import fit
        from scripts.descriptive.bayesian_dynamic_decision.common import save_result
        part = {"trials": self.trials, "sessions": np.array(["a"] * 4)}
        prepared = {"geometry": self.geometry, "path": ROOT / "data/processed/example.joblib",
                    "split": {name: [0, 1, 2, 3] for name in ("train", "validation", "test")},
                    "subsets": {name: part for name in ("train", "validation", "test")}}
        saved = []

        def request_stop(path, result):
            save_result(path, result)
            if path.name.endswith(".progress.joblib"):
                self.assertNotIn("test", result)
                saved.append(joblib.load(path))
                (path.parent / "STOP").touch()

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(fit, "load_dataset", return_value=prepared), \
                 patch.object(fit, "save_result", side_effect=request_stop):
                summary = fit.fit_dataset("example", Path(directory), 1234, "cpu",
                                          {"max_epochs": 5}, fixed_q_near=1.)
            result = joblib.load(Path(directory) / "example/example_seed-1234.joblib")
            self.assertFalse(list(Path(directory).rglob("*.progress.joblib")))
        self.assertEqual(summary["stop_reason"], "requested")
        self.assertEqual(result["epochs"], 1)
        self.assertEqual(result["parameter_count"], 1338)
        self.assertEqual(result["history"][0]["q_near_gradient_mean"], 0.)
        self.assertEqual(len(saved), 1)
        self.assertIn("test", result)
        for key in result["state_dict"]:
            np.testing.assert_array_equal(result["state_dict"][key], saved[0]["state_dict"][key])

    def test_baseline_checkpoint_simulation_and_replay(self):
        from uncertainty.bayesian_dynamic_decision.checkpoint import build_model_from_config
        from scripts.descriptive.bayesian_dynamic_decision.fit import needs_fit
        config = self.checkpoint_config()
        model = build_model_from_config(config, self.geometry)
        self.assertEqual(model.choice_head.in_features, 28)
        self.assertIsNone(model.choice_head.bias)
        with torch.no_grad():
            model.choice_head.weight.normal_(std=.1)
        force_stop_log_odds(model, -100.)
        result = dict(schema_version=SCHEMA, config=config,
                      state_dict={key: value.detach().numpy().copy() for key, value in model.state_dict().items()})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fit.joblib"
            joblib.dump(result, path)
            restored, _, _ = load_fitted_model(path)
            self.assertFalse(needs_fit(path, False, False))
        for actual, expected in zip(self.forward(restored), self.forward(model)):
            torch.testing.assert_close(actual, expected, rtol=0., atol=0.)
        first = simulate_trial(restored, self.trials.node_values[0], self.geometry,
                               max_fixations=3, policy="stochastic", seed=7)
        second = simulate_trial(restored, self.trials.node_values[0], self.geometry,
                                max_fixations=3, policy="stochastic", seed=7)
        np.testing.assert_array_equal(first.fixations, second.fixations)
        self.assertEqual(first.stop_reason, "max_fixations")
        sequence = torch.as_tensor(first.fixations[None], dtype=torch.long)
        replay = restored(self.batch.value_indices[:1], sequence, torch.tensor([3]))
        np.testing.assert_allclose(first.beliefs, replay[3][0].detach().numpy(), atol=1e-12)
        np.testing.assert_allclose(first.choice_probabilities, replay[2][0].softmax(-1).detach().numpy(), atol=1e-12)
        capped = simulate_trial(restored, self.trials.node_values[0], self.geometry, max_fixations=0)
        self.assertEqual(len(capped.fixations), 0)

    def test_checkpoint_roundtrip_and_schema(self):
        model = self.model()
        result = {"schema_version": SCHEMA, "config": self.checkpoint_config(),
                  "state_dict": {name: value.detach().numpy().copy() for name, value in model.state_dict().items()}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fit.joblib"
            joblib.dump(result, path)
            restored, _, _ = load_fitted_model(path)
            self.assertEqual(load_result(path)["schema_version"], SCHEMA)
            result["schema_version"] = "unsupported-model"
            joblib.dump(result, path)
            with self.assertRaises(ValueError):
                load_fitted_model(path)
            with self.assertRaises(ValueError):
                load_result(path)
        for actual, expected in zip(self.forward(restored), self.forward(model)):
            torch.testing.assert_close(actual, expected, rtol=0., atol=0.)

    def test_evaluation_uses_complete_stopping_time_nll(self):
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
        timed = evaluate_prediction(prediction, self.trials, self.geometry, np.array(["s"] * count))
        self.assertAlmostEqual(timed["stopping_time_nll_mean"], timed["stop_nll"] / count)
        self.assertAlmostEqual(timed["selection_score"], timed["fixation_nll_mean"]
                               + timed["stop_nll"] / count + timed["choice_nll_mean"])


if __name__ == "__main__":
    unittest.main()
