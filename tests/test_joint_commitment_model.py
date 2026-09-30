"""Numerical checks for exact path acceptability and joint commitment."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
import torch
from torch.nn import functional as F

from scripts.descriptive.bayesian_dynamic_decision.common import BELIEF, JOINT_SCHEMA, load_result
from uncertainty.bayesian_dynamic_decision import (
    BeliefFilter, JointCommitmentModel, PathAcceptability, TrialTensors,
    load_fitted_model, simulate_trial,
)
from uncertainty.task import make_geometry, prepare_trials


class JointCommitmentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(15)
        self.geometry = make_geometry(1.)
        self.trials = prepare_trials([
            dict(trial_id=0, node_values=np.tile(np.arange(1., 7.), 3)[:14],
                 fixation_seq=[1, 3, 7], chosen_path=self.geometry.paths[0],
                 optimal_path=self.geometry.paths[0]),
            dict(trial_id=1, node_values=np.tile(np.arange(6., 0., -1.), 3)[:14],
                 fixation_seq=[], chosen_path=self.geometry.paths[1],
                 optimal_path=self.geometry.paths[1]),
            dict(trial_id=2, node_values=np.tile(np.arange(1., 7.), 3)[:14],
                 fixation_seq=[2], chosen_path=self.geometry.paths[4],
                 optimal_path=self.geometry.paths[4]),
        ], self.geometry)
        self.batch = TrialTensors.from_trials(self.trials, self.geometry, range(1, 7))

    def model(self, mode):
        belief = BeliefFilter(distances=self.geometry.distances, **deepcopy(BELIEF))
        return JointCommitmentModel(belief, self.geometry.paths, 13, mode)

    def test_path_probabilities_are_exact_and_monotone(self):
        uniform = torch.full((1, 14, 6), 1 / 6, dtype=torch.float64)
        certain = F.one_hot(torch.tensor([[5] * 14]), 6).to(torch.float64)
        probabilities = []
        for threshold in range(4, 19):
            calculator = PathAcceptability(self.geometry.paths, range(1, 7), threshold)
            distribution = calculator.distribution(uniform)
            torch.testing.assert_close(distribution.sum(-1), torch.ones((1, 8), dtype=torch.float64))
            accepted = (calculator(uniform) + 1.) / 2.
            torch.testing.assert_close(accepted, distribution[..., threshold - 3:].sum(-1))
            probabilities.append(accepted)
        for before, after in zip(probabilities, probabilities[1:]):
            self.assertTrue(torch.all(after <= before))
        torch.testing.assert_close(PathAcceptability(self.geometry.paths, range(1, 7), 18)(certain),
                                   torch.ones((1, 8), dtype=torch.float64))
        torch.testing.assert_close(PathAcceptability(self.geometry.paths, range(1, 7), 18)(uniform)[0, 0],
                                   torch.tensor(2 / 216 - 1, dtype=torch.float64))
        values = np.tile(np.arange(1, 7), 3)[:14]
        one_hot = F.one_hot(torch.as_tensor(values - 1, dtype=torch.long), 6).to(torch.float64)
        actual = PathAcceptability(self.geometry.paths, range(1, 7), 10)(one_hot)
        expected = [2. * float(values[path - 1].sum() >= 10) - 1. for path in self.geometry.paths]
        torch.testing.assert_close(actual, torch.as_tensor(expected, dtype=torch.float64))
        differentiable = uniform.clone().requires_grad_()
        PathAcceptability(self.geometry.paths, range(1, 7), 13)(differentiable).sum().backward()
        self.assertTrue(torch.isfinite(differentiable.grad).all())
        self.assertGreater(float(differentiable.grad.abs().sum()), 0.)

    def test_trainable_threshold_and_43_feature_ablation(self):
        values = np.tile(np.arange(1, 7), 3)[:14]
        certain = F.one_hot(torch.as_tensor(values - 1, dtype=torch.long), 6).to(torch.float64)
        calculator = PathAcceptability(self.geometry.paths, range(1, 7), 11, trainable=True)
        rewards = torch.as_tensor([values[path - 1].sum() for path in self.geometry.paths],
                                  dtype=torch.float64)
        torch.testing.assert_close(calculator(certain), 2. * torch.sigmoid(rewards - 11.) - 1.)
        calculator(certain).sum().backward()
        self.assertTrue(torch.isfinite(calculator.raw_threshold.grad))
        self.assertNotEqual(float(calculator.raw_threshold.grad), 0.)

        for include, size in ((True, 51), (False, 43)):
            belief = BeliefFilter(distances=self.geometry.distances, **deepcopy(BELIEF))
            model = JointCommitmentModel(belief, self.geometry.paths, 11, "state",
                                         trainable_threshold=include,
                                         include_acceptability=include)
            fixation, stop, choice, beliefs = model(self.batch.value_indices,
                                                    self.batch.fixations, self.batch.lengths)
            self.assertEqual(model.features(beliefs, self.batch.fixations,
                                            self.batch.lengths).shape[-1], size)
            model.loss(fixation, stop, choice, self.batch.fixations,
                       self.batch.lengths, self.batch.choices, 2.).backward()
            if include:
                self.assertTrue(torch.isfinite(model.acceptability.raw_threshold.grad))
                self.assertNotEqual(float(model.acceptability.raw_threshold.grad), 0.)
            else:
                self.assertIsNone(model.acceptability)

    def test_forward_loss_gradients_and_padding(self):
        for mode in ("state", "increment"):
            model = self.model(mode)
            outputs = model(self.batch.value_indices, self.batch.fixations, self.batch.lengths)
            self.assertEqual([tuple(x.shape) for x in outputs],
                             [(3, 3, 14), (3, 4, 2), (3, 8), (3, 4, 14, 6)])
            loss = model.loss(*outputs[:3], self.batch.fixations, self.batch.lengths,
                              self.batch.choices, 2.)
            loss.backward()
            for parameter in model.parameters():
                if parameter.requires_grad:
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())
            altered = self.batch.fixations.clone()
            altered[1] = torch.tensor([14, 14, 14])
            altered[2, 1:] = 14
            future = model(self.batch.value_indices, altered, self.batch.lengths)
            torch.testing.assert_close(outputs[1], future[1])
            torch.testing.assert_close(outputs[2], future[2])

    def test_increment_zero_without_belief_change(self):
        model = self.model("increment")
        previous = torch.randn((4, 51), dtype=torch.float64)
        current = previous.clone()
        current[:, 28:43] = torch.roll(current[:, 28:43], 1, dims=-1)
        torch.testing.assert_close(model.increment(previous, current),
                                   torch.zeros((4, 8), dtype=torch.float64), rtol=0., atol=0.)

    def test_all_zero_fixation_batch(self):
        batch = self.batch.select(slice(1, 2))
        batch.fixations = batch.fixations[:, :0]
        for mode in ("state", "increment"):
            model = self.model(mode)
            fixation, stop, choice, beliefs = model(batch.value_indices,
                                                     batch.fixations, batch.lengths)
            self.assertEqual(fixation.shape, (1, 0, 14))
            self.assertEqual(stop.shape, (1, 1, 2))
            self.assertEqual(choice.shape, (1, 8))
            self.assertEqual(beliefs.shape, (1, 1, 14, 6))
            loss = model.loss(fixation, stop, choice, batch.fixations, batch.lengths,
                              batch.choices, 2.)
            self.assertTrue(torch.isfinite(loss))

    def test_step_matches_batch_and_checkpoint_roundtrip(self):
        for mode in ("state", "increment"):
            model = self.model(mode)
            fixation, stop, choice, beliefs = model(self.batch.value_indices,
                                                    self.batch.fixations, self.batch.lengths)
            evidence = model.evidence_sequence(beliefs, self.batch.fixations, self.batch.lengths)
            for trial, length in enumerate(self.batch.lengths.tolist()):
                state = None
                for time in range(length + 1):
                    previous = 0 if time == 0 else int(self.batch.fixations[trial, time - 1])
                    eye, hazard, paths, state = model.decision_step(beliefs[trial, time], previous, state)
                    torch.testing.assert_close(paths, evidence[trial, time], atol=1e-12, rtol=1e-12)
                    torch.testing.assert_close(hazard, stop[trial, time], atol=1e-12, rtol=1e-12)
                    if time < length:
                        torch.testing.assert_close(eye, fixation[trial, time])
                    if time == length:
                        torch.testing.assert_close(paths, choice[trial])
            restored = self.model(mode)
            restored.load_state_dict(model.state_dict())
            for old, new in zip((fixation, stop, choice),
                                restored(self.batch.value_indices, self.batch.fixations, self.batch.lengths)):
                torch.testing.assert_close(old, new, rtol=0., atol=0.)

    def test_joint_likelihood_and_stopping_rules(self):
        model = self.model("state")
        model.gamma_lambda = 0.
        fixation = torch.zeros((2, 1, 14), dtype=torch.float64)
        stop = torch.tensor([[[0., -2.], [0., 2.]], [[0., 1.], [0., 0.]]], dtype=torch.float64)
        choice = torch.tensor([[3., 0., 0., 0., 0., 0., 0., 0.],
                               [0., 3., 0., 0., 0., 0., 0., 0.]], dtype=torch.float64)
        fixations = torch.tensor([[1], [-1]])
        lengths = torch.tensor([1, 0])
        choices = torch.tensor([0, 1])
        expected = (np.log(14) / 2 +
                    (-F.log_softmax(stop[0, 0], 0)[0]
                     - F.log_softmax(stop[0, 1], 0)[1]
                     - F.log_softmax(choice[0], 0)[0]
                     - F.log_softmax(stop[1, 0], 0)[1]
                     - F.log_softmax(choice[1], 0)[1]) / 2)
        actual = model.loss(fixation, stop, choice, fixations, lengths, choices, 1.)
        torch.testing.assert_close(actual, expected)
        evidence = torch.tensor([[0., 2.] + [-3.] * 6, [1.] * 8], dtype=torch.float64)
        logits = model.stop_logits(evidence)
        torch.testing.assert_close(logits[:, 1], torch.tensor([1., 0.], dtype=torch.float64))
        differentiable = evidence[:1].clone().requires_grad_()
        model.stop_logits(differentiable)[0, 1].backward()
        torch.testing.assert_close(differentiable.grad,
                                   torch.tensor([[0., 1.] + [0.] * 6], dtype=torch.float64))

    def test_simulation_seed_and_cap_status(self):
        model = self.model("state")
        with torch.no_grad():
            model.initial_head.weight.zero_()
            model.initial_head.bias.fill_(-100.)
        first = simulate_trial(model, self.trials.node_values[0], self.geometry,
                               max_fixations=2, policy="stochastic", seed=42)
        second = simulate_trial(model, self.trials.node_values[0], self.geometry,
                                max_fixations=2, policy="stochastic", seed=42)
        self.assertEqual(first.stop_reason, "max_fixations")
        np.testing.assert_array_equal(first.fixations, second.fixations)
        self.assertEqual(first.path_evidence.shape, (3, 8))
        replay = torch.as_tensor(first.fixations[None], dtype=torch.long)
        lengths = torch.tensor([len(first.fixations)])
        _, _, _, beliefs = model(self.batch.value_indices[:1], replay, lengths)
        expected = model.evidence_sequence(beliefs, replay, lengths)[0].detach().numpy()
        np.testing.assert_allclose(first.path_evidence, expected, atol=1e-12)
        with torch.no_grad():
            model.initial_head.bias.fill_(100.)
        stopped = simulate_trial(model, self.trials.node_values[0], self.geometry,
                                 max_fixations=0, policy="deterministic")
        self.assertTrue(stopped.stopped)
        self.assertEqual(stopped.stop_reason, "policy_stop")
        self.assertEqual(len(stopped.fixations), 0)

    def test_new_checkpoint_loads_the_joint_class(self):
        model = self.model("increment")
        config = {
            "task": {"scale": 1.},
            "model": {"kind": "joint_commitment", "mode": "increment", "threshold": 13,
                      "hidden_size": 16, "belief": deepcopy(BELIEF)},
            "training": {"gamma_lambda": .01},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fit.joblib"
            joblib.dump({"config": config, "state_dict": {
                key: value.detach().numpy() for key, value in model.state_dict().items()
            }}, path)
            loaded, geometry, _ = load_fitted_model(path)
        self.assertIsInstance(loaded, JointCommitmentModel)
        np.testing.assert_array_equal(geometry.paths, self.geometry.paths)
        first = model(self.batch.value_indices, self.batch.fixations, self.batch.lengths)
        second = loaded(self.batch.value_indices, self.batch.fixations, self.batch.lengths)
        for left, right in zip(first, second):
            torch.testing.assert_close(left, right, rtol=0., atol=0.)

    def test_joint_result_rejects_old_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old.joblib"
            joblib.dump({"schema_version": "old-stop-model"}, path)
            with self.assertRaises(ValueError):
                load_result(path, JOINT_SCHEMA)


if __name__ == "__main__":
    unittest.main()
