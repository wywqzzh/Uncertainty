"""Belief-only choice readouts and terminal/simulation consistency."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
import torch
from torch.nn import functional as F

from uncertainty.bayesian_dynamic_decision import build_model_from_config, load_fitted_model, simulate_trial
from uncertainty.bayesian_dynamic_decision.checkpoint import SCHEMA
from scripts.descriptive.bayesian_dynamic_decision.common import default_config, default_output_dir
from tests import test_bayesian_dynamic_decision_model as fixture_tests


class ChoiceReadoutTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixture_tests.BayesianDynamicDecisionModelTests()
        self.fixture.setUp()

    def test_architecture_terminal_indexing_and_belief_only_inputs(self):
        f = self.fixture
        for choice_readout in ("node_mlp", "node_linear"):
            model = f.model(choice_readout=choice_readout)
            if choice_readout == "node_mlp":
                self.assertEqual(model.choice_encoder[0].in_features, 28)
                self.assertEqual(model.choice_encoder[0].out_features, 16)
                self.assertIsInstance(model.choice_encoder[1], torch.nn.Tanh)
                self.assertEqual(tuple(model.choice_head.weight.shape), (8, 16))
            else:
                self.assertIsInstance(model.choice_encoder, torch.nn.Identity)
                self.assertEqual(tuple(model.choice_head.weight.shape), (8, 28))
            self.assertIsNone(model.choice_head.bias)
            self.assertTrue(model.choice_head.weight.eq(0).all())
            choice_parameters = {id(value) for value in model.choice_encoder.parameters()}
            self.assertTrue(choice_parameters.isdisjoint(id(value) for value in model.stop_encoder.parameters()))
            with torch.no_grad():
                model.choice_head.weight.normal_(std=.1)
            output = f.forward(model)
            features = model.features(output[3], f.batch.fixations, f.batch.lengths)
            terminal = features[torch.arange(4), f.batch.lengths, :28]
            hidden = terminal
            if choice_readout == "node_mlp":
                hidden = torch.tanh(F.linear(terminal, model.choice_encoder[0].weight, model.choice_encoder[0].bias))
            expected = F.linear(hidden, model.choice_head.weight)
            torch.testing.assert_close(output[2], expected)
            for trial, length in enumerate(f.batch.lengths.tolist()):
                previous = 0 if length == 0 else int(f.batch.fixations[trial, length-1])
                choice = model.decision_logits(output[3][trial, length], previous, length)[2]
                torch.testing.assert_close(choice, output[2][trial])
            belief = output[3][0, 1].detach().expand(15, -1, -1)
            choices = model.decision_logits(belief, torch.arange(15), 1)[2]
            torch.testing.assert_close(choices, choices[:1].expand_as(choices))
            torch.testing.assert_close(choices, model.decision_logits(belief, torch.arange(15), 3)[2])

    def test_choice_gradients_and_joint_padding_invariance(self):
        f = self.fixture
        for choice_readout in ("node_mlp", "node_linear"):
            for readout in ("local", "linear", "mlp"):
                model = f.model(readout, choice_readout=choice_readout, initial=dict(q_near=.81, a_far=.15, gamma=2.1))
                with torch.no_grad():
                    model.choice_head.weight.normal_(std=.1)
                output = f.forward(model)
                F.cross_entropy(output[2], f.batch.choices).backward()
                names = ["choice_head.weight", "belief.q_near", "belief.a_far", "belief.log_gamma"]
                if choice_readout == "node_mlp":
                    names.extend(("choice_encoder.0.weight", "choice_encoder.0.bias"))
                for name in names:
                    gradient = dict(model.named_parameters())[name].grad
                    self.assertTrue(torch.isfinite(gradient).all(), name)
                    self.assertGreater(float(gradient.abs().sum()), 0., name)
                self.assertIsNone(model.stop_head.weight.grad)
                self.assertIsNone(model.stop_encoder[0].weight.grad)
                self.assertIsNone(model.fixation_head.weight.grad)
                parameters = tuple(model.parameters())
                loss = f.loss(model)
                gradients = torch.autograd.grad(loss, parameters)
                self.assertTrue(all(torch.isfinite(value).all() for value in gradients))
                padded = deepcopy(f.batch)
                padded.fixations = torch.cat((padded.fixations, torch.full((4, 3), -999, dtype=torch.long)), 1)
                padded_loss = f.loss(model, padded)
                torch.testing.assert_close(loss, padded_loss, rtol=0., atol=1e-13)
                torch.testing.assert_close(f.forward(model, padded)[2], output[2])
                for actual, expected in zip(torch.autograd.grad(padded_loss, parameters), gradients):
                    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)

    def test_checkpoint_and_simulation_replay(self):
        f = self.fixture
        for choice_readout in ("node_mlp", "node_linear"):
            config = f.checkpoint_config()
            config["model"]["choice_readout"] = choice_readout
            model = build_model_from_config(config, f.geometry)
            with torch.no_grad():
                model.stop_baseline.fill_(-100.)
                model.choice_head.weight.normal_(std=.1)
            result = dict(schema_version=SCHEMA, config=config,
                          state_dict={name: value.detach().numpy() for name, value in model.state_dict().items()})
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "fit.joblib"
                joblib.dump(result, path)
                restored, geometry, _ = load_fitted_model(path)
                for actual, expected in zip(f.forward(restored), f.forward(model)):
                    torch.testing.assert_close(actual, expected, rtol=0., atol=0.)
                values = f.trials.node_values[0]
                first = simulate_trial(restored, values, geometry, max_fixations=3, policy="stochastic", seed=7)
                second = simulate_trial(restored, values, geometry, max_fixations=3, policy="stochastic", seed=7)
                np.testing.assert_array_equal(first.fixations, second.fixations)
                np.testing.assert_array_equal(first.chosen_path, second.chosen_path)
                replay = restored(f.batch.value_indices[:1], torch.tensor(first.fixations)[None], torch.tensor([3]))
                np.testing.assert_allclose(first.choice_probabilities, replay[2][0].softmax(-1).detach(), atol=1e-14)
                np.testing.assert_allclose(first.beliefs, replay[3][0].detach(), atol=1e-14)
                zero = simulate_trial(restored, values, geometry, max_fixations=0)
                replay_zero = restored(f.batch.value_indices[:1], torch.empty((1, 0), dtype=torch.long), torch.tensor([0]))
                np.testing.assert_allclose(zero.choice_probabilities, replay_zero[2][0].softmax(-1).detach(), atol=1e-14)
            self.assertEqual(default_config()["model"]["choice_readout"], "shared")
            self.assertNotEqual(default_output_dir("linear"), default_output_dir("linear", choice_readout))
        self.assertNotEqual(default_output_dir("linear", "node_mlp"), default_output_dir("linear", "node_linear"))


if __name__ == "__main__":
    unittest.main()
