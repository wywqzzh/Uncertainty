"""Numerical contracts for the independent fixation/choice readout search."""

from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import joblib
import numpy as np
import torch
from torch.nn import functional as F

from uncertainty.bayesian_dynamic_decision import build_model_from_config, load_fitted_model
from uncertainty.bayesian_dynamic_decision.checkpoint import SCHEMA
from uncertainty.bayesian_dynamic_decision.readouts import DecisionReadout
from scripts.descriptive.bayesian_dynamic_decision.readout_search import train
from tests import test_bayesian_dynamic_decision_model as fixtures


FIXATION_OPTIONS = (
    dict(kind="linear", bias=True),
    dict(kind="mlp", hidden_size=8, activation="tanh", bias=True),
    dict(kind="mlp", hidden_size=16, activation="tanh", bias=True),
    dict(kind="mlp", hidden_size=32, activation="tanh", bias=True),
    dict(kind="mlp", hidden_size=16, activation="silu", bias=True),
    dict(kind="residual", hidden_size=16, activation="tanh", bias=True),
    dict(kind="separate_position", hidden_size=16, activation="tanh", bias=True),
    dict(kind="position_interaction", rank=4, bias=True),
    dict(kind="quadratic", bias=True),
)
CHOICE_OPTIONS = (
    dict(kind="linear", bias=False),
    dict(kind="linear", bias=True),
    dict(kind="mlp", hidden_size=8, activation="tanh", bias=False),
    dict(kind="mlp", hidden_size=16, activation="tanh", bias=False),
    dict(kind="mlp", hidden_size=32, activation="tanh", bias=False),
    dict(kind="mlp", hidden_size=16, activation="silu", bias=False),
    dict(kind="residual", hidden_size=16, activation="tanh", bias=False),
    dict(kind="quadratic", bias=False),
    dict(kind="separate_value_uncertainty", hidden_size=16, bias=False),
    dict(kind="uncertainty_gate", hidden_size=16, bias=False),
)


class ReadoutSearchModelTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.BayesianDynamicDecisionModelTests()
        self.fixture.setUp()

    def config(self, fixation=None, choice=None):
        config = self.fixture.checkpoint_config()
        config["model"]["decision_readouts"] = {
            "fixation": deepcopy(FIXATION_OPTIONS[0] if fixation is None else fixation),
            "choice": deepcopy(CHOICE_OPTIONS[0] if choice is None else choice),
        }
        config["model"]["belief"]["initial"] = dict(q_near=.81, a_far=.15, gamma=2.1)
        return config

    def model(self, fixation=None, choice=None):
        return build_model_from_config(self.config(fixation, choice), self.fixture.geometry)

    @staticmethod
    def activate_heads(model):
        """Check hidden branches after leaving their intentional zero-logit start."""
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if not name.startswith("belief.") and name != "stop_baseline":
                    parameter.normal_(std=.08)

    def screening_pairs(self):
        return [(option, CHOICE_OPTIONS[0]) for option in FIXATION_OPTIONS] + [
            (FIXATION_OPTIONS[0], option) for option in CHOICE_OPTIONS[1:]
        ]

    def test_all_candidates_shapes_float64_and_independent_fixed_stop(self):
        f = self.fixture
        for fixation, choice in self.screening_pairs():
            with self.subTest(fixation=fixation, choice=choice):
                model = self.model(fixation, choice)
                fixation_logits, stops, choices, beliefs = f.forward(model)
                self.assertEqual(tuple(fixation_logits.shape), (4, 4, 14))
                self.assertEqual(tuple(stops.shape), (4, 5, 2))
                self.assertEqual(tuple(choices.shape), (4, 8))
                self.assertEqual(tuple(beliefs.shape), (4, 5, 14, 6))
                self.assertTrue(all(value.dtype == torch.float64 for value in model.parameters()))
                self.assertEqual(model.stop_encoder[0].in_features, 28)
                self.assertEqual(model.stop_encoder[0].out_features, 16)
                self.assertEqual(model.stop_head.in_features, 16)
                self.assertEqual(model.stop_head.out_features, 2)
                self.assertIsNone(model.stop_head.bias)
                stop_ids = {id(value) for value in model.stop_encoder.parameters()}
                stop_ids.update(id(value) for value in model.stop_head.parameters())
                self.assertTrue(stop_ids.isdisjoint(id(value) for value in model.fixation_head.parameters()))
                self.assertTrue(stop_ids.isdisjoint(id(value) for value in model.choice_head.parameters()))

        config = self.config(FIXATION_OPTIONS[3], CHOICE_OPTIONS[4])
        config["model"]["hidden_size"] = 32
        self.assertEqual(build_model_from_config(config, f.geometry).stop_encoder[0].out_features, 16)

    def test_choice_excludes_position_and_time_for_every_candidate(self):
        f = self.fixture
        for choice in CHOICE_OPTIONS:
            with self.subTest(choice=choice):
                model = self.model(choice=choice)
                self.activate_heads(model)
                belief = f.forward(model)[3][0, 1].detach().expand(15, -1, -1)
                output = model.decision_logits(belief, torch.arange(15), fixation_count=1)[2]
                torch.testing.assert_close(output, output[:1].expand_as(output), rtol=0., atol=1e-14)
                later = model.decision_logits(belief, torch.arange(15), fixation_count=7)[2]
                torch.testing.assert_close(output, later, rtol=0., atol=0.)

    def test_all_joint_branches_have_finite_gradients_and_ignore_padding(self):
        f = self.fixture
        padded = deepcopy(f.batch)
        padded.fixations = torch.cat((padded.fixations, torch.full((4, 3), -999, dtype=torch.long)), dim=1)
        for fixation, choice in self.screening_pairs():
            with self.subTest(fixation=fixation, choice=choice):
                model = self.model(fixation, choice)
                self.activate_heads(model)
                parameters = tuple(model.parameters())
                loss = f.loss(model)
                gradients = torch.autograd.grad(loss, parameters)
                for (name, _), gradient in zip(model.named_parameters(), gradients):
                    self.assertTrue(torch.isfinite(gradient).all(), name)
                    self.assertGreater(float(gradient.abs().sum()), 0., name)
                padded_loss = f.loss(model, padded)
                torch.testing.assert_close(padded_loss, loss, rtol=0., atol=1e-13)
                for actual, expected in zip(torch.autograd.grad(padded_loss, parameters), gradients):
                    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)

    def test_zero_logits_initialization_keeps_hidden_gradients_finite(self):
        f = self.fixture
        for choice in CHOICE_OPTIONS:
            with self.subTest(choice=choice):
                model = self.model(choice=choice)
                logits = f.forward(model)[2]
                torch.testing.assert_close(logits, torch.zeros_like(logits), rtol=0., atol=0.)
                gradients = torch.autograd.grad(F.cross_entropy(logits, f.batch.choices),
                                                tuple(model.choice_head.parameters()))
                self.assertTrue(all(torch.isfinite(value).all() for value in gradients))
                for (name, _), gradient in zip(model.choice_head.named_parameters(), gradients):
                    if name.startswith(("hidden.", "value.", "uncertainty.")):
                        torch.testing.assert_close(gradient, torch.zeros_like(gradient), rtol=0., atol=0.)

    def test_replay_matches_batch_and_zero_fixation_terminal(self):
        f = self.fixture
        for fixation, choice in self.screening_pairs():
            with self.subTest(fixation=fixation, choice=choice):
                model = self.model(fixation, choice)
                self.activate_heads(model)
                fixation_logits, stops, choices, beliefs = f.forward(model)
                for trial, length in enumerate(f.batch.lengths.tolist()):
                    for time in range(length + 1):
                        previous = 0 if time == 0 else int(f.batch.fixations[trial, time - 1])
                        step = model.decision_logits(beliefs[trial, time], previous, fixation_count=time)
                        torch.testing.assert_close(step[1], stops[trial, time], rtol=1e-12, atol=1e-13)
                        if time < length:
                            torch.testing.assert_close(step[0], fixation_logits[trial, time], rtol=1e-12, atol=1e-13)
                        if time == length:
                            torch.testing.assert_close(step[2], choices[trial], rtol=1e-12, atol=1e-13)
                zero = deepcopy(f.batch.select(slice(2, 3)))
                zero.fixations = torch.empty((1, 0), dtype=torch.long)
                zero.lengths = torch.zeros(1, dtype=torch.long)
                zero_output = f.forward(model, zero)
                self.assertEqual(tuple(zero_output[0].shape), (1, 0, 14))
                self.assertEqual(tuple(zero_output[1].shape), (1, 1, 2))
                torch.testing.assert_close(zero_output[2][0], choices[2], rtol=1e-12, atol=1e-13)
                self.assertTrue(torch.isfinite(f.loss(model, zero)))

    def test_new_and_legacy_checkpoints_roundtrip(self):
        f = self.fixture
        configs = [self.config(fixation, choice) for fixation, choice in self.screening_pairs()]
        for readout in ("local", "linear", "mlp"):
            for choice in ("shared", "node_linear", "node_mlp"):
                legacy = f.checkpoint_config(readout)
                if choice != "shared":
                    legacy["model"]["choice_readout"] = choice
                configs.append(legacy)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fit.joblib"
            for config in configs:
                with self.subTest(model=config["model"].get("decision_readouts", config["model"]["readout"])):
                    model = build_model_from_config(config, f.geometry)
                    self.activate_heads(model)
                    joblib.dump(dict(schema_version=SCHEMA, config=config,
                                     state_dict={name: value.detach().numpy().copy()
                                                 for name, value in model.state_dict().items()}), path)
                    restored, geometry, result = load_fitted_model(path)
                    self.assertEqual(result["config"], config)
                    np.testing.assert_array_equal(geometry.paths, f.geometry.paths)
                    for actual, expected in zip(f.forward(restored), f.forward(model)):
                        torch.testing.assert_close(actual, expected, rtol=0., atol=0.)

    def test_position_interaction_matches_small_hand_computation(self):
        readout = DecisionReadout(43, 14, kind="position_interaction", rank=2)
        self.assertTrue(readout.output.weight.eq(0).all())
        self.assertGreater(float(readout.belief_factor.weight.abs().sum()), 0.)
        self.assertGreater(float(readout.position_factor.weight.abs().sum()), 0.)
        with torch.no_grad():
            for parameter in readout.parameters():
                parameter.zero_()
            readout.linear.weight[0, 0] = .2
            readout.linear.weight[0, 14] = -.1
            readout.linear.bias[0] = .3
            readout.belief_factor.weight[0, 0] = .5
            readout.belief_factor.weight[1, 14] = .4
            readout.position_factor.weight[:, 3] = torch.tensor([.2, -.5], dtype=torch.float64)
            readout.position_factor.weight[:, 5] = torch.tensor([-.1, .25], dtype=torch.float64)
            readout.output.weight[0] = torch.tensor([2., -3.], dtype=torch.float64)
        inputs = torch.zeros((2, 43), dtype=torch.float64)
        inputs[:, 0] = 6.
        inputs[:, 14] = .5
        inputs[0, 28 + 3] = 1.
        inputs[1, 28 + 5] = 1.
        expected = torch.zeros((2, 14), dtype=torch.float64)
        expected[:, 0] = torch.tensor([2.95, .70], dtype=torch.float64)
        torch.testing.assert_close(readout(inputs), expected, rtol=0., atol=1e-14)

    def test_quadratic_is_node_interleaved_with_scaled_second_order_terms(self):
        for input_size, output_size in ((28, 8), (43, 14)):
            with self.subTest(input_size=input_size):
                readout = DecisionReadout(input_size, output_size, kind="quadratic", bias=False)
                self.assertEqual(readout.output.in_features, 70 + input_size - 28)
                inputs = torch.zeros((2, input_size), dtype=torch.float64)
                inputs[:, :14] = torch.arange(1., 15., dtype=torch.float64) / 3.
                inputs[:, 14:28] = torch.arange(1., 15., dtype=torch.float64) / 15.
                if input_size == 43:
                    inputs[0, 28] = 1.
                    inputs[1, 42] = 1.
                expected_features = torch.zeros((2, 70 + input_size - 28), dtype=torch.float64)
                for node in range(14):
                    mean, entropy = inputs[:, node], inputs[:, 14 + node]
                    expected_features[:, 5 * node:5 * node + 5] = torch.stack(
                        (mean, entropy, mean * mean / 36., entropy * entropy, mean * entropy / 6.), dim=1)
                if input_size == 43:
                    expected_features[:, 70:] = inputs[:, 28:]
                with torch.no_grad():
                    readout.output.weight.copy_(torch.arange(readout.output.weight.numel(), dtype=torch.float64)
                                                .reshape_as(readout.output.weight) / 1000.)
                torch.testing.assert_close(readout(inputs), F.linear(expected_features, readout.output.weight),
                                           rtol=1e-14, atol=1e-14)

    def test_residual_starts_as_its_linear_branch(self):
        for input_size, output_size, bias in ((43, 14, True), (28, 8, False)):
            readout = DecisionReadout(input_size, output_size, kind="residual", bias=bias)
            inputs = torch.randn((3, 2, input_size), dtype=torch.float64)
            torch.testing.assert_close(readout(inputs), readout.linear(inputs), rtol=0., atol=0.)
            self.assertIsNone(readout.output.bias)


class ReadoutSearchTrainingTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.BayesianDynamicDecisionModelTests()
        self.fixture.setUp()

    def assert_nested_equal(self, actual, expected):
        if torch.is_tensor(expected):
            torch.testing.assert_close(actual, expected, rtol=0., atol=0.)
        elif isinstance(expected, np.ndarray):
            np.testing.assert_array_equal(actual, expected)
        elif isinstance(expected, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for key in expected:
                self.assert_nested_equal(actual[key], expected[key])
        elif isinstance(expected, (list, tuple)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assert_nested_equal(value, target)
        else:
            self.assertEqual(actual, expected)

    def test_resume_two_plus_two_matches_four_and_search_never_evaluates_test(self):
        f = self.fixture
        config = f.checkpoint_config()
        config.update(dataset="fixture")
        config["model"]["decision_readouts"] = {
            "fixation": FIXATION_OPTIONS[7], "choice": CHOICE_OPTIONS[9],
        }
        config["training"]["batch_size"] = 2
        prepared = dict(dataset="fixture", path=Path("/tmp/readout_search_fixture.joblib"),
                        geometry=f.geometry,
                        split={key: [key] for key in ("train", "validation", "test")},
                        subsets={key: dict(trials=f.trials, sessions=np.array([key] * 4))
                                 for key in ("train", "validation", "test")})
        real_evaluate, real_make_tensors = train.evaluate_model, train.make_tensors

        def evaluate_without_test(model, tensors, part, geometry, batch_size):
            self.assertIsNot(part, prepared["subsets"]["test"])
            return real_evaluate(model, tensors, part, geometry, batch_size)

        def tensors_without_test(data, settings, device):
            self.assertEqual(set(data["subsets"]), {"train", "validation"})
            return real_make_tensors(data, settings, device)

        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(train, "load_dataset", return_value=prepared), \
                mock.patch.object(train, "evaluate_model", side_effect=evaluate_without_test) as evaluation, \
                mock.patch.object(train, "make_tensors", side_effect=tensors_without_test), \
                redirect_stdout(StringIO()):
            resumed_path, direct_path = (Path(directory) / name for name in ("resumed.joblib", "direct.joblib"))
            train.fit_one(config, resumed_path, device="cpu", max_epochs=2)
            resumed_summary = train.fit_one(config, resumed_path, device="cpu", max_epochs=4)
            train.fit_one(config, direct_path, device="cpu", max_epochs=4)
            self.assertEqual(resumed_summary["status"], "resumed")
            self.assertEqual(evaluation.call_count, 16)
            resumed, direct = joblib.load(resumed_path), joblib.load(direct_path)
            self.assertNotIn("test", resumed)
            self.assertNotIn("test", direct)
            self.assertEqual(resumed["epochs"], 4)
            self.assertEqual(resumed["initial_state_sha256"], direct["initial_state_sha256"])
            self.assert_nested_equal(resumed["state_dict"], direct["state_dict"])
            self.assert_nested_equal(resumed["history"], direct["history"])
            self.assert_nested_equal(resumed["validation"], direct["validation"])
            resumed_state = torch.load(resumed_path.with_suffix(".resume.pt"), weights_only=False)
            direct_state = torch.load(direct_path.with_suffix(".resume.pt"), weights_only=False)
            for key in ("last_state_dict", "optimizer_state_dict", "np_rng_state", "torch_rng_state",
                        "cuda_rng_state_all", "best_state", "best_score", "best_epoch", "stale"):
                self.assert_nested_equal(resumed_state[key], direct_state[key])
            changed = deepcopy(config)
            changed["model"]["decision_readouts"]["choice"] = CHOICE_OPTIONS[0]
            with self.assertRaisesRegex(ValueError, "Configuration differs"):
                train.fit_one(changed, resumed_path, device="cpu", max_epochs=5)

    def test_module_initialization_is_independent_of_partner_architecture(self):
        f = self.fixture
        models = []
        for fixation, choice in ((FIXATION_OPTIONS[0], CHOICE_OPTIONS[0]),
                                 (FIXATION_OPTIONS[3], CHOICE_OPTIONS[0]),
                                 (FIXATION_OPTIONS[0], CHOICE_OPTIONS[4])):
            config = f.checkpoint_config()
            config["model"]["decision_readouts"] = dict(fixation=fixation, choice=choice)
            torch.manual_seed(1234)
            model = build_model_from_config(config, f.geometry)
            train._initialize_modules(model, config, 1234)
            models.append(model)
        self.assert_nested_equal(models[0].choice_head.state_dict(), models[1].choice_head.state_dict())
        self.assert_nested_equal(models[0].fixation_head.state_dict(), models[2].fixation_head.state_dict())
        for model in models[1:]:
            self.assert_nested_equal(models[0].stop_encoder.state_dict(), model.stop_encoder.state_dict())
            self.assert_nested_equal(models[0].stop_head.state_dict(), model.stop_head.state_dict())
            self.assert_nested_equal(models[0].belief.state_dict(), model.belief.state_dict())


if __name__ == "__main__":
    unittest.main()
