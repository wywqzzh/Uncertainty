"""Exact shared-node posterior comparison against exhaustive enumeration."""

import itertools
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import torch
from torch.nn import functional as F

from uncertainty.task import make_geometry
from uncertainty.bayesian_dynamic_decision.path_confidence import PathComparison
from uncertainty.bayesian_dynamic_decision.checkpoint import (
    build_model_from_config,
    load_fitted_model,
    POSTERIOR_CONFIRMATION_SCHEMA,
    POSTERIOR_TWO_CONFIRMATION_SCHEMA,
)
from uncertainty.bayesian_dynamic_decision.simulation import simulate_batch
from scripts.descriptive.bayesian_dynamic_decision.common import default_config
from scripts.descriptive.bayesian_dynamic_decision.path_confidence.common import condition_snapshot
from scripts.descriptive.bayesian_dynamic_decision.path_confidence.common import initial_record
from scripts.descriptive.bayesian_dynamic_decision.path_confidence.audit import (
    decision as numpy_decision,
)


class PathComparisonTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.geometry = make_geometry(1.0, layout="bhv")
        self.compare = PathComparison(self.geometry.paths)

    def test_equal_known_rewards_and_unique_winner(self):
        states = F.one_hot(torch.zeros((2, 14), dtype=torch.long), 6).double()
        states[1, self.geometry.paths[0] - 1] = F.one_hot(torch.tensor(5), 6).double()
        probability, weak, maximum = self.compare(states)
        torch.testing.assert_close(probability[0], torch.full((8,), 1 / 8, dtype=torch.float64))
        torch.testing.assert_close(weak[0], torch.ones(8, dtype=torch.float64))
        torch.testing.assert_close(probability[1], F.one_hot(torch.tensor(0), 8).double())
        torch.testing.assert_close(weak[1], probability[1])
        torch.testing.assert_close(maximum.sum(-1), torch.ones(2, dtype=torch.float64))

    def test_exhaustive_binary_values_with_ties_and_shared_nodes(self):
        rng = np.random.default_rng(27)
        high = rng.uniform(0.05, 0.95, 14)
        states = np.zeros((14, 6))
        states[:, 0], states[:, 5] = 1 - high, high
        worlds = np.array(list(itertools.product((0, 1), repeat=14)))
        mass = np.where(worlds, high, 1 - high).prod(-1)
        values = 1 + 5 * worlds
        reward = values[:, self.geometry.paths - 1].sum(-1)
        maximum = reward.max(-1)
        winners = reward == maximum[:, None]
        expected = (mass[:, None] * winners / winners.sum(-1, keepdims=True)).sum(0)
        weak = (mass[:, None] * winners).sum(0)
        pmf = np.bincount(maximum - 3, weights=mass, minlength=16)
        actual = self.compare(torch.tensor(states))
        for output, reference in zip(actual, (expected, weak, pmf)):
            np.testing.assert_allclose(output, reference, atol=3e-14, rtol=0)

    def test_normalization_symmetry_and_gradients(self):
        torch.manual_seed(7)
        logits = torch.randn((3, 14, 6), dtype=torch.float64, requires_grad=True)
        states = logits.softmax(-1)
        probability, weak, maximum = self.compare(states)
        torch.testing.assert_close(probability.sum(-1), torch.ones(3, dtype=torch.float64))
        self.assertTrue(torch.all(weak >= probability - 1e-14))
        self.assertTrue(torch.all(weak <= 1 + 1e-14))
        torch.testing.assert_close(maximum.sum(-1), torch.ones(3, dtype=torch.float64))
        (-probability[:, 0].log().sum() + weak[:, 0].sum()).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(float(logits.grad.abs().sum()), 0.0)
        uniform = self.compare(torch.full((14, 6), 1 / 6, dtype=torch.float64))[0]
        torch.testing.assert_close(uniform, torch.full((8,), 1 / 8, dtype=torch.float64))



class PosteriorConfirmationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.geometry = make_geometry(1.0, layout="bhv")
        self.values = torch.arange(14).repeat(3, 1) % 6
        self.fixations = torch.tensor([[1, 3, 7], [2, 0, 0], [0, 0, 0]])
        self.lengths = torch.tensor([3, 1, 0])

    def config(self, mechanism="posterior_confirmation"):
        config = default_config()
        config["model"]["belief"]["memory_retention"] = 0.99
        config["model"].update(kind="path_confidence",
            joint_contrast=dict(datasets=["a", "b"]),
            path_confidence=dict(mechanism=mechanism))
        return config

    def test_confirmation_mask_loss_gradients_step_and_checkpoint(self):
        self.check_model("posterior_confirmation", POSTERIOR_CONFIRMATION_SCHEMA)

    def test_two_confirmation_mask_gradients_simulation_checkpoint(self):
        self.check_model('posterior_confirmation', POSTERIOR_TWO_CONFIRMATION_SCHEMA, include_confidence=False)

    def check_model(self, mechanism, schema, include_confidence=True):
        torch.manual_seed(1234)
        config = self.config(mechanism)
        if not include_confidence:
            config['model']['path_confidence']['include_confidence'] = False
            config['training']['gamma_lambda'] = 0.
        model = build_model_from_config(config, self.geometry)
        output = model(self.values, self.fixations, self.lengths, 1)
        self.assertEqual(
            [tuple(t.shape) for t in output], [(3, 3, 14), (3, 4, 2), (3, 8), (3, 4, 14, 6)]
        )
        changed = self.fixations.clone()
        changed[torch.arange(3)[None] >= self.lengths[:, None]] = 14
        for a, b in zip(output, model(self.values, changed, self.lengths, 1)):
            torch.testing.assert_close(a, b, atol=0.0, rtol=0.0)
        model.loss(
            *output[:3], self.fixations, self.lengths, torch.tensor([0, 3, 7]), 2.0
        ).backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        view = condition_snapshot(model, config, self.geometry, 1)
        with torch.no_grad():
            states = output[3][:, 0]
            base = view.fixation_head(
                view.state_features(states, torch.zeros(3, dtype=torch.long))
            )
            values = view.decision_values(states, base)
            for index in range(3):
                expected = numpy_decision(view, states[index].numpy(), base[index].numpy())
                actual = (
                    values["fixation_logits"][index].softmax(-1).numpy(),
                    values["choice_probability"][index].numpy(),
                    values["stop_score"][index].sigmoid().numpy(),
                )
                for a, b in zip(actual, expected):
                    np.testing.assert_allclose(a, b, atol=3e-13, rtol=0)
        for i, length in enumerate(self.lengths.tolist()):
            for t in range(length + 1):
                step = view.decision_logits(
                    output[3][i, t], self.fixations[i, t - 1] if t else 0
                )
                torch.testing.assert_close(step[1], output[1][i, t])
                if t < length:
                    torch.testing.assert_close(step[0], output[0][i, t])
                else:
                    torch.testing.assert_close(step[2], output[2][i])
                probability = step[1].softmax(-1)
                joint = probability[0] + (probability[1] * step[2].softmax(-1)).sum()
                torch.testing.assert_close(joint, torch.ones_like(joint))
        a = simulate_batch(view, self.values, max_fixations=4, seed=17)
        b = simulate_batch(view, self.values, max_fixations=4, seed=17)
        for key in vars(a):
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "fit.joblib"
            joblib.dump(
                dict(
                    schema_version=schema,
                    config=config,
                    state_dict={k: v.detach().numpy() for k, v in model.state_dict().items()},
                ),
                path,
            )
            restored, _, _ = load_fitted_model(path)
            for a, b in zip(output, restored(self.values, self.fixations, self.lengths, 1)):
                torch.testing.assert_close(a, b, atol=0.0, rtol=0.0)

    def test_two_confirmation_formula_and_no_probability_parameter(self):
        from uncertainty.bayesian_dynamic_decision.confirmation_stop import ConfirmationStop
        config = self.config()
        config['model']['path_confidence']['include_confidence'] = False
        model = build_model_from_config(config, self.geometry)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 624)
        self.assertNotIn('raw_confidence_weight', model.state_dict())
        states = torch.randn(4, 14, 6, dtype=torch.float64).softmax(-1)
        base = model.fixation_head(model.state_features(states, 0))
        values = model.decision_values(states, base)
        expected = ConfirmationStop(self.geometry.paths)(states, base)[..., 1]
        torch.testing.assert_close(values['stop_score'], expected, rtol=0, atol=2e-15)
        original = model.comparison(states)
        with patch.object(model.comparison, 'forward', return_value=(
                torch.full_like(original[0], 1/8), original[1], original[2])):
            changed = model.decision_values(states, base)
        torch.testing.assert_close(values['stop_score'], changed['stop_score'], rtol=0, atol=0)
        self.assertNotIn('confidence', values['components'])

    def test_original_belief_probability_and_linear_fixation(self):
        config = self.config()
        config["model"]["joint_contrast"]["datasets"] = list("abcde")
        model = build_model_from_config(config, self.geometry)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 628)
        self.assertFalse(any(
            word in name for name, _ in model.named_parameters()
            for word in ("temperature", "risk_tilt", "path_prior", "attention", "reward_threshold")
        ))
        states = torch.randn(4, 14, 6, dtype=torch.float64).softmax(-1)
        base = model.fixation_head(model.state_features(states, 0))
        values = model.decision_values(states, base)
        expected = torch.tensor(np.array([
            numpy_decision(model, state.numpy(), logits.detach().numpy())[1]
            for state, logits in zip(states, base)
        ]))
        torch.testing.assert_close(values["choice_probability"], expected, atol=2e-15, rtol=0)
        torch.testing.assert_close(values["choice_logits"].softmax(-1), expected, atol=2e-15, rtol=0)
        torch.testing.assert_close(values["fixation_logits"], base, atol=0, rtol=0)
        expected_stop = (model.stop_bias + model.confidence_weight * expected.amax(-1).logit()
                         + model.policy_confirmation_weight * (values['policy_certainty'] - .5)
                         + model.path_confirmation_weight * (values['path_certainty'] - .5))
        torch.testing.assert_close(values["stop_score"], expected_stop)

    def test_zero_fixation_likelihood(self):
        model = build_model_from_config(self.config(), self.geometry)
        fixations = torch.zeros(2, 0, dtype=torch.long)
        lengths = torch.zeros(2, dtype=torch.long)
        choices = torch.tensor([0, 4])
        output = model(self.values[:2], fixations, lengths, 0)
        self.assertEqual(output[0].shape, (2, 0, 14))
        expected = (
            -output[1][:, 0].log_softmax(-1)[:, 1].mean()
            -output[2].log_softmax(-1)[torch.arange(2), choices].mean()
            +model.observation_penalty()
        )
        actual = model.loss(*output[:3], fixations, lengths, choices, 2.)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertTrue(torch.isfinite(model.raw_confidence_weight.grad))

    def test_removed_mechanism_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported posterior"):
            build_model_from_config(self.config("raw_posterior"), self.geometry)

    def test_confirmation_features_and_policy_gradient(self):
        config = self.config("posterior_confirmation")
        config["model"]["joint_contrast"]["datasets"] = list("abcde")
        model = build_model_from_config(config, self.geometry)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 628)
        states = torch.full((2, 14, 6), 1 / 6, dtype=torch.float64)
        path = self.geometry.paths[0] - 1
        states[1, path] = F.one_hot(torch.tensor(2), 6).double()
        base = torch.zeros(2, 14, dtype=torch.float64, requires_grad=True)
        values = model.decision_values(states, base)
        torch.testing.assert_close(values['policy_certainty'], torch.tensor([0., 3 / 14], dtype=torch.float64))
        torch.testing.assert_close(values['path_certainty'][1], torch.tensor(1., dtype=torch.float64))
        expected = (model.stop_bias + model.confidence_weight * values['choice_probability'].amax(-1).logit()
                    + model.policy_confirmation_weight * (values['policy_certainty'] - .5)
                    + model.path_confirmation_weight * (values['path_certainty'] - .5))
        torch.testing.assert_close(values['stop_score'], expected)
        torch.testing.assert_close(values['choice_probability'], model.comparison(states)[0])
        values['stop_score'].sum().backward()
        self.assertGreater(float(base.grad[1, path].sum()), 0.)
        self.assertGreater(float(model.log_policy_confirmation_weight.grad.abs()), 0.)
        self.assertGreater(float(model.log_path_confirmation_weight.grad.abs()), 0.)

    def test_condition_subset_preserves_splits_and_order(self):
        config = self.config()
        config['model']['joint_contrast'] = dict(
            datasets=['no_mask', 'high', 'low'], contrasts=['reference', '1', '0.0625'])
        splits = {name: {'train': [i], 'validation': [i+3], 'test': [i+6]}
                  for i, name in enumerate(('no_mask', 'high', 'low'))}
        splits['no_mask']['train'] = list(range(3000))
        saved = dict(config=config, split=splits, fit_seed=1234)
        with patch('scripts.descriptive.bayesian_dynamic_decision.path_confidence.common.baseline_record',
                   return_value=saved):
            result = initial_record('yaya_mvb', contrasts=['1', 'reference'])
        joint = result['config']['model']['joint_contrast']
        self.assertEqual(joint['datasets'], ['no_mask', 'high'])
        self.assertEqual(joint['contrasts'], ['reference', '1'])
        self.assertEqual(result['split'], {name: splits[name] for name in joint['datasets']})
        self.assertEqual(result['training_subsample']['selected_count'], 2088)
        self.assertEqual(result['training_subsample']['original_count'], 3000)
        expected = np.sort(np.random.default_rng(1234).choice(3000, 2088, replace=False))
        np.testing.assert_array_equal(result['split']['no_mask']['train'], expected)
        model = build_model_from_config(result['config'], self.geometry)
        self.assertEqual(model.belief.gamma.shape, (2,))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 625)


if __name__ == "__main__":
    unittest.main()
