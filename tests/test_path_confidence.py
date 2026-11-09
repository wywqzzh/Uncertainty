"""Exact shared-node probabilities, differentiability and causal model APIs."""

from copy import deepcopy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import joblib
import numpy as np
import torch
from torch.nn import functional as F

from uncertainty.bayesian_dynamic_decision import PathConfidence, PathConfidenceModel, simulate_batch, simulate_trial
from uncertainty.bayesian_dynamic_decision.checkpoint import (
    SCHEMA, PATH_CONFIDENCE_SCHEMA, build_model_from_config, load_fitted_model,
)
from uncertainty.task import make_geometry
from scripts.descriptive.bayesian_dynamic_decision.common import default_config
from scripts.descriptive.bayesian_dynamic_decision.path_confidence.common import (
    build_model as build_confidence, condition_snapshot, initial_record,
    load_model as load_confidence,
)


def enumerate_beliefs(beliefs, paths, supports):
    """Independent reference, summing all 2**14 complete node assignments."""
    bits = (torch.arange(2**14)[:, None] >> torch.arange(14)) & 1
    categories = supports[torch.arange(14)[None], bits]
    values = categories + 1
    rewards = values[:, paths - 1].sum(-1)
    winners = rewards == rewards.amax(-1, keepdim=True)
    mass = beliefs[:, torch.arange(14)[None], categories].prod(-1)
    confidence = mass @ winners.double()
    reward_pmfs = torch.stack([
        mass @ F.one_hot(rewards[:, path] - 3, 16).double() for path in range(8)
    ], dim=1)
    return confidence, reward_pmfs


class PathProbabilityTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1234)
        self.geometry = make_geometry(1.)
        self.probability = PathConfidence(self.geometry.paths)

    def test_exact_joint_enumeration_with_ties_and_shared_nodes(self):
        supports = torch.stack([torch.randperm(6)[:2] for _ in range(14)])
        weights = torch.rand(3, 14, dtype=torch.float64) * .8 + .1
        beliefs = torch.zeros(3, 14, 6, dtype=torch.float64)
        beliefs.scatter_(-1, supports[None].expand(3, -1, -1), torch.stack((weights, 1. - weights), -1))
        expected, pmfs = enumerate_beliefs(beliefs, torch.tensor(self.geometry.paths.copy()), supports)
        torch.testing.assert_close(self.probability(beliefs), expected, atol=2e-14, rtol=2e-14)
        torch.testing.assert_close(self.probability.reward_distributions(beliefs), pmfs, atol=2e-14, rtol=2e-14)

    def test_deterministic_unique_winner_and_all_tied(self):
        values = torch.zeros(14, dtype=torch.long)
        values[torch.tensor([0, 2, 6])] = 5
        unique = F.one_hot(values, 6).double()
        expected = F.one_hot(torch.tensor(0), 8).double()
        torch.testing.assert_close(self.probability(unique), expected, atol=0., rtol=0.)
        equal = F.one_hot(torch.zeros(14, dtype=torch.long), 6).double()
        torch.testing.assert_close(self.probability(equal), torch.ones(8, dtype=torch.float64), atol=0., rtol=0.)

    def test_uniform_symmetry_and_not_independent_path_rewards(self):
        beliefs = torch.full((14, 6), 1 / 6, dtype=torch.float64)
        q = self.probability(beliefs)
        torch.testing.assert_close(q, q[0].expand(8), atol=1e-15, rtol=0.)
        self.assertGreater(float(q.sum()), 1.)
        pmfs = self.probability.reward_distributions(beliefs)
        torch.testing.assert_close(pmfs.sum(-1), torch.ones(8, dtype=torch.float64))
        naive = (pmfs[0] * pmfs[1:].cumsum(-1).prod(0)).sum()
        self.assertGreater(float((naive - q[0]).abs()), .001)

    def test_leading_dimensions_path_order_and_gradcheck(self):
        permutation = np.array([7, 2, 4, 0, 6, 1, 5, 3])
        other = PathConfidence(self.geometry.paths[permutation])
        logits = torch.randn(2, 3, 14, 6, dtype=torch.float64)
        beliefs = logits.softmax(-1)
        torch.testing.assert_close(other(beliefs), self.probability(beliefs)[..., permutation])
        logits = logits[:1, :1].detach().requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(lambda x: self.probability(x.softmax(-1)), (logits,), fast_mode=True))
        state = torch.get_rng_state().clone()
        self.probability(beliefs)
        torch.testing.assert_close(torch.get_rng_state(), state)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_determinism_and_cpu_probability_gradient_agreement(self):
        deterministic = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            cpu = torch.randn(3, 14, 6, dtype=torch.float64, requires_grad=True)
            weights = torch.randn(3, 8, dtype=torch.float64)
            expected = self.probability(cpu.softmax(-1))
            (expected * weights).sum().backward()
            module = deepcopy(self.probability).cuda()
            gpu = cpu.detach().cuda().requires_grad_()
            actual = module(gpu.softmax(-1))
            (actual * weights.cuda()).sum().backward()
            first_gradient = gpu.grad.clone()
            torch.testing.assert_close(actual.cpu(), expected, atol=2e-14, rtol=2e-14)
            torch.testing.assert_close(first_gradient.cpu(), cpu.grad, atol=2e-14, rtol=2e-14)
            gpu.grad = None
            (module(gpu.softmax(-1)) * weights.cuda()).sum().backward()
            torch.testing.assert_close(gpu.grad, first_gradient, atol=0., rtol=0.)
        finally:
            torch.use_deterministic_algorithms(deterministic)


class PathConfidenceModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1234)
        self.geometry = make_geometry(1.)
        self.config = default_config()
        self.config['model'].update(kind='path_confidence', path_confidence=dict(
            threshold=.8, stop_temperature=.1, choice_temperature=.1))
        self.model = build_model_from_config(self.config, self.geometry)
        self.values = torch.arange(14).repeat(3, 1) % 6
        self.fixations = torch.tensor([[1, 3], [2, 0], [0, 0]])
        self.lengths = torch.tensor([2, 1, 0])
        self.choices = torch.tensor([0, 4, 2])

    def output(self, model=None, fixations=None):
        return (model or self.model)(self.values, self.fixations if fixations is None else fixations, self.lengths)

    def loss(self, output):
        return self.model.loss(*output[:3], self.fixations, self.lengths, self.choices, 1.5)

    def test_shapes_padding_zero_length_and_only_active_probability_calculations(self):
        with patch.object(self.model.path_confidence, 'forward', wraps=self.model.path_confidence.forward) as call:
            output = self.output()
        self.assertEqual(call.call_args.args[0].shape, (6, 14, 6))
        self.assertEqual([tuple(x.shape) for x in output], [(3, 2, 14), (3, 3, 2), (3, 8), (3, 3, 14, 6)])
        padding = self.fixations.clone()
        padding[torch.arange(2)[None] >= self.lengths[:, None]] = 14
        for original, changed in zip(output, self.output(fixations=padding)):
            torch.testing.assert_close(original, changed, atol=0., rtol=0.)
        zero = self.model(self.values[-1:], self.fixations[-1:, :0], self.lengths[-1:])
        loss = self.model.loss(*zero[:3], self.fixations[-1:, :0], self.lengths[-1:], self.choices[-1:], 1.5)
        self.assertTrue(torch.isfinite(loss))
        for length in (1, 2):
            truncated = self.model(self.values, self.fixations[:, :length], self.lengths.clamp(max=length))
            torch.testing.assert_close(output[1][:, :length + 1], truncated[1], atol=1e-14, rtol=1e-14)

    def test_stop_and_choice_are_normalized_without_normalizing_confidence(self):
        q = torch.tensor([[.1, .2, .95, .4, .5, .1, .2, .3]], dtype=torch.float64)
        stop, choice = self.model.confidence_logits(q)
        expected = torch.sigmoid(torch.tensor((.95 - .8) / .1, dtype=torch.float64))
        torch.testing.assert_close(stop.softmax(-1)[0, 1], expected)
        joint = torch.cat((stop.softmax(-1)[:, :1], stop.softmax(-1)[:, 1:] * choice.softmax(-1)), -1)
        torch.testing.assert_close(joint.sum(-1), torch.ones(1, dtype=torch.float64))
        self.assertEqual(int(choice.argmax(-1)), 2)
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 622)
        self.assertFalse(hasattr(self.model, 'stop_head'))
        self.assertFalse(hasattr(self.model, 'choice_head'))

    def test_loss_matches_manual_stopping_time_likelihood_and_gradients(self):
        output = self.output()
        fixation, stop, choice, _ = output
        log_fix, log_stop, log_choice = [x.log_softmax(-1) for x in output[:3]]
        expected = -sum(log_fix[trial, time, self.fixations[trial, time] - 1]
                        for trial in range(3) for time in range(self.lengths[trial])) / (3 * 1.5)
        expected -= sum(log_stop[trial, time, 0]
                        for trial in range(3) for time in range(self.lengths[trial])) / 3
        expected -= sum(log_stop[trial, self.lengths[trial], 1] for trial in range(3)) / 3
        expected -= log_choice[torch.arange(3), self.choices].mean()
        expected += .01 * self.model.belief.gamma
        actual = self.loss(output)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        for name, value in self.model.named_parameters():
            self.assertIsNotNone(value.grad, name)
            self.assertTrue(torch.isfinite(value.grad).all(), name)
            self.assertGreater(float(value.grad.abs().max()), 0., name)

    def test_single_step_matches_replay_and_checkpoint_roundtrip(self):
        output = self.output()
        for trial, length in enumerate(self.lengths.tolist()):
            for time in range(length + 1):
                previous = self.fixations[trial, time - 1] if time else 0
                fixation, stop, choice = self.model.decision_logits(output[3][trial, time], previous)
                torch.testing.assert_close(stop, output[1][trial, time], atol=1e-14, rtol=1e-14)
                if time < length:
                    torch.testing.assert_close(fixation, output[0][trial, time], atol=1e-14, rtol=1e-14)
                else:
                    torch.testing.assert_close(choice, output[2][trial], atol=1e-14, rtol=1e-14)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.joblib'
            record = dict(config=self.config, schema_version=PATH_CONFIDENCE_SCHEMA,
                          state_dict={k: v.detach().numpy() for k, v in self.model.state_dict().items()})
            joblib.dump(record, path)
            loaded, _, _ = load_fitted_model(path)
            for first, second in zip(output, self.output(model=loaded)):
                torch.testing.assert_close(first, second, atol=0., rtol=0.)
            record['schema_version'] = SCHEMA
            joblib.dump(record, path)
            with self.assertRaises(ValueError):
                load_fitted_model(path)

    def test_joint_sharing_gradients_and_exact_single_condition_snapshot(self):
        config = deepcopy(self.config)
        config['model']['joint_contrast'] = dict(datasets=['condition0', 'condition1'])
        config['model']['belief']['memory_retention'] = .9
        model = build_model_from_config(config, self.geometry)
        output = model(self.values, self.fixations, self.lengths, 1)
        model.loss(*output[:3], self.fixations, self.lengths, self.choices, 1.5).backward()
        self.assertEqual(model.belief.log_gamma.shape, (2,))
        self.assertGreater(float(model.belief.log_gamma.grad[1].abs()), 0.)
        self.assertTrue(torch.isfinite(model.belief.memory_retention.grad))
        rng = torch.get_rng_state().clone()
        snapshot = condition_snapshot(model, config, self.geometry, 1)
        torch.testing.assert_close(torch.get_rng_state(), rng)
        for first, second in zip(output, self.output(model=snapshot)):
            torch.testing.assert_close(first, second, atol=0., rtol=0.)

    def test_simulation_reproducibility_replay_and_maximum(self):
        values = self.values[0].numpy() + 1
        kwargs = dict(max_fixations=3, policy='stochastic', seed=42)
        first = simulate_trial(self.model, values, self.geometry, **kwargs)
        second = simulate_trial(self.model, values, self.geometry, **kwargs)
        for name in vars(first):
            np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
        length = len(first.fixations)
        self.assertLessEqual(length, 3)
        replay = self.model.belief(self.values[:1], torch.from_numpy(first.fixations[None]), torch.tensor([length]))
        np.testing.assert_allclose(replay.detach().numpy()[0], first.beliefs, atol=1e-14)
        capped = simulate_trial(self.model, values, self.geometry, max_fixations=0)
        self.assertEqual(len(capped.fixations), 0)
        self.assertEqual(capped.stop_reason, 'max_fixations')
        with torch.no_grad():
            self.model.raw_threshold.fill_(-20.)
        stopped = simulate_trial(self.model, values, self.geometry, max_fixations=3)
        self.assertEqual(len(stopped.fixations), 0)
        self.assertTrue(stopped.stopped)

    def test_batched_simulation_reproducibility_caps_and_legal_fixations(self):
        first = simulate_batch(self.model, self.values, max_fixations=4, seed=9)
        second = simulate_batch(self.model, self.values, max_fixations=4, seed=9)
        for name in vars(first):
            np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
        active = np.arange(4)[None] < first.lengths[:, None]
        self.assertTrue(((first.fixations[active] >= 1) & (first.fixations[active] <= 14)).all())
        self.assertTrue((first.fixations[~active] == -1).all())
        self.assertTrue(((first.choices >= 0) & (first.choices < 8)).all())
        capped = simulate_batch(self.model, self.values, max_fixations=0, seed=9)
        self.assertTrue(capped.truncated.all())
        self.assertTrue((capped.lengths == 0).all())
        with torch.no_grad():
            self.model.raw_threshold.fill_(-20.)
            self.model.raw_stop_temperature.fill_(-20.)
        stopped = simulate_batch(self.model, self.values, max_fixations=4, seed=9)
        self.assertTrue((stopped.lengths == 0).all())
        self.assertFalse(stopped.truncated.any())

    def test_baseline_schema_and_configuration_stay_unchanged(self):
        baseline = build_model_from_config(default_config(), self.geometry)
        self.assertNotIsInstance(baseline, PathConfidenceModel)
        self.assertEqual(sum(p.numel() for p in baseline.parameters()), 1339)
        with self.assertRaisesRegex(ValueError, 'only fits path_confidence'):
            build_confidence(default_config(), self.geometry)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'baseline.joblib'
            joblib.dump(dict(config=default_config(), schema_version=SCHEMA,
                state_dict={k: v.detach().numpy() for k, v in baseline.state_dict().items()}), path)
            with self.assertRaisesRegex(ValueError, 'path-confidence-v1'):
                load_confidence(path)

    def test_new_run_uses_reference_splits_but_not_fitted_weights(self):
        baseline = dict(config=default_config(), split=dict(train=[1], validation=[2], test=[3]),
                        state_dict={'not_used': 'must not load these weights'})
        module = 'scripts.descriptive.bayesian_dynamic_decision.path_confidence.common'
        with patch(module + '.joblib.load', return_value=baseline):
            record = initial_record('Xixi_mask_bhv-c0.0625_dedup', True)
        self.assertEqual(record['schema_version'], PATH_CONFIDENCE_SCHEMA)
        self.assertEqual(record['split']['Xixi_mask_bhv-c0.0625_dedup'], baseline['split'])
        self.assertNotIn('state_dict', record)
        self.assertEqual(record['evaluation_stage'], 'validation_only')


if __name__ == '__main__':
    unittest.main()
