"""Small interpretable STOP: exact formula, gradients and causal simulation."""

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

from uncertainty.task import make_geometry
from uncertainty.bayesian_dynamic_decision import simulate_batch, simulate_trial
from uncertainty.bayesian_dynamic_decision.checkpoint import (
    ACCEPTANCE_CHOICE_SCHEMA,
    build_model_from_config, load_fitted_model,
)
from scripts.descriptive.bayesian_dynamic_decision.common import default_config
from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.common import condition_snapshot, initial_record


class AcceptanceGainTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1234)
        self.geometry = make_geometry(1.)
        self.config = default_config()
        self.config['model'].update(kind='acceptance_gain', acceptance_gain={})
        self.model = build_model_from_config(self.config, self.geometry)
        self.values = torch.arange(14).repeat(3, 1) % 6
        self.fixations = torch.tensor([[1, 3], [2, 0], [0, 0]])
        self.lengths = torch.tensor([2, 1, 0])
        self.choices = torch.tensor([0, 4, 2])

    def test_stop_formula_and_joint_probabilities(self):
        belief = torch.randn(3, 14, 6, dtype=torch.float64).softmax(-1)
        fixation, stop, choice = self.model.decision_logits(belief, torch.tensor([0, 1, 2]))
        values = self.model.decision_values(belief, fixation)
        expected = (self.model.stop_bias + self.model.acceptance_weight*values['path_evidence'].amax(-1)
                    - self.model.gain_weight*values['exploration_gain'])
        expected += self.model.confirmation_weight*(self.model.confirmation(belief)-.5)
        torch.testing.assert_close(stop[:, 1], expected, atol=0., rtol=0.)
        rewards = values['reward_distribution']
        expected_choice = (rewards @ self.model.reward_levels
                           - self.model.choice_weight*self.model.path_entropy(rewards))/self.model.choice_temperature
        torch.testing.assert_close(choice, expected_choice)
        h = stop.softmax(-1)[:, 1]
        torch.testing.assert_close((h[:, None]*choice.softmax(-1)).sum(-1)+1.-h, torch.ones_like(h))
        names = dict(self.model.named_parameters())
        self.assertEqual(set(dict(self.model.named_parameters(recurse=False))),
                         {'raw_reward_threshold', 'stop_bias', 'log_acceptance_weight',
                          'log_gain_weight', 'raw_choice_temperature', 'raw_reward_smoothing', 'log_confirmation_weight', 'raw_choice_weight'})
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 627)

    def test_acceptance_and_gain_have_opposite_partial_effects(self):
        belief = torch.zeros(1, 14, 6, dtype=torch.float64)
        policy = torch.zeros(1, 14, dtype=torch.float64)
        def score(evidence, gain):
            values = dict(path_evidence=torch.full((1, 8), evidence, dtype=torch.float64),
                          exploration_gain=torch.tensor([gain], dtype=torch.float64),
                          reward_distribution=torch.full((1,8,16),1/16,dtype=torch.float64))
            with patch.object(self.model, 'decision_values', return_value=values):
                return self.model.readout(belief, policy)[0][0, 1].item()
        self.assertGreater(score(2., .1), score(1., .1))
        self.assertLess(score(1., .2), score(1., .1))

    def test_path_rewards_match_216_value_combinations(self):
        beliefs = torch.randn(2, 3, 14, 6, dtype=torch.float64).softmax(-1)
        own = beliefs[..., self.model.path_rewards.path_nodes, :]
        i, j, k = torch.meshgrid(torch.arange(6), torch.arange(6), torch.arange(6), indexing='ij')
        mass = own[..., 0, i]*own[..., 1, j]*own[..., 2, k]
        expected = mass.flatten(-3) @ F.one_hot((i+j+k).flatten(), 16).double()
        actual = self.model.path_rewards.reward_distributions(beliefs)
        torch.testing.assert_close(actual, expected, atol=2e-15, rtol=2e-14)
        torch.testing.assert_close(actual.sum(-1), torch.ones(2, 3, 8, dtype=torch.float64))

    def test_padding_zero_fixations_and_stepwise_replay(self):
        output = self.model(self.values, self.fixations, self.lengths)
        self.assertEqual([tuple(x.shape) for x in output], [(3, 2, 14), (3, 3, 2), (3, 8), (3, 3, 14, 6)])
        changed = self.fixations.clone()
        changed[torch.arange(2)[None] >= self.lengths[:, None]] = 14
        for before, after in zip(output, self.model(self.values, changed, self.lengths)):
            torch.testing.assert_close(before, after, atol=0., rtol=0.)
        for trial, length in enumerate(self.lengths.tolist()):
            for time in range(length+1):
                previous = self.fixations[trial, time-1] if time else 0
                _, stop, choice = self.model.decision_logits(output[3][trial, time], previous)
                torch.testing.assert_close(stop, output[1][trial, time], atol=3e-13, rtol=3e-13)
                if time == length:
                    torch.testing.assert_close(choice, output[2][trial], atol=3e-13, rtol=3e-13)
        empty = self.model(self.values[-1:], self.fixations[-1:, :0], self.lengths[-1:])
        loss = self.model.loss(*empty[:3], self.fixations[-1:, :0], self.lengths[-1:], self.choices[-1:], 1.5)
        self.assertTrue(torch.isfinite(loss))

    def test_full_stopping_time_loss_and_joint_gradients(self):
        output = self.model(self.values, self.fixations, self.lengths)
        fix, stop, choice = [x.log_softmax(-1) for x in output[:3]]
        expected = -sum(fix[i, t, self.fixations[i, t]-1] for i in range(3) for t in range(self.lengths[i])) / 4.5
        expected -= sum(stop[i, t, 0] for i in range(3) for t in range(self.lengths[i])) / 3
        expected -= sum(stop[i, self.lengths[i], 1]+choice[i, self.choices[i]] for i in range(3)) / 3
        expected += self.model.observation_penalty()
        loss = self.model.loss(*output[:3], self.fixations, self.lengths, self.choices, 1.5)
        torch.testing.assert_close(loss, expected)
        loss.backward()
        for name, parameter in self.model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(parameter.grad.abs().max().item(), 0., name)

    def test_gradcheck(self):
        belief = torch.randn(1, 14, 6, dtype=torch.float64, requires_grad=True)
        policy = torch.randn(1, 14, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda b, f: self.model.readout(b.softmax(-1), f),
                                                (belief, policy), fast_mode=True))

    def test_joint_condition_snapshot_and_schema_roundtrip(self):
        config = deepcopy(self.config)
        config['model']['joint_contrast'] = dict(datasets=['a', 'b'])
        config['model']['belief']['memory_retention'] = .9
        model = build_model_from_config(config, self.geometry)
        output = model(self.values, self.fixations, self.lengths, 1)
        snapshot = condition_snapshot(model, config, self.geometry, 1)
        for first, second in zip(output, snapshot(self.values, self.fixations, self.lengths)):
            torch.testing.assert_close(first, second, atol=0., rtol=0.)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'model.joblib'
            record = dict(config=config, schema_version=ACCEPTANCE_CHOICE_SCHEMA,
                          state_dict={k: v.detach().numpy() for k, v in model.state_dict().items()})
            joblib.dump(record, path)
            loaded, _, _ = load_fitted_model(path)
            for first, second in zip(output, loaded(self.values, self.fixations, self.lengths, 1)):
                torch.testing.assert_close(first, second, atol=0., rtol=0.)
            record['schema_version'] = 'unsupported-schema'
            joblib.dump(record, path)
            with self.assertRaisesRegex(ValueError, ACCEPTANCE_CHOICE_SCHEMA):
                load_fitted_model(path)

    def test_simulation_seed_cap_and_replay(self):
        first = simulate_batch(self.model, self.values, max_fixations=4, seed=9)
        second = simulate_batch(self.model, self.values, max_fixations=4, seed=9)
        for name in vars(first):
            np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
        result = simulate_trial(self.model, (self.values[0]+1).numpy(), self.geometry,
                                policy='stochastic', max_fixations=4, seed=9)
        sequence = torch.tensor(result.fixations, dtype=torch.long)[None]
        replay = self.model.belief(self.values[:1], sequence, torch.tensor([len(result.fixations)]))
        np.testing.assert_allclose(result.beliefs, replay[0].detach().numpy(), atol=1e-14, rtol=1e-14)
        capped = simulate_batch(self.model, self.values, max_fixations=0, seed=9)
        self.assertTrue((capped.lengths == 0).all())

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_gradient_and_determinism(self):
        before = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            model = deepcopy(self.model).cuda()
            cpu = self.model(self.values, self.fixations, self.lengths)
            gpu = model(self.values.cuda(), self.fixations.cuda(), self.lengths.cuda())
            for first, second in zip(cpu, gpu):
                torch.testing.assert_close(first, second.cpu(), atol=2e-12, rtol=2e-12)
            model.loss(*gpu[:3], self.fixations.cuda(), self.lengths.cuda(), self.choices.cuda(), 1.5).backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        finally:
            torch.use_deterministic_algorithms(before)

    def test_initial_record_is_fresh_and_does_not_copy_parameters(self):
        baseline = dict(config=default_config(), split=dict(train=[1], validation=[2], test=[3]))
        module = 'scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.common'
        with patch(module+'.joblib.load', return_value=baseline):
            record = initial_record('xixi_bhv', True)
        self.assertEqual(record['schema_version'], ACCEPTANCE_CHOICE_SCHEMA)
        self.assertNotIn('state_dict', record)
        self.assertEqual(record['evaluation_stage'], 'validation_only')


    def direct_gains(self, model, beliefs):
        current = model.acceptability(beliefs)[0].amax(-1)
        retention = getattr(model.belief, 'memory_retention', 1.)
        before = retention * beliefs + (1. - retention) * model.belief.prior
        kernel = model.belief.foveal_kernel()
        gains = []
        for node in range(14):
            after = []
            for observed in range(6):
                mass = before[:, node] * kernel[observed]
                probability = mass.sum(-1)
                posterior = before.clone()
                posterior[:, node] = mass / probability[:, None]
                after.append(probability * model.acceptability(posterior)[0].amax(-1))
            gains.append(torch.stack(after).sum(0) - current)
        return torch.stack(gains, -1)

    def test_optimized_gains_match_84_explicit_bayesian_updates(self):
        beliefs = torch.randn(2, 14, 6, dtype=torch.float64).softmax(-1)
        gains = self.model.node_gains(beliefs)
        torch.testing.assert_close(gains, self.direct_gains(self.model, beliefs), atol=3e-15, rtol=3e-14)
        self.assertGreaterEqual(float(gains.min()), -2e-15)

    def test_forgetting_is_applied_before_planning_and_compared_with_current_value(self):
        config = deepcopy(self.config)
        config['model']['belief']['memory_retention'] = .7
        model = build_model_from_config(config, self.geometry)
        beliefs = torch.randn(2, 14, 6, dtype=torch.float64).softmax(-1)
        torch.testing.assert_close(model.node_gains(beliefs), self.direct_gains(model, beliefs), atol=3e-15, rtol=3e-14)
        with torch.no_grad():
            model.belief.memory_retention.fill_(1.)
        torch.testing.assert_close(model.node_gains(beliefs), self.model.node_gains(beliefs), atol=2e-15, rtol=2e-14)

    def test_no_information_or_fully_known_rewards_give_zero_information_gain(self):
        beliefs = torch.randn(2, 14, 6, dtype=torch.float64).softmax(-1)
        with patch.object(self.model.belief, 'foveal_kernel', return_value=torch.full((6, 6), 1/6, dtype=torch.float64)):
            torch.testing.assert_close(self.model.node_gains(beliefs), torch.zeros(2, 14, dtype=torch.float64), atol=2e-15, rtol=0.)
        for value in (0, 5):
            known = F.one_hot(torch.full((2, 14), value), 6).double()
            _, stop, _ = self.model.decision_logits(known, 0)
            torch.testing.assert_close(self.model.node_gains(known), torch.zeros(2, 14, dtype=torch.float64), atol=2e-15, rtol=0.)
            self.assertTrue(torch.isfinite(stop).all())
            with patch.object(self.model.belief, 'foveal_kernel', return_value=torch.eye(6, dtype=torch.float64)):
                torch.testing.assert_close(self.model.node_gains(known), torch.zeros(2, 14, dtype=torch.float64),
                                           atol=2e-15, rtol=0.)

    def test_stop_gradients_reach_fixation_policy_and_belief(self):
        beliefs = torch.randn(2, 14, 6, dtype=torch.float64).softmax(-1).requires_grad_()
        _, stop, _ = self.model.decision_logits(beliefs, torch.tensor([1, 2]))
        stop[:, 1].sum().backward()
        self.assertGreater(float(self.model.fixation_head.weight.grad.abs().max()), 0.)
        self.assertTrue(torch.isfinite(beliefs.grad).all())
        self.assertGreater(float(beliefs.grad.abs().max()), 0.)

    def test_confirmation_uses_minimum_not_average_entropy(self):
        beliefs = torch.full((2, 14, 6), 1/6, dtype=torch.float64)
        beliefs[1, 7] = F.one_hot(torch.tensor(4), 6).double()
        torch.testing.assert_close(self.model.confirmation(beliefs),
            torch.tensor([0., 1.], dtype=torch.float64), atol=1e-15, rtol=0.)


if __name__ == '__main__':
    unittest.main()
