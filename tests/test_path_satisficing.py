"""Reward probabilities, joint decisions, gradients and causal replay."""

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
from uncertainty.bayesian_dynamic_decision import PathSatisficingModel, simulate_batch, simulate_trial
from uncertainty.bayesian_dynamic_decision.checkpoint import (
    PATH_SATISFICING_SCHEMA, build_model_from_config, load_fitted_model,
)
from scripts.descriptive.bayesian_dynamic_decision.common import default_config
from scripts.descriptive.bayesian_dynamic_decision.path_satisficing.common import (
    condition_snapshot, initial_record,
)


class PathSatisficingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1234)
        self.geometry = make_geometry(1.)
        self.config = default_config()
        self.config['model'].update(kind='path_satisficing', path_satisficing=dict(
            reward_threshold=10.5, stop_boundary=1.3862943611198906,
            stop_temperature=1., choice_temperature=1., reward_smoothing=.5))
        self.model = build_model_from_config(self.config, self.geometry)
        self.values = torch.arange(14).repeat(3, 1) % 6
        self.fixations = torch.tensor([[1, 3], [2, 0], [0, 0]])
        self.lengths = torch.tensor([2, 1, 0])
        self.choices = torch.tensor([0, 4, 2])

    def output(self, model=None, fixations=None):
        return (model or self.model)(self.values, self.fixations if fixations is None else fixations, self.lengths)

    def test_reward_pmf_matches_direct_216_value_combinations(self):
        beliefs = torch.randn(2, 14, 6, dtype=torch.float64).softmax(-1)
        pmf = self.model.path_rewards.reward_distributions(beliefs)
        combinations = torch.cartesian_prod(*[torch.arange(6)] * 3)
        kernel = F.one_hot(combinations.sum(-1), 16).double()
        for p, nodes in enumerate(self.geometry.paths - 1):
            mass = beliefs[:, nodes[0], combinations[:, 0]]
            mass = mass * beliefs[:, nodes[1], combinations[:, 1]]
            mass = mass * beliefs[:, nodes[2], combinations[:, 2]]
            torch.testing.assert_close(pmf[:, p], mass @ kernel, atol=2e-15, rtol=2e-15)
        torch.testing.assert_close(pmf.sum(-1), torch.ones(2, 8, dtype=torch.float64))

    def test_good_enough_deterministic_rewards_smoothing_and_monotonicity(self):
        beliefs = F.one_hot(torch.arange(14) % 6, 6).double()
        q, complement = self.model.acceptability(beliefs)
        rewards = (torch.arange(14) % 6 + 1)[torch.tensor(self.geometry.paths.copy()) - 1].sum(-1)
        expected = ((rewards - self.model.reward_threshold) / .5).sigmoid()
        torch.testing.assert_close(q, expected)
        torch.testing.assert_close(q + complement, torch.ones_like(q))
        with torch.no_grad():
            self.model.raw_reward_threshold.add_(.5)
        higher, _ = self.model.acceptability(beliefs)
        self.assertTrue((higher <= q).all())

    def test_max_evidence_stop_softmax_choice_and_joint_normalization(self):
        beliefs = torch.randn(4, 14, 6, dtype=torch.float64).softmax(-1)
        with torch.no_grad():
            self.model.stop_boundary.fill_(.4)
            self.model.raw_stop_temperature.copy_(torch.tensor(1.7, dtype=torch.float64).expm1().log())
            self.model.raw_choice_temperature.copy_(torch.tensor(.6, dtype=torch.float64).expm1().log())
        q, complement = self.model.acceptability(beliefs)
        evidence = q.log() - complement.log()
        expected_stop = ((evidence.max(-1).values - .4) / 1.7).sigmoid()
        expected_choice = (evidence / .6).softmax(-1)
        stop, choice = self.model.readout(beliefs)
        torch.testing.assert_close(stop[:, 0], torch.zeros(4, dtype=torch.float64))
        torch.testing.assert_close(stop.softmax(-1)[:, 1], expected_stop, atol=2e-15, rtol=2e-15)
        torch.testing.assert_close(choice.softmax(-1), expected_choice, atol=2e-15, rtol=2e-15)
        joint = stop.softmax(-1)[:, 1:] * choice.softmax(-1)
        torch.testing.assert_close(joint, expected_stop[:, None] * expected_choice, atol=2e-15, rtol=2e-15)
        torch.testing.assert_close(joint.sum(-1) + stop.softmax(-1)[:, 0], torch.ones(4, dtype=torch.float64))

    def test_stop_and_choice_do_not_read_previous_position(self):
        beliefs = torch.randn(1, 14, 6, dtype=torch.float64).softmax(-1).expand(15, -1, -1)
        _, stop, choice = self.model.decision_logits(beliefs, torch.arange(15))
        torch.testing.assert_close(stop, stop[:1].expand_as(stop), atol=2e-15, rtol=2e-15)
        torch.testing.assert_close(choice, choice[:1].expand_as(choice), atol=2e-15, rtol=2e-15)

    def test_one_strong_path_is_not_diluted_by_other_paths(self):
        values = torch.zeros(14, dtype=torch.long)
        values[torch.tensor(self.geometry.paths[0].copy()) - 1] = 5
        beliefs = F.one_hot(values, 6).double()
        with torch.no_grad():
            self.model.stop_boundary.fill_(10.)
        stop, choice = self.model.readout(beliefs)
        torch.testing.assert_close(self.model.path_evidence(beliefs).max(), torch.tensor(15., dtype=torch.float64))
        self.assertGreater(float(stop.softmax(-1)[1]), .99)
        self.assertEqual(int(choice.argmax()), 0)

    def test_log_odds_remain_finite_for_certain_extreme_rewards(self):
        for value in (0, 5):
            beliefs = F.one_hot(torch.full((14,), value), 6).double()
            with torch.no_grad():
                self.model.raw_reward_threshold.fill_(-100. if value == 5 else 100.)
            evidence = self.model.path_evidence(beliefs)
            stop, choice = self.model.readout(beliefs)
            self.assertTrue(torch.isfinite(evidence).all())
            self.assertTrue(torch.isfinite(stop).all())
            self.assertTrue(torch.isfinite(choice).all())

    def test_stop_gradient_targets_max_path_and_choice_updates_all_paths(self):
        evidence = torch.arange(8, dtype=torch.float64, requires_grad=True)
        with patch.object(self.model, 'acceptability', return_value=(evidence.sigmoid(), (-evidence).sigmoid())):
            stop, choice = self.model.readout(torch.empty(14, 6))
        stop[1].backward(retain_graph=True)
        torch.testing.assert_close(evidence.grad[:7], torch.zeros(7, dtype=torch.float64))
        self.assertGreater(float(evidence.grad[7]), 0.)
        evidence.grad.zero_()
        F.cross_entropy(choice[None], torch.tensor([0])).backward()
        self.assertTrue((evidence.grad.abs() > 0).all())

    def test_shapes_padding_zero_length_and_single_state_replay(self):
        output = self.output()
        self.assertEqual([tuple(x.shape) for x in output], [(3, 2, 14), (3, 3, 2), (3, 8), (3, 3, 14, 6)])
        padding = self.fixations.clone()
        padding[torch.arange(2)[None] >= self.lengths[:, None]] = 14
        for original, changed in zip(output, self.output(fixations=padding)):
            torch.testing.assert_close(original, changed, atol=0., rtol=0.)
        zero = self.model(self.values[-1:], self.fixations[-1:, :0], self.lengths[-1:])
        loss = self.model.loss(*zero[:3], self.fixations[-1:, :0], self.lengths[-1:], self.choices[-1:], 1.5)
        self.assertTrue(torch.isfinite(loss))
        for trial, length in enumerate(self.lengths.tolist()):
            for time in range(length + 1):
                previous = self.fixations[trial, time - 1] if time else 0
                fixation, stop, choice = self.model.decision_logits(output[3][trial, time], previous)
                torch.testing.assert_close(stop, output[1][trial, time], atol=2e-14, rtol=2e-14)
                if time < length:
                    torch.testing.assert_close(fixation, output[0][trial, time], atol=2e-14, rtol=2e-14)
                else:
                    torch.testing.assert_close(choice, output[2][trial], atol=2e-14, rtol=2e-14)

    def test_loss_matches_joint_likelihood_and_all_parameters_have_gradients(self):
        output = self.output()
        log_fix, log_stop, log_choice = [x.log_softmax(-1) for x in output[:3]]
        expected = -sum(log_fix[i, t, self.fixations[i, t] - 1]
                        for i in range(3) for t in range(self.lengths[i])) / (3 * 1.5)
        expected -= sum(log_stop[i, t, 0] for i in range(3) for t in range(self.lengths[i])) / 3
        expected -= sum(log_stop[i, self.lengths[i], 1] + log_choice[i, self.choices[i]]
                        for i in range(3)) / 3
        expected += self.model.observation_penalty()
        loss = self.model.loss(*output[:3], self.fixations, self.lengths, self.choices, 1.5)
        torch.testing.assert_close(loss, expected)
        loss.backward()
        for name, parameter in self.model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(float(parameter.grad.abs().max()), 0., name)
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 623)

    def test_gradcheck_through_reward_distribution_and_max_readout(self):
        logits = torch.randn(1, 14, 6, dtype=torch.float64, requires_grad=True)
        function = lambda x: self.model.readout(x.softmax(-1))
        self.assertTrue(torch.autograd.gradcheck(function, (logits,), fast_mode=True))

    def test_joint_snapshot_and_checkpoint_roundtrip(self):
        config = deepcopy(self.config)
        config['model']['joint_contrast'] = dict(datasets=['a', 'b'])
        config['model']['belief']['memory_retention'] = .9
        model = build_model_from_config(config, self.geometry)
        output = model(self.values, self.fixations, self.lengths, 1)
        objective = model.loss(*output[:3], self.fixations, self.lengths, self.choices, 1.5)
        (objective - model.observation_penalty()).backward()
        self.assertGreater(float(model.belief.log_gamma.grad[1].abs()), 0.)
        self.assertEqual(float(model.belief.log_gamma.grad[0]), 0.)
        self.assertTrue(torch.isfinite(model.belief.memory_retention.grad))
        snapshot = condition_snapshot(model, config, self.geometry, 1)
        for first, second in zip(output, snapshot(self.values, self.fixations, self.lengths)):
            torch.testing.assert_close(first, second, atol=0., rtol=0.)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.joblib'
            record = dict(config=config, schema_version=PATH_SATISFICING_SCHEMA,
                state_dict={k: v.detach().numpy() for k, v in model.state_dict().items()})
            joblib.dump(record, path)
            loaded, _, _ = load_fitted_model(path)
            for first, second in zip(output, loaded(self.values, self.fixations, self.lengths, 1)):
                torch.testing.assert_close(first, second, atol=0., rtol=0.)
            record['schema_version'] = 'bayesian-dynamic-decision-path-satisficing-v1'
            joblib.dump(record, path)
            with self.assertRaisesRegex(ValueError, PATH_SATISFICING_SCHEMA):
                load_fitted_model(path)

    def test_simulation_seed_caps_and_belief_replay(self):
        first = simulate_batch(self.model, self.values, max_fixations=4, seed=9)
        second = simulate_batch(self.model, self.values, max_fixations=4, seed=9)
        for name in vars(first):
            np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
        capped = simulate_batch(self.model, self.values, max_fixations=0, seed=9)
        self.assertTrue(capped.truncated.all())
        result = simulate_trial(self.model, (self.values[0] + 1).numpy(), self.geometry,
                                policy='stochastic', max_fixations=4, seed=9)
        sequence = torch.tensor(result.fixations)[None]
        lengths = torch.tensor([len(result.fixations)])
        beliefs = self.model.belief(self.values[:1], sequence, lengths)
        np.testing.assert_allclose(result.beliefs, beliefs[0].detach().numpy(), atol=1e-14, rtol=1e-14)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_probabilities_gradients_and_determinism(self):
        deterministic = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            gpu = deepcopy(self.model).cuda()
            cpu_output = self.output()
            gpu_output = gpu(self.values.cuda(), self.fixations.cuda(), self.lengths.cuda())
            for cpu, cuda in zip(cpu_output, gpu_output):
                torch.testing.assert_close(cpu, cuda.cpu(), atol=2e-13, rtol=2e-13)
            loss = gpu.loss(*gpu_output[:3], self.fixations.cuda(), self.lengths.cuda(), self.choices.cuda(), 1.5)
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in gpu.parameters()))
        finally:
            torch.use_deterministic_algorithms(deterministic)

    def test_fresh_fit_uses_only_baseline_config_and_splits(self):
        baseline = dict(config=default_config(), split=dict(train=[1], validation=[2], test=[3]))
        module = 'scripts.descriptive.bayesian_dynamic_decision.path_confidence.common'
        with patch(module + '.joblib.load', return_value=baseline):
            record = initial_record('xixi_bhv', True)
        self.assertEqual(record['schema_version'], PATH_SATISFICING_SCHEMA)
        self.assertEqual(record['config']['model']['kind'], 'path_satisficing')
        self.assertNotIn('state_dict', record)
        self.assertEqual(record['evaluation_stage'], 'validation_only')


if __name__ == '__main__':
    unittest.main()
