"""Revealed fixation vs masked periphery: kernels, gradients and replay."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import joblib
import numpy as np
import torch

from uncertainty.task import make_geometry
from uncertainty.bayesian_dynamic_decision.checkpoint import build_model_from_config, load_fitted_model, unified_schema
from uncertainty.bayesian_dynamic_decision.simulation import simulate_batch, simulate_trial
from scripts.descriptive.bayesian_dynamic_decision.common import default_config
from scripts.descriptive.bayesian_dynamic_decision.unified_path.common import condition_snapshot


class RevealedObservationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1234)
        self.geometry = make_geometry(1., layout='bhv')
        self.config = default_config()
        self.config['model']['belief']['memory_retention'] = .9
        self.config['model'].update(kind='unified_path', unified_path=dict(use_acceptance=False),
            joint_contrast=dict(datasets=list('abcd')),
            revealed_observation=dict(peripheral_strength=.5))
        self.config['training']['gamma_lambda'] = 0.
        self.model = build_model_from_config(self.config, self.geometry)
        self.values = torch.arange(14).repeat(3, 1) % 6
        self.fixations = torch.tensor([[1, 3, 1], [2, 0, 0], [0, 0, 0]])
        self.lengths = torch.tensor([3, 1, 0])

    def test_numpy_kernel_and_zero_periphery(self):
        belief = self.model.belief
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 631)
        self.assertEqual(belief.log_gamma.ndim, 0)
        q, k, gamma = float(belief.q_near[2]), float(belief.peripheral_strength[2]), float(belief.gamma)
        distances = self.geometry.distances[:, 1:]
        weight = k*(1-distances/self.geometry.distances.max())**gamma
        weight[np.arange(1, 15), np.arange(14)] = 1.
        near = q*np.eye(6)+(1-q)*belief.confusion.numpy()
        expected = weight[..., None, None]*near+(1-weight[..., None, None])/6
        kernels = belief.observation_kernels(2)
        np.testing.assert_allclose(kernels.detach(), expected, atol=3e-16, rtol=0)
        torch.testing.assert_close(kernels.sum(-2), torch.ones(15, 14, 6, dtype=torch.float64))
        self.assertGreater(float(kernels[1, 0, 0, 0]), float(kernels[0, 0, 0, 0]))
        with torch.no_grad():
            belief.peripheral_strength = torch.zeros(4, dtype=torch.float64)
        kernels = belief.observation_kernels(2)
        torch.testing.assert_close(kernels[~belief.revealed], torch.full_like(kernels[~belief.revealed], 1/6), atol=0., rtol=0.)
        states = belief(self.values, self.fixations, self.lengths, 2)
        torch.testing.assert_close(states[:, 0], belief.prior.expand(3, 14, 6))
        # After the first fixation only node 1 changes in the first trial.
        torch.testing.assert_close(states[0, 1, 1:], belief.prior.expand(13, 6))
        self.assertGreater(float(states[0, 1, 0, 0]), 1/6)

    def test_unit_periphery_recovers_original_kernel(self):
        config = deepcopy(self.config)
        config['model'].pop('revealed_observation')
        original = build_model_from_config(config, self.geometry)
        with torch.no_grad():
            original.belief.a_far.zero_()
            self.model.belief.peripheral_strength = torch.ones(4, dtype=torch.float64)
        for condition in range(4):
            torch.testing.assert_close(self.model.belief.observation_kernels(condition),
                                       original.belief.observation_kernels(condition), atol=0., rtol=0.)

    def test_gradients_masking_snapshot_and_simulation(self):
        output = self.model(self.values, self.fixations, self.lengths, 2)
        loss = self.model.loss(*output[:3], self.fixations, self.lengths, torch.tensor([0, 4, 2]), 2.)
        loss.backward()
        for name, parameter in self.model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        for name in ('q_near', 'peripheral_strength'):
            grad = getattr(self.model.belief.parametrizations, name).original.grad
            self.assertGreater(float(grad[2].abs()), 0.)
            torch.testing.assert_close(grad[[0, 1, 3]], torch.zeros(3, dtype=torch.float64))
        self.assertGreater(float(self.model.belief.log_gamma.grad.abs()), 0.)
        changed = self.fixations.clone()
        changed[torch.arange(3)[None] >= self.lengths[:, None]] = 14
        for a, b in zip(output, self.model(self.values, changed, self.lengths, 2)):
            torch.testing.assert_close(a, b, atol=0., rtol=0.)
        with TemporaryDirectory() as folder:
            path = Path(folder)/'model.joblib'
            joblib.dump(dict(schema_version=unified_schema(self.config), config=self.config,
                state_dict={k: v.detach().numpy() for k, v in self.model.state_dict().items()}), path)
            restored, _, _ = load_fitted_model(path)
            view = condition_snapshot(restored, self.config, self.geometry, 2)
            for a, b in zip(output, view(self.values, self.fixations, self.lengths)):
                torch.testing.assert_close(a, b, atol=0., rtol=0.)
            first = simulate_batch(view, self.values, max_fixations=4, seed=91)
            second = simulate_batch(view, self.values, max_fixations=4, seed=91)
            for key in vars(first):
                np.testing.assert_array_equal(getattr(first, key), getattr(second, key))
            trial = simulate_trial(view, self.values[0].numpy()+1, self.geometry,
                                   max_fixations=4, policy='stochastic', seed=91)
            replay = view.belief(self.values[:1], torch.tensor(trial.fixations)[None],
                                 torch.tensor([len(trial.fixations)]))
            np.testing.assert_allclose(replay[0].detach(), trial.beliefs, atol=1e-14, rtol=0)
