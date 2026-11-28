"""Original distance kernel with the three normalized confirmation readouts."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import torch

from uncertainty.task import make_geometry
from uncertainty.bayesian_dynamic_decision.checkpoint import (
    STANDARD_CHOICE_CONFIRMATION_SCHEMA,
    build_model_from_config, choice_observation_schema, load_fitted_model,
)
from uncertainty.bayesian_dynamic_decision.simulation import simulate_batch
from scripts.descriptive.bayesian_dynamic_decision.common import default_config
from scripts.descriptive.bayesian_dynamic_decision.unified_path.choice_observation import (
    initial_record, VARIANTS, MASK_PARTITIONS, experiment_jobs,
)
from scripts.descriptive.bayesian_dynamic_decision.unified_path.plot_choice_parameters import observation_accuracy


class StandardChoiceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.geometry = make_geometry(1., layout='bhv')
        self.values = torch.arange(42).reshape(3, 14) % 6
        self.fixations = torch.tensor([[1, 3, 7], [2, 6, 0], [0, 0, 0]])
        self.lengths = torch.tensor([3, 2, 0])

    def config(self, variant, conditions=4):
        config = default_config()
        config['model']['belief']['memory_retention'] = .99
        config['model']['joint_contrast'] = dict(datasets=[str(i) for i in range(conditions)])
        config['model']['observation_mode'] = 'standard'
        config['training']['gamma_lambda'] = 0.
        kind = 'path_entropy_choice' if variant == 'path_entropy' else 'node_path_choice'
        options = dict(normalize_values=True, stop_confirmation={})
        if variant != 'path_entropy':
            n = 3 if variant == 'depth_weights' else 14
            options.update(weight_scope='depth' if n == 3 else 'node',
                           value_weights=[2.5]*n, entropy_weights=[1.]*n)
        config['model'].update(kind=kind, **{kind: options})
        return config

    def test_numpy_kernel_shared_parameters_and_plot_equation(self):
        config = self.config('path_entropy')
        model = build_model_from_config(config, self.geometry)
        belief = model.belief
        self.assertFalse(hasattr(belief, 'peripheral_strength'))
        self.assertEqual(belief.q_near.numel(), 1)
        self.assertEqual(belief.a_far.numel(), 1)
        self.assertEqual(belief.log_gamma.numel(), 4)
        with torch.no_grad():
            belief.a_far.fill_(.13)
            belief.log_gamma.copy_(torch.tensor([1., 2., 3., 4.]).log())
        q = float(belief.q_near)
        near = q*np.eye(6)+(1-q)*np.asarray(config['model']['belief']['confusion'])
        distance = self.geometry.distances[:, 1:]
        maximum = self.geometry.distances.max()
        for c in range(4):
            weight = .13+.87*(1-distance/maximum)**float(belief.gamma[c])
            expected = weight[..., None, None]*near+(1-weight[..., None, None])/6
            kernel = belief.observation_kernels(c).detach().numpy()
            np.testing.assert_allclose(kernel, expected, atol=1e-14, rtol=0.)
            np.testing.assert_allclose(kernel.sum(-2), 1., atol=1e-14, rtol=0.)
            plotted = observation_accuracy(distance, maximum, model.parameters_summary(), c)
            np.testing.assert_allclose(kernel.diagonal(axis1=-2, axis2=-1),
                                       np.repeat(plotted[..., None], 6, axis=-1), atol=1e-14, rtol=0.)

    def test_condition_observation_matches_shared_initialization_and_independent_gradients(self):
        for variant, count in zip(VARIANTS, (637, 641, 663)):
            config = self.config(variant, 5)
            torch.manual_seed(1234)
            shared = build_model_from_config(config, self.geometry)
            config['model']['joint_contrast']['condition_observation'] = True
            torch.manual_seed(1234)
            model = build_model_from_config(config, self.geometry)
            self.assertEqual(sum(p.numel() for p in model.parameters()), count)
            self.assertEqual(model.belief.q_near.shape, (5,))
            self.assertEqual(model.belief.a_far.shape, (5,))
            for c in (0, 2, 4):
                for a, b in zip(shared(self.values, self.fixations, self.lengths, c),
                                model(self.values, self.fixations, self.lengths, c)):
                    torch.testing.assert_close(a, b, atol=0., rtol=0.)
            out = model(self.values, self.fixations, self.lengths, 2)
            loss = model.loss(*out[:3], self.fixations, self.lengths, torch.tensor([0, 7, 2]), 2.)
            loss.backward()
            for parameter in (model.belief.parametrizations.q_near.original,
                              model.belief.a_far, model.belief.log_gamma):
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(abs(float(parameter.grad[2])), 0.)
                torch.testing.assert_close(parameter.grad[[0, 1, 3, 4]], torch.zeros(4, dtype=torch.float64), atol=0., rtol=0.)
            before = model.belief.observation_kernels(1).detach().clone()
            with torch.no_grad():
                model.belief.parametrizations.q_near.original[2].add_(.5)
                model.belief.a_far[2].add_(.2)
            torch.testing.assert_close(before, model.belief.observation_kernels(1), atol=0., rtol=0.)

    def test_condition_observation_kernel_and_checkpoint(self):
        for variant in VARIANTS:
            config = self.config(variant)
            config['model']['joint_contrast']['condition_observation'] = True
            model = build_model_from_config(config, self.geometry)
            with torch.no_grad():
                model.belief.q_near = torch.tensor([.5, .6, .8, .95], dtype=torch.float64)
                model.belief.a_far.copy_(torch.tensor([.1, .2, .3, .4], dtype=torch.float64))
            for c in range(4):
                q = float(model.belief.q_near[c]); a = float(model.belief.a_far[c])
                weight = a+(1-a)*(1-self.geometry.distances[:, 1:]/self.geometry.distances.max())**float(model.belief.gamma[c])
                near = q*np.eye(6)+(1-q)*np.asarray(config['model']['belief']['confusion'])
                kernel = model.belief.observation_kernels(c).detach().numpy()
                np.testing.assert_allclose(kernel, weight[..., None, None]*near+(1-weight[..., None, None])/6, atol=1e-14, rtol=0.)
                np.testing.assert_allclose(kernel.sum(-2), 1., atol=1e-14, rtol=0.)
                plotted = observation_accuracy(self.geometry.distances[:, 1:], self.geometry.distances.max(), model.parameters_summary(), c)
                np.testing.assert_allclose(kernel.diagonal(axis1=-2, axis2=-1), np.repeat(plotted[..., None], 6, axis=-1), atol=1e-14, rtol=0.)
            with TemporaryDirectory() as directory:
                path = Path(directory)/'fit.joblib'
                record = dict(config=config, schema_version=choice_observation_schema(config),
                              state_dict={k: v.detach().numpy() for k, v in model.state_dict().items()})
                self.assertNotEqual(record['schema_version'], STANDARD_CHOICE_CONFIRMATION_SCHEMA)
                joblib.dump(record, path)
                restored, _, _ = load_fitted_model(path)
                for a, b in zip(model(self.values, self.fixations, self.lengths, 2), restored(self.values, self.fixations, self.lengths, 2)):
                    torch.testing.assert_close(a, b, atol=0., rtol=0.)
                a = simulate_batch(model, self.values, max_fixations=4, condition=2, seed=1234)
                b = simulate_batch(restored, self.values, max_fixations=4, condition=2, seed=1234)
                for key in ('fixations', 'lengths', 'choices', 'truncated'):
                    np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
                replay = restored(self.values, torch.as_tensor(a.fixations), torch.as_tensor(a.lengths), 2)
                for t in range(replay[3].shape[1]):
                    keep = torch.as_tensor(a.lengths) >= t
                    previous = torch.zeros(3, dtype=torch.long) if t == 0 else torch.as_tensor(a.fixations[:, t-1])
                    single = restored.decision_logits(replay[3][:, t], previous.masked_fill(~keep, 0))
                    torch.testing.assert_close(single[1][keep], replay[1][:, t][keep], atol=1e-13, rtol=0.)

    def test_condition_gradients_shapes_and_parameter_counts(self):
        for variant, count in zip(VARIANTS, (628, 632, 654)):
            config = self.config(variant)
            model = build_model_from_config(config, self.geometry)
            self.assertEqual(sum(p.numel() for p in model.parameters()), count)
            single = build_model_from_config(self.config(variant, 1), self.geometry)
            self.assertEqual(sum(p.numel() for p in single.parameters()), count-3)
            out = model(self.values, self.fixations, self.lengths, 2)
            self.assertEqual(out[0].shape, (3, 3, 14))
            self.assertEqual(out[1].shape, (3, 4, 2))
            self.assertEqual(out[2].shape, (3, 8))
            loss = model.loss(*out[:3], self.fixations, self.lengths, torch.tensor([0, 7, 2]), 2.)
            loss.backward()
            for name, parameter in model.named_parameters():
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(abs(float(model.belief.log_gamma.grad[2])), 0.)
            torch.testing.assert_close(model.belief.log_gamma.grad[[0, 1, 3]], torch.zeros(3, dtype=torch.float64), atol=0., rtol=0.)
            kernel = model.belief.observation_kernels(1).detach().clone()
            with torch.no_grad():
                model.belief.log_gamma[0].add_(.4)
            torch.testing.assert_close(kernel, model.belief.observation_kernels(1), atol=0., rtol=0.)
            self.assertEqual(float(model.observation_penalty()), 0.)

    def test_checkpoint_padding_and_simulation(self):
        for variant in VARIANTS:
            config = self.config(variant)
            torch.manual_seed(1234)
            model = build_model_from_config(config, self.geometry)
            out = model(self.values, self.fixations, self.lengths, 2)
            active = torch.arange(3)[None] < self.lengths[:, None]
            padded = model(self.values, self.fixations.masked_fill(~active, 14), self.lengths, 2)
            for a, b in zip(out, padded):
                torch.testing.assert_close(a, b, atol=0., rtol=0.)
            a = simulate_batch(model, self.values, max_fixations=4, condition=2, seed=1234)
            b = simulate_batch(model, self.values, max_fixations=4, condition=2, seed=1234)
            for key in ('fixations', 'lengths', 'choices', 'truncated'):
                np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
            sequence = model(self.values, torch.as_tensor(a.fixations), torch.as_tensor(a.lengths), 2)
            for t in range(sequence[3].shape[1]):
                keep = torch.as_tensor(a.lengths) >= t
                previous = torch.zeros(3, dtype=torch.long) if t == 0 else torch.as_tensor(a.fixations[:, t-1])
                single = model.decision_logits(sequence[3][:, t], previous.masked_fill(~keep, 0))
                torch.testing.assert_close(single[1][keep], sequence[1][:, t][keep], atol=1e-13, rtol=0.)
            with TemporaryDirectory() as directory:
                path = Path(directory)/'fit.joblib'
                record = dict(config=config, schema_version=choice_observation_schema(config),
                              state_dict={k: v.detach().numpy() for k, v in model.state_dict().items()})
                self.assertEqual(record['schema_version'], STANDARD_CHOICE_CONFIRMATION_SCHEMA)
                joblib.dump(record, path)
                restored, _, _ = load_fitted_model(path)
                for a, b in zip(out, restored(self.values, self.fixations, self.lengths, 2)):
                    torch.testing.assert_close(a, b, atol=0., rtol=0.)
                record['schema_version'] = 'unsupported-schema'
                joblib.dump(record, path)
                with self.assertRaisesRegex(ValueError, 'Expected'):
                    load_fitted_model(path)

    def test_fresh_records_use_standard_kernel_and_preserve_splits(self):
        config = default_config()
        config['model']['belief']['memory_retention'] = .99
        names = ['ref', 'c1', 'c025', 'c0125', 'c00625']
        config['model']['joint_contrast'] = dict(datasets=names, contrasts=['reference', '1', '.25', '.125', '.0625'])
        source = dict(config=config, split={n: dict(train=[0, 1], validation=[2], test=[3]) for n in names})
        with patch('scripts.descriptive.bayesian_dynamic_decision.unified_path.choice_observation.baseline_record', side_effect=lambda *a: deepcopy(source)):
            for variant in VARIANTS:
                for partition in ('mask', 'no_mask', 'all', *MASK_PARTITIONS):
                    standard = initial_record('xixi_bhv', partition=partition, variant=variant)
                    selected = ([names[MASK_PARTITIONS.index(partition)+1]] if partition in MASK_PARTITIONS
                                else names if partition == 'all' else names[1:] if partition == 'mask' else names[:1])
                    self.assertEqual(standard['split'], {n: source['split'][n] for n in selected})
                    self.assertEqual(standard['config']['model']['observation_mode'], 'standard')
                    self.assertEqual(standard['schema_version'], STANDARD_CHOICE_CONFIRMATION_SCHEMA)
                    model = build_model_from_config(standard['config'], self.geometry)
                    expected = {'path_entropy': 624, 'depth_weights': 628, 'node_weights': 650}[variant] + len(selected)
                    self.assertEqual(sum(p.numel() for p in model.parameters()), expected)
                    self.assertEqual(model.belief.gamma.numel(), len(selected))
        for mode in ('peripheral', None):
            invalid = self.config('path_entropy')
            invalid['model']['observation_mode'] = mode
            with self.assertRaisesRegex(ValueError, 'Only the standard observation kernel'):
                build_model_from_config(invalid, self.geometry)

    def test_individual_scheduler_only_requested_monkey_and_mask_conditions(self):
        jobs = experiment_jobs('xixi', 'individual')
        self.assertEqual(len(jobs), 12)
        self.assertEqual(len(set(jobs)), 12)
        self.assertEqual(jobs, [('xixi', p, v) for p in MASK_PARTITIONS for v in VARIANTS])
        self.assertEqual(experiment_jobs('xixi', 'all'), [('xixi', 'all', v) for v in VARIANTS])


if __name__ == '__main__':
    unittest.main()
