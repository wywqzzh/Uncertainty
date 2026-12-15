"""Condition parameters, data partitions, and normalized three-stage fits."""

import unittest
from copy import deepcopy
from unittest.mock import patch

import torch

from uncertainty.config import default_config
from uncertainty.experiments.registry import VARIANTS
from uncertainty.experiments.standard import initial_record
from uncertainty.models.factory import build_model_from_config
from uncertainty.task import make_geometry


class ChoiceObservationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.geometry = make_geometry(1.0, layout='bhv')
        self.config = default_config()
        self.config['model']['belief']['memory_retention'] = 0.99
        self.values = torch.arange(42).reshape(3, 14) % 6
        self.fixations = torch.tensor([[1, 3, 7], [2, 6, 0], [0, 0, 0]])
        self.lengths = torch.tensor([3, 2, 0])

    def model(self, variant, n=4):
        config = deepcopy(self.config)
        config['model']['joint_contrast'] = dict(datasets=[str(i) for i in range(n)])
        config['model']['observation_mode'] = 'standard'
        config['training']['gamma_lambda'] = 0.0
        if variant == 'path_entropy':
            config['model'].update(kind='path_entropy_choice', path_entropy_choice={})
        else:
            count = 3 if variant == 'depth_weights' else 14
            config['model'].update(
                kind='node_path_choice',
                node_path_choice=dict(
                    weight_scope='depth' if count == 3 else 'node',
                    value_weights=[2.5] * count,
                    entropy_weights=[1.0] * count,
                ),
            )
        config['model'][config['model']['kind']].update(normalize_values=True, stop_confirmation={})
        torch.manual_seed(1234)
        return build_model_from_config(config, self.geometry), config

    def test_condition_isolation_gradients_and_counts(self):
        for variant, count in zip(VARIANTS, (628, 632, 654)):
            model, _ = self.model(variant)
            self.assertEqual(sum(p.numel() for p in model.parameters()), count)
            model_single, _ = self.model(variant, 1)
            self.assertEqual(sum(p.numel() for p in model_single.parameters()), count - 3)
            before = model.belief.observation_kernels(1).detach().clone()
            with torch.no_grad():
                model.belief.log_gamma[0].add_(0.2)
            torch.testing.assert_close(before, model.belief.observation_kernels(1), atol=0.0, rtol=0.0)
            out = model(self.values, self.fixations, self.lengths, 0)
            loss = model.loss(*out[:3], self.fixations, self.lengths, torch.tensor([0, 7, 2]), 2.0)
            loss.backward()
            for name, param in model.named_parameters():
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)
            for param in (model.belief.log_gamma,):
                self.assertGreater(abs(float(param.grad[0])), 0.0)
                torch.testing.assert_close(
                    param.grad[1:], torch.zeros_like(param.grad[1:]), atol=0.0, rtol=0.0
                )

    def test_partition_preserves_splits_and_full_reference(self):
        names = ['ref', 'c1', 'c025', 'c0125', 'c00625']
        config = deepcopy(self.config)
        config['model']['joint_contrast'] = dict(
            datasets=names, contrasts=['reference', '1', '.25', '.125', '.0625']
        )
        record = dict(
            config=config,
            split={name: dict(train=list(range(3000)), validation=[3000], test=[3001]) for name in names},
        )
        with patch(
            'uncertainty.experiments.standard.baseline_record', side_effect=lambda *a: deepcopy(record)
        ):
            for variant in VARIANTS:
                for partition, selected in (('mask', names[1:]), ('no_mask', names[:1])):
                    actual = initial_record('xixi_bhv', partition=partition, variant=variant)
                    self.assertEqual(actual['config']['model']['joint_contrast']['datasets'], selected)
                    self.assertEqual(actual['split'], {n: record['split'][n] for n in selected})
                    self.assertFalse(actual['reference_train_subsample'])


if __name__ == '__main__':
    unittest.main()
