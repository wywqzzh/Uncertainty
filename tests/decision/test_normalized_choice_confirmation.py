"""Reward-unit invariance, normalized features and three-stage replay."""

import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import joblib
import numpy as np
import torch

from uncertainty.config import default_config
from uncertainty.experiments.registry import VARIANTS
from uncertainty.experiments.standard import initial_record
from uncertainty.models.factory import STANDARD_CHOICE_CONFIRMATION_SCHEMA, build_model_from_config
from uncertainty.simulation.bayesian import simulate_batch
from uncertainty.task import make_geometry
from uncertainty.training.checkpoint import load_fitted_model


class NormalizedChoiceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.geometry = make_geometry(1.0, layout='bhv')
        self.values = torch.arange(42).reshape(3, 14) % 6
        self.fixations = torch.tensor([[1, 3, 7], [2, 6, 0], [0, 0, 0]])
        self.lengths = torch.tensor([3, 2, 0])
        self.choices = torch.tensor([0, 7, 2])

    def build(self, variant):
        config = default_config()
        config['model']['belief']['memory_retention'] = 0.99
        config['model']['joint_contrast'] = dict(datasets=['c1', 'c025'])
        config['model']['observation_mode'] = 'standard'
        config['training']['gamma_lambda'] = 0.0
        kind = 'path_entropy_choice' if variant == 'path_entropy' else 'node_path_choice'
        options = dict(
            normalize_values=True,
            stop_confirmation=dict(
                stop_bias=-1.0, policy_confirmation_weight=1.7, path_confirmation_weight=0.8
            ),
        )
        if variant == 'path_entropy':
            options.update(entropy_weight=1.3 / 7.5, choice_temperature=0.8 / 7.5)
        else:
            n = 3 if variant == 'depth_weights' else 14
            options.update(
                weight_scope='depth' if n == 3 else 'node',
                value_weights=(np.linspace(0.7, 1.8, n) * 2.5).tolist(),
                entropy_weights=np.linspace(0.2, 0.9, n).tolist(),
            )
        config['model'].update(kind=kind, **{kind: options})
        torch.manual_seed(1234)
        return build_model_from_config(config, self.geometry), config

    def test_reward_distribution_mean_and_entropy(self):
        model, _ = self.build('path_entropy')
        belief = torch.rand(4, 14, 6, dtype=torch.float64)
        belief /= belief.sum(-1, keepdim=True)
        pmf = model.path_rewards.reward_distributions(belief)
        # Enumerate each three-node convolution independently of the torch kernel.
        expected = np.array(
            [
                [np.convolve(np.convolve(b[i], b[j]), b[k]) for i, j, k in self.geometry.paths - 1]
                for b in belief.numpy()
            ]
        )
        np.testing.assert_allclose(pmf, expected, atol=1e-14, rtol=0.0)
        from_paths = pmf @ torch.linspace(-1.0, 1.0, 16, dtype=torch.float64)
        node_means = belief @ torch.linspace(-1.0, 1.0, 6, dtype=torch.float64)
        from_nodes = node_means[..., self.geometry.paths - 1].mean(-1)
        torch.testing.assert_close(from_paths, from_nodes, atol=1e-14, rtol=0.0)
        entropy = -(expected * np.log(expected)).sum(-1) / np.log(16.0)
        expected_logits = (from_paths.numpy() - float(model.entropy_weight) * entropy) / float(
            model.choice_temperature
        )
        np.testing.assert_allclose(
            model.choice_logits(belief).detach(), expected_logits, atol=1e-13, rtol=0.0
        )

    def test_features_and_hand_computed_node_scores(self):
        for variant in VARIANTS:
            model, _ = self.build(variant)
            beliefs = torch.full((3, 14, 6), 1.0 / 6.0, dtype=torch.float64)
            beliefs[0] = torch.eye(6, dtype=torch.float64)[0]
            beliefs[2] = torch.eye(6, dtype=torch.float64)[5]
            features = model.state_features(beliefs, 0)
            torch.testing.assert_close(
                features[..., :14],
                torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64)[:, None].expand(3, 14),
                atol=1e-14,
                rtol=0.0,
            )
            torch.testing.assert_close(
                features[..., 14:28],
                torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)[:, None].expand(3, 14),
                atol=1e-14,
                rtol=0.0,
            )
            if variant != 'path_entropy':
                alpha = model.value_weights.detach().numpy()
                penalty = model.entropy_weights.detach().numpy()
                expected = np.array(
                    [
                        [
                            sum(
                                alpha[d if variant == 'depth_weights' else j] * value
                                - penalty[d if variant == 'depth_weights' else j] * entropy
                                for d, j in enumerate(path)
                            )
                            for path in self.geometry.paths - 1
                        ]
                        for value, entropy in [(-1.0, 0.0), (0.0, 1.0), (1.0, 0.0)]
                    ]
                )
                np.testing.assert_allclose(
                    model.choice_logits(features).detach(), expected, atol=1e-13, rtol=0.0
                )

    def test_raw_units_reference_matches_normalized_readout(self):
        from torch.nn import functional as F

        from uncertainty.models.baseline import CategoricalModel

        for variant in VARIANTS:
            model, _ = self.build(variant)
            out = model(self.values, self.fixations, self.lengths, 1)
            raw = CategoricalModel.features(model, out[3], self.fixations, self.lengths)
            weights = model.fixation_head.weight.clone()
            weights[:, :14] = weights[:, :14] / 2.5
            bias = model.fixation_head.bias - 3.5 * weights[:, :14].sum(-1)
            raw_fix = F.linear(raw, weights, bias)
            active = torch.arange(3)[None] < self.lengths[:, None]
            torch.testing.assert_close(raw_fix[:, :-1][active], out[0][active], atol=1e-13, rtol=0.0)
            active_state = torch.arange(4)[None] <= self.lengths[:, None]
            reference_stop = model.stop_confirmation(out[3][active_state], raw_fix[active_state])
            torch.testing.assert_close(reference_stop, out[1][active_state], atol=1e-13, rtol=0.0)
            terminal = raw[torch.arange(3), self.lengths]
            if variant == 'path_entropy':
                b = out[3][torch.arange(3), self.lengths]
                pmf = model.path_rewards.reward_distributions(b)
                mean = pmf @ model.reward_levels
                entropy = -(pmf * pmf.clamp_min(torch.finfo(pmf.dtype).tiny).log()).sum(-1) / np.log(16.0)
                expected = (mean - 7.5 * model.entropy_weight * entropy) / (7.5 * model.choice_temperature)
            else:
                alpha = model.value_weights / 2.5
                penalty = model.entropy_weights
                if variant == 'node_weights':
                    alpha, penalty = alpha[model.path_nodes], penalty[model.path_nodes]
                means = terminal[:, :14][:, model.path_nodes] - 3.5
                entropy = terminal[:, 14:28][:, model.path_nodes]
                expected = (means * alpha - entropy * penalty).sum(-1)
            torch.testing.assert_close(expected.softmax(-1), out[2].softmax(-1), atol=1e-13, rtol=0.0)

    def test_padding_zero_fixations_simulation_and_checkpoint(self):
        for variant in VARIANTS:
            model, config = self.build(variant)
            result = model(self.values, self.fixations, self.lengths, 1)
            active = torch.arange(3)[None] < self.lengths[:, None]
            changed = model(self.values, self.fixations.masked_fill(~active, 14), self.lengths, 1)
            for a, b in zip(result, changed):
                torch.testing.assert_close(a, b, atol=0.0, rtol=0.0)
            features = model.features(result[3], self.fixations, self.lengths)
            active_state = torch.arange(4)[None] <= self.lengths[:, None]
            self.assertTrue((features[~active_state] == 0.0).all())
            zero = model(self.values[2:], self.fixations[2:, :0], self.lengths[2:], 1)
            torch.testing.assert_close(zero[2], result[2][2:], atol=1e-13, rtol=0.0)
            a = simulate_batch(model, self.values, max_fixations=4, seed=123, condition=1)
            b = simulate_batch(model, self.values, max_fixations=4, seed=123, condition=1)
            for key in ('fixations', 'lengths', 'choices', 'truncated'):
                np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
            replay = model(self.values, torch.as_tensor(a.fixations), torch.as_tensor(a.lengths), 1)
            for t in range(replay[3].shape[1]):
                previous = (
                    torch.zeros(3, dtype=torch.long) if t == 0 else torch.as_tensor(a.fixations[:, t - 1])
                )
                keep = torch.as_tensor(a.lengths) >= t
                single = model.decision_logits(replay[3][:, t], previous.masked_fill(~keep, 0))
                torch.testing.assert_close(single[1][keep], replay[1][:, t][keep], atol=1e-13, rtol=0.0)
                terminal = torch.as_tensor(a.lengths) == t
                torch.testing.assert_close(single[2][terminal], replay[2][terminal], atol=1e-13, rtol=0.0)
                if t < replay[0].shape[1]:
                    continuing = torch.as_tensor(a.lengths) > t
                    torch.testing.assert_close(
                        single[0][continuing], replay[0][:, t][continuing], atol=1e-13, rtol=0.0
                    )
            with TemporaryDirectory() as folder:
                path = Path(folder) / 'fit.joblib'
                record = dict(
                    schema_version=STANDARD_CHOICE_CONFIRMATION_SCHEMA,
                    config=config,
                    state_dict={k: v.detach().numpy() for k, v in model.state_dict().items()},
                )
                joblib.dump(record, path)
                restored, _, _ = load_fitted_model(path)
                for x, y in zip(result, restored(self.values, self.fixations, self.lengths, 1)):
                    torch.testing.assert_close(x, y, atol=0.0, rtol=0.0)
                record['schema_version'] = 'unsupported-schema'
                joblib.dump(record, path)
                with self.assertRaisesRegex(ValueError, 'Expected'):
                    load_fitted_model(path)

    def test_initial_record_units_splits_and_requires_stop(self):
        config = default_config()
        names = ['ref', 'c1', 'c025', 'c0125', 'c00625']
        config['model']['joint_contrast'] = dict(
            datasets=names, contrasts=['reference', '1', '.25', '.125', '.0625']
        )
        source = dict(config=config, split={n: dict(train=[0, 1], validation=[2], test=[3]) for n in names})
        with patch(
            'uncertainty.experiments.standard.baseline_record', side_effect=lambda *a: deepcopy(source)
        ):
            for variant in VARIANTS:
                for partition in ('mask', 'no_mask'):
                    record = initial_record('xixi_bhv', partition=partition, variant=variant)
                    self.assertEqual(record['schema_version'], STANDARD_CHOICE_CONFIRMATION_SCHEMA)
                    for name, split in record['split'].items():
                        self.assertEqual(split, source['split'][name])
                    options = record['config']['model'][record['config']['model']['kind']]
                    self.assertTrue(options['normalize_values'])
                    self.assertEqual(options.get('entropy_weight', 1.0 / 7.5), 1.0 / 7.5)
                    self.assertTrue(all(v == 2.5 for v in options.get('value_weights', [])))
        for variant in VARIANTS:
            _, config = self.build(variant)
            kind = config['model']['kind']
            raw = deepcopy(config)
            raw['model'][kind]['normalize_values'] = False
            no_stop = deepcopy(config)
            no_stop['model'][kind].pop('stop_confirmation')
            for invalid in (raw, no_stop):
                with self.assertRaisesRegex(ValueError, 'Only normalized choice'):
                    build_model_from_config(invalid, self.geometry)


if __name__ == '__main__':
    unittest.main()
