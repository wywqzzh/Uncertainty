"""Same two-term STOP, exact stopping likelihood and conditional simulation."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import torch
from scipy.special import softmax
from torch.nn import functional as F

from uncertainty.config import default_config
from uncertainty.models.factory import STANDARD_CHOICE_CONFIRMATION_SCHEMA, build_model_from_config
from uncertainty.simulation.bayesian import simulate_batch
from uncertainty.task import make_geometry
from uncertainty.training.checkpoint import load_fitted_model


class ChoiceConfirmationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.geometry = make_geometry(1.0, layout='bhv')
        self.values = torch.arange(42).reshape(3, 14) % 6
        self.fixations = torch.tensor([[1, 3, 7], [2, 6, 0], [0, 0, 0]])
        self.lengths = torch.tensor([3, 2, 0])

    def build(self, variant, conditions=4):
        config = default_config()
        config['training']['gamma_lambda'] = 0.0
        config['model']['belief']['memory_retention'] = 0.99
        config['model']['observation_mode'] = 'standard'
        config['model']['joint_contrast'] = dict(datasets=[str(i) for i in range(conditions)])
        kind = 'path_entropy_choice' if variant == 'path_entropy' else 'node_path_choice'
        options = dict(normalize_values=True)
        if variant != 'path_entropy':
            n = 3 if variant == 'depth_weights' else 14
            options.update(
                weight_scope='depth' if n == 3 else 'node',
                value_weights=[2.5] * n,
                entropy_weights=[1.0] * n,
            )
        options['stop_confirmation'] = dict(
            stop_bias=-1.0, policy_confirmation_weight=1.7, path_confirmation_weight=0.8
        )
        config['model'].update(kind=kind, **{kind: options})
        torch.manual_seed(1234)
        return build_model_from_config(config, self.geometry), config

    def test_stop_formula_against_numpy(self):
        for variant in ('path_entropy', 'depth_weights', 'node_weights'):
            model, _ = self.build(variant)
            fixation, stop, choice, beliefs = model(self.values, self.fixations, self.lengths, 1)
            self.assertEqual(fixation.shape, (3, 3, 14))
            self.assertEqual(stop.shape, (3, 4, 2))
            self.assertEqual(choice.shape, (3, 8))
            states = beliefs[:, 0]
            logits = model.fixation_head(model.state_features(states, 0))
            b = states.detach().numpy()
            h = -(b * np.log(np.maximum(b, np.finfo(float).tiny))).sum(-1) / np.log(6)
            pmf = np.array(
                [
                    [np.convolve(np.convolve(s[i], s[j]), s[k]) for i, j, k in self.geometry.paths - 1]
                    for s in b
                ]
            )
            hp = -(pmf * np.log(np.maximum(pmf, np.finfo(float).tiny))).sum(-1) / np.log(16)
            expected = (
                -1
                + 1.7 * ((softmax(logits.detach().numpy(), axis=-1) * (1 - h)).sum(-1) - 0.5)
                + 0.8 * (0.5 - hp.min(-1))
            )
            np.testing.assert_allclose(stop[:, 0, 1].detach(), expected, atol=1e-12, rtol=0)

    def test_manual_likelihood_padding_zero_and_gradients(self):
        for variant in ('path_entropy', 'depth_weights', 'node_weights'):
            model, _ = self.build(variant)
            fix, stop, choice, _ = model(self.values, self.fixations, self.lengths, 2)
            targets = torch.tensor([0, 7, 2])
            active = torch.arange(3)[None] < self.lengths[:, None]
            loss = model.loss(fix, stop, choice, self.fixations, self.lengths, targets, 2.0)
            continue_loss = F.softplus(stop[0, :3, 1]).sum() + F.softplus(stop[1, :2, 1]).sum()
            terminal_loss = F.softplus(-stop[torch.arange(3), self.lengths, 1]).sum()
            manual = F.cross_entropy(fix[active], self.fixations[active] - 1, reduction='sum') / 6
            manual += (continue_loss + terminal_loss) / 3 + F.cross_entropy(choice, targets)
            torch.testing.assert_close(loss, manual, atol=1e-12, rtol=0)
            changed = model(self.values, self.fixations.masked_fill(~active, 14), self.lengths, 2)
            for a, b in zip((fix, stop, choice), changed[:3]):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            loss.backward()
            for name, p in model.named_parameters():
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(torch.isfinite(p.grad).all(), name)
            zero = model(self.values[:1], self.fixations[:1, :0], torch.zeros(1, dtype=torch.long), 2)
            zero_loss = model.loss(
                *zero[:3], self.fixations[:1, :0], torch.zeros(1, dtype=torch.long), targets[:1], 2.0
            )
            expected = F.softplus(-zero[1][0, 0, 1]) + F.cross_entropy(zero[2], targets[:1])
            torch.testing.assert_close(zero_loss, expected, atol=1e-12, rtol=0)
            model.zero_grad()
            model(self.values, self.fixations, self.lengths, 2)[1][..., 1].sum().backward()
            self.assertGreater(float(model.fixation_head.weight.grad.abs().sum()), 0.0)

    def test_counts_schema_roundtrip(self):
        for variant, k in zip(('path_entropy', 'depth_weights', 'node_weights'), (628, 632, 654)):
            model, config = self.build(variant)
            self.assertEqual(sum(p.numel() for p in model.parameters()), k)
            single, _ = self.build(variant, conditions=1)
            self.assertEqual(sum(p.numel() for p in single.parameters()), k - 3)
            before = model(self.values, self.fixations, self.lengths, 3)
            with TemporaryDirectory() as directory:
                p = Path(directory) / 'fit.joblib'
                record = dict(
                    config=config,
                    schema_version=STANDARD_CHOICE_CONFIRMATION_SCHEMA,
                    state_dict={k: v.detach().numpy() for k, v in model.state_dict().items()},
                )
                joblib.dump(record, p)
                restored, _, _ = load_fitted_model(p)
                for a, b in zip(before, restored(self.values, self.fixations, self.lengths, 3)):
                    torch.testing.assert_close(a, b, atol=0, rtol=0)
                record['schema_version'] = 'unsupported-schema'
                joblib.dump(record, p)
                with self.assertRaisesRegex(ValueError, 'Expected'):
                    load_fitted_model(p)

    def test_simulation_condition_and_replay(self):
        for variant in ('path_entropy', 'depth_weights', 'node_weights'):
            model, _ = self.build(variant)
            with torch.no_grad():
                model.belief.log_gamma.copy_(torch.tensor([1.0, 2.0, 3.0, 4.0]).log())
                model.stop_confirmation.stop_bias.fill_(-8.0)
            a = simulate_batch(model, self.values, max_fixations=4, seed=12, condition=3)
            b = simulate_batch(model, self.values, max_fixations=4, seed=12, condition=3)
            for key in ('fixations', 'lengths', 'choices', 'truncated'):
                np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
            kernels = model.belief.observation_kernels(3)
            beliefs = model.belief.step(
                model.belief.prior.expand(3, 14, 6), self.values, kernels[0].expand(3, -1, -1, -1)
            )
            sequence = model(self.values, torch.as_tensor(a.fixations), torch.as_tensor(a.lengths), 3)
            for step in range(5):
                active = torch.as_tensor(a.lengths) >= step
                previous = (
                    torch.zeros(3, dtype=torch.long)
                    if step == 0
                    else torch.as_tensor(a.fixations[:, step - 1])
                )
                previous = previous.masked_fill(~active, 0)
                _, stop, _ = model.decision_logits(beliefs, previous)
                torch.testing.assert_close(beliefs[active], sequence[3][active, step], atol=1e-12, rtol=0)
                torch.testing.assert_close(stop[active], sequence[1][active, step], atol=1e-12, rtol=0)
                if step < 4:
                    keep = torch.as_tensor(a.lengths) > step
                    fix = torch.as_tensor(a.fixations[:, step]).masked_fill(~keep, 0)
                    updated = model.belief.step(beliefs, self.values, kernels[fix])
                    beliefs = torch.where(keep[:, None, None], updated, beliefs)
            cap = simulate_batch(model, self.values, max_fixations=0, seed=12, condition=3)
            self.assertTrue(cap.truncated.all())
            self.assertTrue((cap.lengths == 0).all())


if __name__ == '__main__':
    unittest.main()
