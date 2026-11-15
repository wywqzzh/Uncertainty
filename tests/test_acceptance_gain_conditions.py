"""Condition criteria, smooth reward utility and centered confirmation readouts."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import joblib
import numpy as np
import torch

from uncertainty.task import make_geometry
from uncertainty.bayesian_dynamic_decision.checkpoint import (
    build_model_from_config, load_fitted_model,
    ACCEPTANCE_GAIN_SCHEMA,
)
from scripts.descriptive.bayesian_dynamic_decision.common import default_config
from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.common import condition_snapshot
from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.analyze import numpy_values


class ConditionThresholdTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1234)
        self.geometry = make_geometry(1.)
        self.config = default_config()
        self.config['model'].update(kind='acceptance_gain',
            acceptance_gain=dict(confirmation_weight=2.))
        self.values = torch.arange(14).repeat(3, 1) % 6
        self.fixations = torch.tensor([[1, 3], [2, 0], [0, 0]])
        self.lengths = torch.tensor([2, 1, 0])

    def test_condition_criterion_numpy_gradients_padding_and_roundtrip(self):
        config = deepcopy(self.config)
        config['model']['belief']['memory_retention'] = .9
        config['model']['joint_contrast'] = dict(datasets=['first', 'second'])
        config['model']['acceptance_gain'].update(reward_threshold=[8., 12.],
            learn_reward_smoothing=True, confirmation_center=.5)
        model = build_model_from_config(config, self.geometry)
        output = model(self.values, self.fixations, self.lengths, 1)
        snapshot = condition_snapshot(model, config, self.geometry, 1)
        for a, b in zip(output, snapshot(self.values, self.fixations, self.lengths)):
            torch.testing.assert_close(a, b, atol=0., rtol=0.)
        states = output[3][:, 1].detach()
        previous = self.fixations[:, 0]
        _, stop, choice = snapshot.decision_logits(states, previous)
        actual = numpy_values(snapshot, states.numpy(), previous.numpy())
        np.testing.assert_allclose(actual['stop_probability'], stop.softmax(-1)[:, 1].detach().numpy(), atol=2e-13)
        np.testing.assert_allclose(actual['conditional_choice'], choice.softmax(-1).detach().numpy(), atol=2e-13)
        loss = model.loss(*output[:3], self.fixations, self.lengths, torch.tensor([0, 4, 2]), 1.5)
        loss.backward()
        self.assertEqual(model.raw_reward_threshold.grad[0].item(), 0.)
        self.assertGreater(abs(model.raw_reward_threshold.grad[1].item()), 0.)
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        for name in ('raw_reward_smoothing', 'log_confirmation_weight'):
            self.assertGreater(abs(getattr(model, name).grad.item()), 0.)
        changed = self.fixations.clone()
        changed[torch.arange(2)[None] >= self.lengths[:, None]] = 14
        for a, b in zip(output, model(self.values, changed, self.lengths, 1)):
            torch.testing.assert_close(a, b, atol=0., rtol=0.)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'refinement.joblib'
            joblib.dump(dict(config=config, schema_version=ACCEPTANCE_GAIN_SCHEMA,
                state_dict={k: v.detach().numpy() for k, v in model.state_dict().items()}), path)
            restored, _, _ = load_fitted_model(path)
            for a, b in zip(output, restored(self.values, self.fixations, self.lengths, 1)):
                torch.testing.assert_close(a, b, atol=0., rtol=0.)

    def test_only_criterion_depends_on_condition(self):
        from unittest.mock import patch
        from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.common import initial_record
        baseline = dict(config=default_config(), split=dict(train=[1], validation=[2], test=[3]))
        module = 'scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.common'
        with patch(module+'.joblib.load', return_value=baseline):
            shared = initial_record('xixi_bhv', True)
            separate = initial_record('xixi_bhv', True, condition_threshold=True)
        first = build_model_from_config(shared['config'], self.geometry)
        second = build_model_from_config(separate['config'], self.geometry)
        self.assertEqual(sum(p.numel() for p in first.parameters()), 631)
        self.assertEqual(sum(p.numel() for p in second.parameters()), 635)
        self.assertEqual(second.raw_reward_threshold.shape, (5,))
        self.assertEqual(second.raw_reward_smoothing.ndim, 0)
        self.assertEqual(shared['split'], separate['split'])
        self.assertNotIn('state_dict', separate)


if __name__ == '__main__':
    unittest.main()
