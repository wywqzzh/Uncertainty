from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import joblib
import numpy as np
import torch
from uncertainty.task import make_geometry
from uncertainty.bayesian_dynamic_decision.checkpoint import (
    build_model_from_config, load_fitted_model, acceptance_schema, ACCEPTANCE_GAIN_SCHEMA)
from uncertainty.bayesian_dynamic_decision.simulation import simulate_trial, simulate_batch
from scripts.descriptive.bayesian_dynamic_decision.common import default_config
from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.analyze import numpy_values


class MeanEntropyChoiceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1234)
        self.geometry = make_geometry(1.)
        self.config = default_config()
        self.config['model'].update(kind='acceptance_gain', acceptance_gain={})
        self.config['model']['belief']['memory_retention'] = .9
        self.values = torch.arange(14).repeat(3, 1) % 6
        self.fixations = torch.tensor([[1, 3, 1], [2, 0, 0], [0, 0, 0]])
        self.lengths = torch.tensor([3, 1, 0])

    def make_model(self, mode):
        config = deepcopy(self.config)
        config['model']['acceptance_gain']['choice_mode'] = mode
        return build_model_from_config(config, self.geometry), config

    def test_numpy_gradients_padding_stepwise_and_checkpoint(self):
        model, config = self.make_model('mean_entropy')
        output = model(self.values, self.fixations, self.lengths)
        self.assertEqual([tuple(x.shape) for x in output], [(3, 3, 14), (3, 4, 2), (3, 8), (3, 4, 14, 6)])
        for i, length in enumerate(self.lengths.tolist()):
            for t in range(length + 1):
                previous = self.fixations[i, t-1].item() if t else 0
                state = output[3][i, t].detach()
                fix, stop, choice = model.decision_logits(state, previous)
                torch.testing.assert_close(stop, output[1][i, t])
                if t == length:
                    torch.testing.assert_close(choice, output[2][i])
                independent = numpy_values(model, state.numpy()[None], np.array([previous]))
                np.testing.assert_allclose(choice.softmax(-1).detach().numpy(), independent['conditional_choice'][0], atol=3e-13)
                np.testing.assert_allclose(stop.softmax(-1)[1].detach().numpy(), independent['stop_probability'][0], atol=3e-13)
        changed = self.fixations.clone()
        changed[torch.arange(3)[None] >= self.lengths[:, None]] = 14
        for a, b in zip(output, model(self.values, changed, self.lengths)):
            torch.testing.assert_close(a, b, atol=0., rtol=0.)
        model.loss(*output[:3], self.fixations, self.lengths, torch.tensor([0, 4, 2]), 2.).backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        self.assertGreater(abs(model.raw_choice_weight.grad.item()), 0.)
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'candidate.joblib'
            joblib.dump(dict(schema_version=acceptance_schema(config), config=config,
                state_dict={k: v.detach().numpy() for k, v in model.state_dict().items()}), path)
            restored, _, _ = load_fitted_model(path)
            for a, b in zip(output, restored(self.values, self.fixations, self.lengths)):
                torch.testing.assert_close(a, b, atol=0., rtol=0.)


    def test_simulation_seed_and_choice_replay(self):
        model, _ = self.make_model('mean_entropy')
        for seed in (9, 10):
            result = simulate_trial(model, (self.values[0]+1).numpy(), self.geometry,
                                    policy='stochastic', max_fixations=4, seed=seed)
            seq = torch.tensor(result.fixations, dtype=torch.long)[None]
            replay = model(self.values[:1], seq, torch.tensor([len(result.fixations)]))
            np.testing.assert_allclose(result.choice_probabilities, replay[2].softmax(-1)[0].detach().numpy(), atol=1e-13)
        first = simulate_batch(model, self.values, max_fixations=4, seed=9)
        second = simulate_batch(model, self.values, max_fixations=4, seed=9)
        for key in vars(first):
            np.testing.assert_array_equal(getattr(first, key), getattr(second, key))

    def test_old_mode_adds_no_parameters_or_schema_change(self):
        old = build_model_from_config(self.config, self.geometry)
        self.assertNotIn('raw_choice_weight', old.state_dict())
        self.assertEqual(acceptance_schema(self.config), ACCEPTANCE_GAIN_SCHEMA)
        new, _ = self.make_model('mean_entropy')
        self.assertEqual(sum(p.numel() for p in new.parameters()), sum(p.numel() for p in old.parameters()) + 1)


if __name__ == '__main__':
    unittest.main()
