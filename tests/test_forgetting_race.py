"""Node-memory decay and its consistency with the retained diffusion process."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
import torch

from uncertainty.bayesian_dynamic_decision import TrialTensors
from uncertainty.bayesian_dynamic_decision.adaptive_race import simulate_adaptive_race
from uncertainty.bayesian_dynamic_decision.belief import BeliefFilter, ForgettingBeliefFilter
from uncertainty.task import make_geometry, prepare_trials
from scripts.descriptive.bayesian_dynamic_decision.common import BELIEF
from scripts.descriptive.bayesian_dynamic_decision.race.adaptive.fit import (
    SCHEMA, SCHEMAS, build_model, load_model, state_copy,
)
from scripts.descriptive.bayesian_dynamic_decision.race.adaptive.analyze import revisit_opportunities


class ForgettingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1234)
        self.geometry = make_geometry(1., layout='bhv')
        self.config = dict(task=dict(scale=1., layout='bhv'), training=dict(gamma_lambda=.01),
            model=dict(belief=dict(deepcopy(BELIEF), memory_retention=.8),
                race_variant='F8-8-forgetting',
                adaptive_race=dict(grid_size=129, max_distance=40., quadrature_order=24)))
        self.model = build_model(self.config, self.geometry)
        trials = prepare_trials([dict(trial_id=i, node_values=np.resize(np.arange(1, 7), 14),
            fixation_seq=sequence, chosen_path=self.geometry.paths[i], optimal_path=self.geometry.paths[0])
            for i, sequence in enumerate(([1, 3], [2], []))], self.geometry)
        self.batch = TrialTensors.from_trials(trials, self.geometry, range(1, 7))

    def test_decay_normalization_entropy_and_limits(self):
        belief = self.model.belief
        original = torch.softmax(torch.randn(3, 14, 6, dtype=torch.float64), -1)
        decayed = belief.forget(original)
        torch.testing.assert_close(decayed, .8 * original + .2 * belief.prior)
        torch.testing.assert_close(decayed.sum(-1), torch.ones((3, 14), dtype=torch.float64))
        self.assertTrue((belief.statistics(decayed)[1] >= belief.statistics(original)[1]).all())
        repeated = original
        for _ in range(5):
            repeated = belief.forget(repeated)
        torch.testing.assert_close(repeated, .8 ** 5 * original + (1. - .8 ** 5) * belief.prior)
        with torch.no_grad():
            belief.memory_retention.zero_()
        torch.testing.assert_close(belief.forget(original), belief.prior.expand_as(original))
        with torch.no_grad():
            belief.memory_retention.fill_(1.)
        torch.testing.assert_close(belief.forget(original), original, atol=0., rtol=0.)

    def test_forgetting_precedes_the_observation_and_respects_padding(self):
        m, b = self.model, self.batch
        kernels = m.belief.observation_kernels()
        base = BeliefFilter(distances=self.geometry.distances, **deepcopy(BELIEF))
        previous = base.step(base.prior.expand(3, 14, 6), b.value_indices, kernels[0].expand(3, -1, -1, -1))
        expected = base.step(m.belief.forget(previous), b.value_indices, kernels[[1, 2, 0]])
        beliefs = m.belief(b.value_indices, b.fixations, b.lengths)
        torch.testing.assert_close(beliefs[:2, 1], expected[:2])
        torch.testing.assert_close(beliefs[-1, 1:], beliefs[-1, :1].expand(2, -1, -1), atol=0., rtol=0.)
        padding = b.fixations.clone()
        padding[torch.arange(2)[None] >= b.lengths[:, None]] = 14
        for first, second in zip(m(b.value_indices, b.fixations, b.lengths), m(b.value_indices, padding, b.lengths)):
            torch.testing.assert_close(first, second, atol=0., rtol=0.)

    def test_retention_one_exactly_recovers_the_original_model(self):
        original_config = deepcopy(self.config)
        original_config['model']['race_variant'] = 'F8-8'
        del original_config['model']['belief']['memory_retention']
        original = build_model(original_config, self.geometry)
        state = state_copy(self.model)
        original.load_state_dict({key: torch.from_numpy(value) for key, value in state.items()
                                  if key != 'belief.memory_retention'})
        with torch.no_grad():
            self.model.belief.memory_retention.fill_(1.)
        b = self.batch
        for first, second in zip(original(b.value_indices, b.fixations, b.lengths),
                                 self.model(b.value_indices, b.fixations, b.lengths)):
            torch.testing.assert_close(first, second, atol=0., rtol=0.)

    def test_joint_gradients_projection_and_checkpoint(self):
        m, b = self.model, self.batch
        self.assertIsInstance(m.belief, ForgettingBeliefFilter)
        self.assertEqual(sum(p.numel() for p in m.parameters()), 998)
        with torch.no_grad():
            m.drift_head.weight.uniform_(-.1, .1)
        outputs = m(b.value_indices, b.fixations, b.lengths)
        self.assertEqual([tuple(x.shape) for x in outputs], [(3, 2, 14), (3, 3, 2), (3, 8), (3, 3, 14, 6)])
        m.loss(*outputs[:3], b.fixations, b.lengths, b.choices, 2.).backward()
        for name, parameter in m.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        self.assertGreater(float(m.belief.memory_retention.grad.abs()), 0.)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'forgetting.joblib'
            record = dict(schema_version=SCHEMAS['F8-8-forgetting'], config=self.config, state_dict=state_copy(m))
            joblib.dump(record, path)
            loaded, _, _ = load_model(path)
            for first, second in zip(outputs, loaded(b.value_indices, b.fixations, b.lengths)):
                torch.testing.assert_close(first, second, atol=0., rtol=0.)
            record['schema_version'] = SCHEMA
            joblib.dump(record, path)
            with self.assertRaises(ValueError):
                load_model(path)
        with torch.no_grad():
            m.belief.memory_retention.fill_(1.1)
        m.belief.project_parameters_()
        self.assertEqual(float(m.belief.memory_retention.detach()), 1.)
        with torch.no_grad():
            m.belief.memory_retention.fill_(-.1)
        m.belief.project_parameters_()
        self.assertEqual(float(m.belief.memory_retention.detach()), 0.)

    def test_simulation_replay_and_random_seed(self):
        m = self.model
        values = self.batch.value_indices.repeat(12, 1)
        first = simulate_adaptive_race(m, values, max_fixations=8, seed=92)
        second = simulate_adaptive_race(m, values, max_fixations=8, seed=92)
        for key in vars(first):
            np.testing.assert_array_equal(getattr(first, key), getattr(second, key))
        replay = m.belief(values, torch.from_numpy(first.fixations), torch.from_numpy(first.lengths))
        active = np.arange(9)[None] <= first.lengths[:, None]
        np.testing.assert_allclose(replay.detach().numpy()[active], first.beliefs[active], atol=1e-14)

    def test_revisit_denominator_counts_node_opportunities(self):
        table = revisit_opportunities([[1, 2, 1, 3], []]).set_index('lag')
        self.assertEqual(table.loc[1, 'opportunities'], 3)
        self.assertEqual(table.loc[2, 'opportunities'], 2)
        self.assertEqual(table.loc[2, 'returns'], 1)
        self.assertEqual(table.loc[2, 'probability'], .5)
        self.assertEqual(table.opportunities.sum(), 5)


if __name__ == '__main__':
    unittest.main()
