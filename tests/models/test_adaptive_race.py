"""Retained F8-8 fixed-boundary diffusion and closed-loop consistency."""

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import joblib
import numpy as np
import torch

from uncertainty.data.datasets import BELIEF, TrialTensors
from uncertainty.models.bayesian import joint_loss
from uncertainty.models.diffusion import build_model, restore_best
from uncertainty.simulation.diffusion import simulate_adaptive_race
from uncertainty.task import make_geometry, prepare_trials
from uncertainty.training.checkpoint import state_copy


class FixedBoundaryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1234)
        self.geometry = make_geometry(1.0, layout='bhv')
        self.config = dict(
            task=dict(scale=1.0, layout='bhv'),
            training=dict(gamma_lambda=0.01),
            model=dict(
                belief=dict(deepcopy(BELIEF), memory_retention=0.99),
                race_variant='F8-8-forgetting',
                adaptive_race=dict(grid_size=129, max_distance=40.0, quadrature_order=24),
            ),
        )
        self.model = build_model(self.config, self.geometry, joint=False)
        trials = prepare_trials(
            [
                dict(
                    trial_id=i,
                    node_values=np.resize(np.arange(1, 7), 14),
                    fixation_seq=seq,
                    chosen_path=self.geometry.paths[i],
                    optimal_path=self.geometry.paths[0],
                )
                for i, seq in enumerate(([1, 3], [2], []))
            ],
            self.geometry,
        )
        self.batch = TrialTensors.from_trials(trials, self.geometry, range(1, 7))

    def test_initial_parameters_and_fixed_network(self):
        m, b = self.model, self.batch
        self.assertEqual(sum(p.numel() for p in m.parameters()), 998)
        self.assertFalse(hasattr(m, 'stop_head'))
        self.assertFalse(hasattr(m, 'choice_head'))
        self.assertFalse(hasattr(m, 'boundary_head'))
        self.assertEqual((m.drift_encoder[0].in_features, m.drift_encoder[0].out_features), (28, 8))
        self.assertEqual((m.drift_encoder[2].in_features, m.drift_encoder[2].out_features), (8, 8))
        beliefs = m.belief(b.value_indices, b.fixations, b.lengths)
        scores = m.drifts(beliefs)
        torch.testing.assert_close(scores, torch.full((3, 3, 8), 0.25, dtype=torch.float64))
        expected = scores.clone()
        expected[:, 1:] = 0.125
        torch.testing.assert_close(m.race_drifts(beliefs), expected, atol=0.0, rtol=0.0)

    def test_mask_zero_fixation_and_joint_gradients(self):
        m, b = self.model, self.batch
        with torch.no_grad():
            m.drift_head.weight.uniform_(-0.2, 0.2)
        out = m(b.value_indices, b.fixations, b.lengths)
        self.assertEqual([tuple(x.shape) for x in out], [(3, 2, 14), (3, 3, 2), (3, 8), (3, 3, 14, 6)])
        loss = joint_loss(m, out, b, 2.0)
        fixlog, stoplog, choicelog = (x.log_softmax(-1) for x in out[:3])
        fixation, commitment = 0.0, 0.0
        for i, length in enumerate(b.lengths.tolist()):
            for t in range(length):
                fixation = fixation - fixlog[i, t, b.fixations[i, t] - 1]
                commitment = commitment - stoplog[i, t, 0]
            commitment = commitment - stoplog[i, length, 1] - choicelog[i, b.choices[i]]
        torch.testing.assert_close(loss, fixation / 6.0 + commitment / 3.0 + 0.01 * m.belief.gamma)
        loss.backward()
        for name, p in m.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        for p in (
            m.drift_head.weight,
            m.drift_encoder[0].weight,
            m.belief.parametrizations.q_near.original,
        ):
            self.assertGreater(float(p.grad.abs().sum()), 0.0)
        padding = b.fixations.clone()
        padding[torch.arange(2)[None] >= b.lengths[:, None]] = 14
        changed = m(b.value_indices, padding, b.lengths)
        for x, y in zip(out, changed):
            torch.testing.assert_close(x, y, atol=0.0, rtol=0.0)
        empty = b.select(slice(-1, None))
        empty.fixations = empty.fixations[:, :0]
        zero = m(empty.value_indices, empty.fixations, empty.lengths)
        self.assertTrue(
            torch.isfinite(joint_loss(m, zero, empty, 2.0))
        )

    def test_boundary_gradient_matches_finite_difference(self):
        m, b = self.model, self.batch

        def objective():
            out = m(b.value_indices, b.fixations, b.lengths)
            return joint_loss(m, out, b, 2.0)

        loss = objective()
        loss.backward()
        parameter = m.raw_boundary
        analytical = float(parameter.grad)
        with torch.no_grad():
            parameter.add_(1e-5)
        high = float(objective().detach())
        with torch.no_grad():
            parameter.sub_(2e-5)
        low = float(objective().detach())
        self.assertAlmostEqual(analytical, (high - low) / 2e-5, delta=1e-5)

    def test_smooth_q_initial_value_gradient_and_checkpoint(self):
        m, b = self.model, self.batch
        self.assertAlmostEqual(float(m.belief.q_near.detach()), BELIEF['initial']['q_near'], places=14)
        with torch.no_grad():
            m.belief.parametrizations.q_near.original.fill_(8.0)
        out = m(b.value_indices, b.fixations, b.lengths)
        loss = joint_loss(m, out, b, 2.0)
        loss.backward()
        self.assertTrue(torch.isfinite(m.belief.parametrizations.q_near.original.grad))
        m.belief.project_parameters_()
        self.assertGreater(float(m.belief.q_near.detach()), float(m.belief.bounds[0, 0]))
        self.assertLess(float(m.belief.q_near.detach()), float(m.belief.bounds[0, 1]))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.joblib'
            joblib.dump(state_copy(m), path)
            loaded = build_model(self.config, self.geometry, joint=False)
            loaded.load_state_dict({k: torch.from_numpy(v) for k, v in joblib.load(path).items()})
            for x, y in zip(
                m(b.value_indices, b.fixations, b.lengths), loaded(b.value_indices, b.fixations, b.lengths)
            ):
                torch.testing.assert_close(x, y, atol=0.0, rtol=0.0)

    def test_behavior_only_matches_complete_simulation(self):
        values = self.batch.value_indices.repeat(8, 1)
        options = dict(max_fixations=4, seed=76)
        full = simulate_adaptive_race(self.model, values, **options)
        draw = simulate_adaptive_race(self.model, values, **options, record_states=False)
        self.assertEqual(set(draw), {"fixations", "lengths", "choice", "truncated"})
        for key, array in draw.items():
            self.assertIsInstance(array, np.ndarray)
            expected = full.choices if key == "choice" else getattr(full, key)
            np.testing.assert_array_equal(array, expected, strict=True)

    def test_history_limit_and_simulation_use_same_process(self):
        m, b = self.model, self.batch
        with torch.no_grad():
            m.raw_history_weight.fill_(80.0)
        with torch.no_grad():
            m.drift_head.weight.uniform_(-0.1, 0.1)
        beliefs = m.belief(b.value_indices, b.fixations, b.lengths)
        scores = m.drifts(beliefs)
        increments = m.race_drifts(beliefs)
        torch.testing.assert_close(increments.cumsum(1), scores, atol=1e-14, rtol=1e-14)
        repeated = beliefs[:, :1].expand(-1, 3, -1, -1)
        self.assertTrue((m.race_drifts(repeated)[:, 1:] == 0).all())
        simulation = simulate_adaptive_race(m, b.value_indices.repeat(15, 1), max_fixations=8, seed=73)
        values = b.value_indices.repeat(15, 1)
        replay = m.belief(
            values, torch.from_numpy(simulation.fixations), torch.from_numpy(simulation.lengths)
        )
        active = np.arange(9)[None] <= simulation.lengths[:, None]
        np.testing.assert_allclose(replay.detach().numpy()[active], simulation.beliefs[active], atol=1e-14)
        rows = np.arange(len(values))
        hit = ~simulation.truncated
        np.testing.assert_allclose(
            simulation.evidence[rows[hit], simulation.lengths[hit], simulation.choices[hit]],
            simulation.boundaries[rows[hit], simulation.lengths[hit]],
        )

    def test_learned_history_weight_interpolates_drivers_and_receives_gradient(self):
        m, b = self.model, self.batch
        beliefs = m.belief(b.value_indices, b.fixations, b.lengths)
        scores = m.drifts(beliefs)
        previous = torch.cat((torch.zeros_like(scores[:, :1]), scores[:, :-1]), 1)
        torch.testing.assert_close(m.race_drifts(beliefs), scores - 0.5 * previous)
        out = m(b.value_indices, b.fixations, b.lengths)
        loss = joint_loss(m, out, b, 2.0)
        loss.backward()
        self.assertTrue(torch.isfinite(m.raw_history_weight.grad))
        self.assertGreater(float(m.raw_history_weight.grad.abs()), 0.0)
        self.assertEqual(sum(p.numel() for p in m.parameters()), 998)

    def test_simulation_boundary_replay_seed_and_checkpoint(self):
        m = self.model
        with torch.no_grad():
            m.drift_head.weight.uniform_(-0.1, 0.1)
        values = self.batch.value_indices.repeat(12, 1)
        first = simulate_adaptive_race(m, values, max_fixations=8, seed=92)
        second = simulate_adaptive_race(m, values, max_fixations=8, seed=92)
        for key in vars(first):
            np.testing.assert_array_equal(getattr(first, key), getattr(second, key))
        rows = np.arange(len(values))
        hit = ~first.truncated
        np.testing.assert_allclose(
            first.evidence[rows[hit], first.lengths[hit], first.choices[hit]],
            first.boundaries[rows[hit], first.lengths[hit]],
        )
        replay = m.belief(values, torch.from_numpy(first.fixations), torch.from_numpy(first.lengths))
        active = np.arange(9)[None] <= first.lengths[:, None]
        np.testing.assert_allclose(replay.detach().numpy()[active], first.beliefs[active], atol=1e-14)
        np.testing.assert_allclose(first.boundaries[active], float(m.boundary.detach()), atol=0.0, rtol=0.0)
        capped = simulate_adaptive_race(m, values, max_fixations=0, seed=92)
        self.assertTrue((capped.lengths == 0).all())
        self.assertTrue(capped.truncated.any())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.joblib'
            joblib.dump(state_copy(m), path)
            loaded = build_model(self.config, self.geometry, joint=False)
            loaded.load_state_dict({k: torch.from_numpy(v) for k, v in joblib.load(path).items()})
            b = self.batch
            for x, y in zip(
                m(b.value_indices, b.fixations, b.lengths), loaded(b.value_indices, b.fixations, b.lengths)
            ):
                torch.testing.assert_close(x, y, atol=0.0, rtol=0.0)

    def test_restore_best_preserves_parameters_with_a_different_solver(self):
        with torch.no_grad():
            self.model.drift_head.weight.uniform_(-0.1, 0.1)
            self.model.raw_history_weight.fill_(1.0)
        config = deepcopy(self.config)
        config['model']['adaptive_race'].update(grid_size=257, quadrature_order=48)
        continued = build_model(config, self.geometry, joint=False)
        restore_best(continued, dict(state_dict=state_copy(self.model)))
        for name, parameter in self.model.named_parameters():
            torch.testing.assert_close(
                dict(continued.named_parameters())[name], parameter, atol=0.0, rtol=0.0
            )
        self.assertEqual(continued.race.grid.numel(), 257)
        self.assertEqual(self.model.race.grid.numel(), 129)

    def test_other_model_checkpoint_is_rejected(self):
        config = deepcopy(self.config)
        config['model']['race_variant'] = 'unsupported'
        with self.assertRaisesRegex(ValueError, 'Only the retained F8-8'):
            build_model(config, self.geometry, joint=False)


if __name__ == '__main__':
    unittest.main()
