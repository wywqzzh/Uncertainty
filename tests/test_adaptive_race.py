"""Continuous moving-boundary transformation and closed-loop consistency."""

from copy import deepcopy
import math
from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
import torch
from scipy.special import ndtr

from uncertainty.bayesian_dynamic_decision import TrialTensors
from uncertainty.bayesian_dynamic_decision.adaptive_race import simulate_adaptive_race
from scripts.descriptive.bayesian_dynamic_decision.common import BELIEF
from scripts.descriptive.bayesian_dynamic_decision.race.adaptive.fit import SCHEMA, build_model, load_model
from uncertainty.task import make_geometry, prepare_trials


class AdaptiveBoundaryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1234)
        self.geometry = make_geometry(1., layout='bhv')
        self.config = dict(task=dict(scale=1., layout='bhv'), training=dict(gamma_lambda=.01),
            model=dict(belief=deepcopy(BELIEF),
                       adaptive_race=dict(grid_size=129, max_distance=40., quadrature_order=24)))
        self.model = build_model(self.config, self.geometry)
        trials = prepare_trials([dict(trial_id=i, node_values=np.resize(np.arange(1, 7), 14),
            fixation_seq=seq, chosen_path=self.geometry.paths[i], optimal_path=self.geometry.paths[0])
            for i, seq in enumerate(([1, 3], [2], []))], self.geometry)
        self.batch = TrialTensors.from_trials(trials, self.geometry, range(1, 7))

    def test_initial_parameters_and_zero_readiness_boundary(self):
        m, b = self.model, self.batch
        self.assertEqual(sum(p.numel() for p in m.parameters()), 1333)
        self.assertFalse(hasattr(m, 'stop_head'))
        self.assertFalse(hasattr(m, 'choice_head'))
        beliefs = m.belief(b.value_indices, b.fixations, b.lengths)
        torch.testing.assert_close(m.boundary_targets(beliefs), m.boundary.expand(3, 3), atol=0., rtol=0.)
        scores = m.drifts(beliefs)
        torch.testing.assert_close(scores, torch.full((3, 3, 8), .25, dtype=torch.float64))
        expected = scores.clone()
        expected[:, 1:] = .125
        torch.testing.assert_close(m.race_drifts(beliefs), expected, atol=0., rtol=0.)

    def test_linear_moving_boundary_has_exact_first_passage_law(self):
        m = self.model
        # E(t)=v*t+W(t), B(t)=B0+s*t. E-s*t hits fixed B0.
        B, slope, v = 2., -.7, .4
        effective = v - slope
        expected_s = ndtr(B - effective) - math.exp(2 * effective * B) * ndtr(-B - effective)
        distance = torch.tensor([[[B]]], dtype=torch.float64)
        drift = torch.tensor([[effective]], dtype=torch.float64)
        log_prob = m.race.stop_logits(torch.ones_like(distance), drift, distance)
        self.assertAlmostEqual(float(log_prob[0, 0].exp()), expected_s, places=12)
        with torch.no_grad():
            m.boundary_head.weight.fill_(.2)
        b = self.batch
        beliefs = m.belief(b.value_indices, b.fixations, b.lengths)
        target = m.boundary_targets(beliefs)
        start = torch.cat((m.boundary.expand(3, 1), target[:, :-1]), 1)
        torch.testing.assert_close(m.race_drifts(beliefs), m.evidence_drifts(beliefs) + (start - target)[..., None])

    def test_mask_zero_fixation_and_joint_gradients(self):
        m, b = self.model, self.batch
        with torch.no_grad():
            m.boundary_head.weight.uniform_(-.2, .2)
        out = m(b.value_indices, b.fixations, b.lengths)
        self.assertEqual([tuple(x.shape) for x in out], [(3, 2, 14), (3, 3, 2), (3, 8), (3, 3, 14, 6)])
        loss = m.loss(*out[:3], b.fixations, b.lengths, b.choices, 2.)
        fixlog, stoplog, choicelog = (x.log_softmax(-1) for x in out[:3])
        fixation, commitment = 0., 0.
        for i, length in enumerate(b.lengths.tolist()):
            for t in range(length):
                fixation = fixation - fixlog[i, t, b.fixations[i, t] - 1]
                commitment = commitment - stoplog[i, t, 0]
            commitment = commitment - stoplog[i, length, 1] - choicelog[i, b.choices[i]]
        torch.testing.assert_close(loss, fixation / 6. + commitment / 3. + .01 * m.belief.gamma)
        loss.backward()
        for name, p in m.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        for p in (m.boundary_head.weight, m.boundary_encoder[0].weight, m.belief.parametrizations.q_near.original):
            self.assertGreater(float(p.grad.abs().sum()), 0.)
        padding = b.fixations.clone()
        padding[torch.arange(2)[None] >= b.lengths[:, None]] = 14
        changed = m(b.value_indices, padding, b.lengths)
        for x, y in zip(out, changed):
            torch.testing.assert_close(x, y, atol=0., rtol=0.)
        zero = m(b.value_indices[-1:], b.fixations[-1:, :0], b.lengths[-1:])
        self.assertTrue(torch.isfinite(m.loss(*zero[:3], b.fixations[-1:, :0], b.lengths[-1:], b.choices[-1:], 2.)))

    def test_boundary_gradient_matches_finite_difference(self):
        m, b = self.model, self.batch
        def objective():
            out = m(b.value_indices, b.fixations, b.lengths)
            return m.loss(*out[:3], b.fixations, b.lengths, b.choices, 2.)
        loss = objective()
        loss.backward()
        parameter = m.boundary_head.weight
        analytical = float(parameter.grad[0, 0])
        with torch.no_grad():
            parameter[0, 0] += 1e-5
        high = float(objective().detach())
        with torch.no_grad():
            parameter[0, 0] -= 2e-5
        low = float(objective().detach())
        self.assertAlmostEqual(analytical, (high - low) / 2e-5, delta=1e-5)

    def test_smooth_q_initial_value_gradient_and_checkpoint(self):
        m, b = self.model, self.batch
        self.assertAlmostEqual(float(m.belief.q_near.detach()), BELIEF['initial']['q_near'], places=14)
        with torch.no_grad():
            m.belief.parametrizations.q_near.original.fill_(8.)
        out = m(b.value_indices, b.fixations, b.lengths)
        loss = m.loss(*out[:3], b.fixations, b.lengths, b.choices, 2.)
        loss.backward()
        self.assertTrue(torch.isfinite(m.belief.parametrizations.q_near.original.grad))
        m.belief.project_parameters_()
        self.assertGreater(float(m.belief.q_near.detach()), float(m.belief.bounds[0, 0]))
        self.assertLess(float(m.belief.q_near.detach()), float(m.belief.bounds[0, 1]))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.joblib'
            joblib.dump(dict(schema_version=SCHEMA, config=self.config,
                state_dict={k: v.detach().numpy().copy() for k, v in m.state_dict().items()}), path)
            loaded, _, _ = load_model(path)
            for x, y in zip(m(b.value_indices, b.fixations, b.lengths), loaded(b.value_indices, b.fixations, b.lengths)):
                torch.testing.assert_close(x, y, atol=0., rtol=0.)

    def test_history_limit_and_simulation_use_same_process(self):
        m, b = self.model, self.batch
        with torch.no_grad():
            m.raw_history_weight.fill_(80.)
        with torch.no_grad():
            m.drift_head.weight.uniform_(-.1, .1)
        beliefs = m.belief(b.value_indices, b.fixations, b.lengths)
        scores = m.drifts(beliefs)
        increments = m.evidence_drifts(beliefs)
        torch.testing.assert_close(increments.cumsum(1), scores, atol=1e-14, rtol=1e-14)
        repeated = beliefs[:, :1].expand(-1, 3, -1, -1)
        self.assertTrue((m.evidence_drifts(repeated)[:, 1:] == 0).all())
        simulation = simulate_adaptive_race(m, b.value_indices.repeat(15, 1), max_fixations=8, seed=73)
        values = b.value_indices.repeat(15, 1)
        replay = m.belief(values, torch.from_numpy(simulation.fixations), torch.from_numpy(simulation.lengths))
        active = np.arange(9)[None] <= simulation.lengths[:, None]
        np.testing.assert_allclose(replay.detach().numpy()[active], simulation.beliefs[active], atol=1e-14)
        rows = np.arange(len(values)); hit = ~simulation.truncated
        np.testing.assert_allclose(simulation.evidence[rows[hit], simulation.lengths[hit], simulation.choices[hit]],
                                   simulation.boundaries[rows[hit], simulation.lengths[hit]])

    def test_learned_history_weight_interpolates_drivers_and_receives_gradient(self):
        m, b = self.model, self.batch
        beliefs = m.belief(b.value_indices, b.fixations, b.lengths)
        scores = m.drifts(beliefs)
        previous = torch.cat((torch.zeros_like(scores[:, :1]), scores[:, :-1]), 1)
        torch.testing.assert_close(m.evidence_drifts(beliefs), scores - .5 * previous)
        out = m(b.value_indices, b.fixations, b.lengths)
        loss = m.loss(*out[:3], b.fixations, b.lengths, b.choices, 2.)
        loss.backward()
        self.assertTrue(torch.isfinite(m.raw_history_weight.grad))
        self.assertGreater(float(m.raw_history_weight.grad.abs()), 0.)
        self.assertEqual(sum(p.numel() for p in m.parameters()), 1333)

    def test_simulation_boundary_replay_seed_and_checkpoint(self):
        m = self.model
        with torch.no_grad():
            m.boundary_head.weight.uniform_(-.5, .5)
        values = self.batch.value_indices.repeat(12, 1)
        first = simulate_adaptive_race(m, values, max_fixations=8, seed=92)
        second = simulate_adaptive_race(m, values, max_fixations=8, seed=92)
        for key in vars(first):
            np.testing.assert_array_equal(getattr(first, key), getattr(second, key))
        rows = np.arange(len(values))
        hit = ~first.truncated
        np.testing.assert_allclose(first.evidence[rows[hit], first.lengths[hit], first.choices[hit]],
                                   first.boundaries[rows[hit], first.lengths[hit]])
        replay = m.belief(values, torch.from_numpy(first.fixations), torch.from_numpy(first.lengths))
        active = np.arange(9)[None] <= first.lengths[:, None]
        np.testing.assert_allclose(replay.detach().numpy()[active], first.beliefs[active], atol=1e-14)
        target = m.boundary_targets(replay).detach().numpy()
        start = np.concatenate((np.full((len(values), 1), float(m.boundary.detach())), target[:, :-1]), 1)
        fraction = first.decision_times - np.arange(9)[None]
        expected = start + fraction * (target - start)
        np.testing.assert_allclose(first.boundaries[active], expected[active], atol=1e-14)
        capped = simulate_adaptive_race(m, values, max_fixations=0, seed=92)
        self.assertTrue((capped.lengths == 0).all())
        self.assertTrue(capped.truncated.any())
        config = self.config
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.joblib'
            joblib.dump(dict(schema_version=SCHEMA, config=config,
                state_dict={k: v.detach().numpy().copy() for k, v in m.state_dict().items()}), path)
            loaded, _, _ = load_model(path)
            b = self.batch
            for x, y in zip(m(b.value_indices, b.fixations, b.lengths), loaded(b.value_indices, b.fixations, b.lengths)):
                torch.testing.assert_close(x, y, atol=0., rtol=0.)


if __name__ == '__main__':
    unittest.main()
