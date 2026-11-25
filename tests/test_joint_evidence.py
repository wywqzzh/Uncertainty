"""First-passage trajectory reconstruction and contrast aggregation."""

from copy import deepcopy
import unittest

import numpy as np
from scipy.integrate import quad
import torch

from uncertainty.bayesian_dynamic_decision import TrialTensors
from uncertainty.task import make_geometry, prepare_trials
from scripts.descriptive.bayesian_dynamic_decision.common import BELIEF
from scripts.descriptive.bayesian_dynamic_decision.race.common import build_model
from scripts.descriptive.bayesian_dynamic_decision.race.evidence import inferred_paths
from scripts.descriptive.bayesian_dynamic_decision.race.joint.evidence import (
    aligned_terms, bridge_distance, mean_trial_drift, posterior_paths, summarize, summarize_drift,
)


class JointEvidenceTests(unittest.TestCase):
    def test_bridge_matches_killed_density_and_first_hit_integrals(self):
        def kernel(a, b, time):
            return np.exp(-.5 * (b - a)**2 / time) * (-np.expm1(-2 * a * b / time)) / np.sqrt(2 * np.pi * time)

        def hit(a, time):
            return a * np.exp(-.5 * a*a / time) / np.sqrt(2 * np.pi * time**3)

        for a, b, duration, elapsed in [(2, 3, 1, .3), (1, .1, 1, .5), (.3, 0, 1, .5), (2, 0, .8, .6)]:
            density = (lambda z, t: kernel(z, b, t)) if b else hit
            normalizer = density(a, duration)
            expected = quad(lambda z: z * kernel(a, z, elapsed) * density(z, duration - elapsed) / normalizer, 0, np.inf)[0]
            self.assertAlmostEqual(float(bridge_distance(np.array(a), np.array(b), duration, elapsed)), expected, places=10)
            self.assertEqual(float(bridge_distance(a, b, duration, 0)), a)
            self.assertEqual(float(bridge_distance(a, b, duration, duration)), b)

    def test_posterior_sampling_matches_smoother_including_zero_fixations(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        geometry = make_geometry(1., layout='bhv')
        config = dict(model=dict(belief=dict(deepcopy(BELIEF), memory_retention=.99), race_variant='F8-8-forgetting',
            adaptive_race=dict(grid_size=193, max_distance=40., quadrature_order=48)),
            training=dict(gamma_lambda=.01))
        model = build_model(config, geometry)
        with torch.no_grad():
            model.drift_head.weight.uniform_(-.1, .1)
        trials = prepare_trials([dict(trial_id=i, node_values=np.resize(np.arange(1, 7), 14),
            fixation_seq=seq, chosen_path=geometry.paths[i], optimal_path=geometry.paths[0])
            for i, seq in enumerate(([1, 3], [2], []))], geometry)
        batch = TrialTensors.from_trials(trials, geometry, range(1, 7))
        paths = posterior_paths(model, batch, draws=4096, seed=2026)
        second = posterior_paths(model, batch, draws=4096, seed=2026)
        for key in paths:
            np.testing.assert_array_equal(paths[key], second[key])
        expected = inferred_paths(model, batch)
        boundary = float(model.boundary)
        for i, length in enumerate(batch.lengths.tolist()):
            values = boundary - paths['distance'][i, :, :length + 2].mean(0)
            np.testing.assert_allclose(values, expected['evidence'][i, :length + 2], atol=.08, rtol=0.)
            self.assertAlmostEqual(paths['duration'][i].mean(), expected['times'][i, length + 1] - length, places=3)
        num, weight = aligned_terms(paths, boundary, np.array([-1., -.5, 0.]), 'stop')
        np.testing.assert_allclose(num[:, -1, 0], 1., atol=1e-7)
        np.testing.assert_array_equal(weight[:, -1], 1.)
        self.assertTrue(np.isfinite(num).all())
        # Hit time remains a distribution; no trajectory ends at its posterior mean.
        self.assertTrue((paths['duration'].std(1) > .01).all())

    def test_alignment_never_extends_past_stop_or_before_onset(self):
        paths = dict(distance=np.array([[[[2.]*8, [0.]+[1.]*7]]]), duration=np.array([[.5]]),
                     lengths=np.array([0]), choices=np.array([0]), truncated=np.array([False]))
        grid = np.array([0., .25, .5, .75])
        num, weight = aligned_terms(paths, 2., grid, 'onset')
        np.testing.assert_array_equal(weight, [[1., 1., 1., 0.]])
        self.assertEqual(num[0, 0, 0], 0.)
        self.assertEqual(num[0, 2, 0], 1.)
        table = summarize(num, weight, grid, 'onset', 'Simulated')
        self.assertTrue(table[table.x == .75]['mean'].isna().all())
        paths['truncated'][0] = True
        _, weight = aligned_terms(paths, 2., grid, 'onset')
        self.assertEqual(weight.sum(), 0.)

    def test_stopped_process_keeps_terminal_values_and_a_fixed_cohort(self):
        distances = np.array([[[[2.]*8, [0.]+[1.]*7]],
                              [[[2.]*8, [1.]*7+[0.]]]])
        paths = dict(distance=distances, duration=np.array([[.2], [.8]]),
                     lengths=np.array([0, 0]), choices=np.array([0, 7]), truncated=np.array([False, False]))
        grid = np.array([0., .5, 1., 2.])
        num, weight = aligned_terms(paths, 2., grid, 'stopped')
        np.testing.assert_array_equal(weight, np.ones((2, 4)))
        np.testing.assert_array_equal(num[:, 0], 0.)
        np.testing.assert_array_equal(num[:, 2:, 0], 1.)
        np.testing.assert_array_equal(num[:, 2:, 1], .5)
        # The early finisher remains at its bound while the other trial runs.
        self.assertEqual(num[0, 1, 0], 1.)
        paths['truncated'][1] = True
        num, weight = aligned_terms(paths, 2., grid, 'stopped')
        np.testing.assert_array_equal(weight[1], 0.)
        table = summarize(num, weight, grid, 'stopped', 'Simulated')
        self.assertTrue((table.tasks == 1).all())
        self.assertEqual(table[(table.signal == 'Chosen') & (table.x == 2.)]['mean'].iloc[0], 1.)

    def test_drift_averages_partial_intervals_before_posterior_draws(self):
        drift = np.full((2, 3, 8), np.nan)
        drift[0, 0] = 2.
        drift[0, 1] = 6.
        drift[1, 0] = -3.
        result = mean_trial_drift(drift, np.array([1, 0]), np.array([[.25, .75], [.1, .9]]), np.array([0, 7]))
        expected = np.mean([(2 + 6 * .25) / 1.25, (2 + 6 * .75) / 1.75])
        np.testing.assert_allclose(result, [[expected, expected], [-3., -3.]])
        # Average ratios, not a single trajectory ending at mean hit time.
        self.assertNotAlmostEqual(expected, (2 + 6 * .5) / 1.5)
        table = summarize_drift(np.tile([2., -1.], (20, 1)), np.ones(20), 'Simulated', 4., 2026)
        np.testing.assert_array_equal(table['mean'], [2., -1.])
        np.testing.assert_array_equal(table.ci_low, [2., -1.])
        np.testing.assert_array_equal(table.ci_high, [2., -1.])


if __name__ == '__main__':
    unittest.main()
