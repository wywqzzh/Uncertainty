"""First-passage trajectory reconstruction and contrast aggregation."""

import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.integrate import quad

from analysis.evidence.distributions import inferred_paths
from analysis.evidence.evidence import (
    aligned_terms,
    bridge_distance,
    mean_trial_drift,
    posterior_paths,
    summarize,
    summarize_drift,
)
from uncertainty.data.datasets import BELIEF, TrialTensors
from uncertainty.models.diffusion import build_model
from uncertainty.simulation.diffusion import (
    BoundarySimulation,
    load_state,
    save_state,
    state_path,
)
from uncertainty.task import make_geometry, prepare_trials


class JointEvidenceTests(unittest.TestCase):
    def test_simulation_roundtrip_without_pickled_classes(self):
        simulation = BoundarySimulation(
            np.array([[3, -1]]),
            np.array([1]),
            np.array([0]),
            np.array([False]),
            np.array([np.nan, 0.125]),
            np.array([1.3]),
            np.array([0.1], dtype=np.float32),
            np.array([1.5]),
        )
        with TemporaryDirectory() as d:
            target = state_path(Path(d) / 'trajectory.joblib', 1234)
            self.assertEqual(target.parent, Path(d).resolve())
            save_state(target, simulation)
            restored = load_state(target)
            for key, expected in vars(simulation).items():
                actual = getattr(restored, key)
                self.assertEqual(actual.dtype, expected.dtype)
                self.assertEqual(actual.shape, expected.shape)
                self.assertEqual(actual.tobytes(), expected.tobytes())
            with self.assertRaises(FileExistsError):
                save_state(target, simulation)
            np.savez(target, schema=2)
            with self.assertRaisesRegex(ValueError, 'schema'):
                load_state(target)

    def test_bridge_matches_killed_density_and_first_hit_integrals(self):
        def kernel(a, b, time):
            return (
                np.exp(-0.5 * (b - a) ** 2 / time)
                * (-np.expm1(-2 * a * b / time))
                / np.sqrt(2 * np.pi * time)
            )

        def hit(a, time):
            return a * np.exp(-0.5 * a * a / time) / np.sqrt(2 * np.pi * time**3)

        for a, b, duration, elapsed in [
            (2, 3, 1, 0.3),
            (1, 0.1, 1, 0.5),
            (0.3, 0, 1, 0.5),
            (2, 0, 0.8, 0.6),
        ]:
            density = (lambda z, t: kernel(z, b, t)) if b else hit
            normalizer = density(a, duration)
            expected = quad(
                lambda z: z * kernel(a, z, elapsed) * density(z, duration - elapsed) / normalizer,
                0,
                np.inf,
            )[0]
            self.assertAlmostEqual(
                float(bridge_distance(np.array(a), np.array(b), duration, elapsed)),
                expected,
                places=10,
            )
            self.assertEqual(float(bridge_distance(a, b, duration, 0)), a)
            self.assertEqual(float(bridge_distance(a, b, duration, duration)), b)

    def test_posterior_sampling_matches_smoother_including_zero_fixations(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        geometry = make_geometry(1.0, layout='bhv')
        config = dict(
            model=dict(
                belief=dict(deepcopy(BELIEF), memory_retention=0.99),
                race_variant='F8-8-forgetting',
                adaptive_race=dict(grid_size=193, max_distance=40.0, quadrature_order=48),
            ),
            training=dict(gamma_lambda=0.01),
        )
        model = build_model(config, geometry, joint=False)
        with torch.no_grad():
            model.drift_head.weight.uniform_(-0.1, 0.1)
        trials = prepare_trials(
            [
                dict(
                    trial_id=i,
                    node_values=np.resize(np.arange(1, 7), 14),
                    fixation_seq=seq,
                    chosen_path=geometry.paths[i],
                    optimal_path=geometry.paths[0],
                )
                for i, seq in enumerate(([1, 3], [2], []))
            ],
            geometry,
        )
        batch = TrialTensors.from_trials(trials, geometry, range(1, 7))
        paths = posterior_paths(model, batch, draws=4096, seed=2026)
        second = posterior_paths(model, batch, draws=4096, seed=2026)
        for key in paths:
            np.testing.assert_array_equal(paths[key], second[key])
        expected = inferred_paths(model, batch)
        boundary = float(model.boundary)
        for i, length in enumerate(batch.lengths.tolist()):
            values = boundary - paths['distance'][i, :, : length + 2].mean(0)
            np.testing.assert_allclose(
                values, expected['evidence'][i, : length + 2], atol=0.08, rtol=0.0
            )
            self.assertAlmostEqual(
                paths['duration'][i].mean(), expected['times'][i, length + 1] - length, places=3
            )
        num, weight = aligned_terms(paths, boundary, np.array([-1.0, -0.5, 0.0]), 'stop')
        np.testing.assert_allclose(num[:, -1, 0], 1.0, atol=1e-7)
        np.testing.assert_array_equal(weight[:, -1], 1.0)
        self.assertTrue(np.isfinite(num).all())
        # Hit time remains a distribution; no trajectory ends at its posterior mean.
        self.assertTrue((paths['duration'].std(1) > 0.01).all())

    def test_alignment_never_extends_past_stop_or_before_onset(self):
        paths = dict(
            distance=np.array([[[[2.0] * 8, [0.0] + [1.0] * 7]]]),
            duration=np.array([[0.5]]),
            lengths=np.array([0]),
            choices=np.array([0]),
            truncated=np.array([False]),
        )
        grid = np.array([0.0, 0.25, 0.5, 0.75])
        num, weight = aligned_terms(paths, 2.0, grid, 'onset')
        np.testing.assert_array_equal(weight, [[1.0, 1.0, 1.0, 0.0]])
        self.assertEqual(num[0, 0, 0], 0.0)
        self.assertEqual(num[0, 2, 0], 1.0)
        table = summarize(num, weight, grid, 'onset', 'Simulated')
        self.assertTrue(table[table.x == 0.75]['mean'].isna().all())
        paths['truncated'][0] = True
        _, weight = aligned_terms(paths, 2.0, grid, 'onset')
        self.assertEqual(weight.sum(), 0.0)

    def test_stopped_process_keeps_terminal_values_and_a_fixed_cohort(self):
        distances = np.array([[[[2.0] * 8, [0.0] + [1.0] * 7]], [[[2.0] * 8, [1.0] * 7 + [0.0]]]])
        paths = dict(
            distance=distances,
            duration=np.array([[0.2], [0.8]]),
            lengths=np.array([0, 0]),
            choices=np.array([0, 7]),
            truncated=np.array([False, False]),
        )
        grid = np.array([0.0, 0.5, 1.0, 2.0])
        num, weight = aligned_terms(paths, 2.0, grid, 'stopped')
        np.testing.assert_array_equal(weight, np.ones((2, 4)))
        np.testing.assert_array_equal(num[:, 0], 0.0)
        np.testing.assert_array_equal(num[:, 2:, 0], 1.0)
        np.testing.assert_array_equal(num[:, 2:, 1], 0.5)
        # The early finisher remains at its bound while the other trial runs.
        self.assertEqual(num[0, 1, 0], 1.0)
        paths['truncated'][1] = True
        num, weight = aligned_terms(paths, 2.0, grid, 'stopped')
        np.testing.assert_array_equal(weight[1], 0.0)
        table = summarize(num, weight, grid, 'stopped', 'Simulated')
        self.assertTrue((table.tasks == 1).all())
        self.assertEqual(table[(table.signal == 'Chosen') & (table.x == 2.0)]['mean'].iloc[0], 1.0)

    def test_drift_averages_partial_intervals_before_posterior_draws(self):
        drift = np.full((2, 3, 8), np.nan)
        drift[0, 0] = 2.0
        drift[0, 1] = 6.0
        drift[1, 0] = -3.0
        result = mean_trial_drift(
            drift, np.array([1, 0]), np.array([[0.25, 0.75], [0.1, 0.9]]), np.array([0, 7])
        )
        expected = np.mean([(2 + 6 * 0.25) / 1.25, (2 + 6 * 0.75) / 1.75])
        np.testing.assert_allclose(result, [[expected, expected], [-3.0, -3.0]])
        # Average ratios, not a single trajectory ending at mean hit time.
        self.assertNotAlmostEqual(expected, (2 + 6 * 0.5) / 1.5)
        table = summarize_drift(np.tile([2.0, -1.0], (20, 1)), np.ones(20), 'Simulated', 4.0, 2026)
        np.testing.assert_array_equal(table['mean'], [2.0, -1.0])
        np.testing.assert_array_equal(table.ci_low, [2.0, -1.0])
        np.testing.assert_array_equal(table.ci_high, [2.0, -1.0])


if __name__ == '__main__':
    unittest.main()
