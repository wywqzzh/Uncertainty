"""Conditional competing-path evidence and event-aligned task averages."""

import math
import unittest
from copy import deepcopy

import numpy as np
import torch
from scipy.integrate import quad
from scipy.special import ndtr

from analysis.evidence.distributions import (
    aligned_summary,
    inferred_evidence,
    inferred_paths,
    path_signals,
    terminal_statistics,
)
from uncertainty.data.datasets import BELIEF
from uncertainty.data.tensors import TrialTensors
from uncertainty.models.race_snapshot import build_model
from uncertainty.task import make_geometry, prepare_trials


def survival(a, v, u):
    return ndtr((a - v * u) / np.sqrt(u)) - np.exp(2 * v * a) * ndtr(-(a + v * u) / np.sqrt(u))


class EvidenceByContrastTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1234)
        geometry = make_geometry(1.0, layout='bhv')
        config = dict(
            model=dict(
                belief=dict(deepcopy(BELIEF), memory_retention=0.99),
                race_variant='F8-8-forgetting',
                adaptive_race=dict(grid_size=65, max_distance=12.0, quadrature_order=48),
            ),
            training=dict(gamma_lambda=0.01),
        )
        self.model = build_model(config, geometry)
        with torch.no_grad():
            self.model.raw_boundary.fill_(math.log(math.expm1(1.5)))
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
        self.batch = TrialTensors.from_trials(trials, geometry, range(1, 7))

    def test_chosen_projection_matches_existing_smoother(self):
        paths = inferred_paths(self.model, self.batch)
        chosen = path_signals(paths['evidence'], paths['choices'])[..., 0]
        original = inferred_evidence(self.model, self.batch)
        np.testing.assert_allclose(chosen, original['evidence'], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(paths['times'], original['times'], atol=1e-12, rtol=1e-12)

    def test_nonwinning_endpoint_matches_independent_killed_density_integral(self):
        boundary, choice, loser = 1.5, 2, 5
        drift = np.linspace(-0.2, 0.4, 8)
        _, duration, endpoint = terminal_statistics(
            self.model.race,
            torch.ones((1, 8, 1), dtype=torch.float64),
            torch.tensor(drift[None]),
            torch.tensor([boundary]),
            torch.tensor([choice]),
        )

        def hit(u):
            return (
                boundary
                / math.sqrt(2 * math.pi * u**3)
                * math.exp(-0.5 * (boundary - drift[choice] * u) ** 2 / u)
            )

        def others(u, omitted=()):
            return np.prod(
                [survival(boundary, v, u) for p, v in enumerate(drift) if p not in (choice, *omitted)]
            )

        def distance_moment(u):
            def density(b):
                first = math.exp(-0.5 * (b - boundary + drift[loser] * u) ** 2 / u)
                image = math.exp(
                    2 * drift[loser] * boundary - 0.5 * (b + boundary + drift[loser] * u) ** 2 / u
                )
                return b * (first - image) / math.sqrt(2 * math.pi * u)

            return quad(density, 0.0, np.inf, epsabs=1e-10)[0]

        probability = quad(lambda u: hit(u) * others(u), 0.0, 1.0, epsabs=1e-11)[0]
        expected_distance = (
            quad(lambda u: hit(u) * others(u, (loser,)) * distance_moment(u), 0.0, 1.0, epsabs=1e-10)[0]
            / probability
        )
        expected_time = quad(lambda u: u * hit(u) * others(u), 0.0, 1.0, epsabs=1e-11)[0] / probability
        self.assertAlmostEqual(float(-endpoint[0, loser]), expected_distance, places=7)
        self.assertAlmostEqual(float(duration[0]), expected_time, places=7)
        self.assertEqual(float(endpoint[0, choice]), 0.0)

    def test_nonwinning_smoothed_states_match_dense_joint_enumeration(self):
        result = inferred_paths(self.model, self.batch.select(slice(0, 1)))
        solver = self.model.race
        a, w = solver.grid.numpy(), solver.spatial_weights.numpy()
        u, wu = solver.times.numpy(), solver.weights.numpy()
        boundary = float(self.model.boundary.detach())
        initial = np.exp(-0.5 * (a - boundary + 0.25) ** 2) * (-np.expm1(-2 * boundary * a)) * w
        initial /= initial.sum()
        kernel = np.exp(-0.5 * (a[None] - a[:, None] + 0.125) ** 2)
        kernel *= -np.expm1(-2 * a[:, None] * a[None])
        kernel *= w[None] / math.sqrt(2 * math.pi)
        kernel *= np.divide(
            survival(a, 0.125, 1.0), kernel.sum(1), out=np.zeros(len(a)), where=kernel.sum(1) > 0
        )[:, None]
        terminal = initial @ kernel
        terminal /= terminal.sum()
        q = (terminal[:, None] * survival(a[:, None], 0.125, u[None])).sum(0)
        density = a[:, None] / np.sqrt(2 * math.pi * u[None] ** 3)
        density *= np.exp(-0.5 * (a[:, None] - 0.125 * u[None]) ** 2 / u[None])
        f = (terminal[:, None] * density).sum(0)
        message = (survival(a[:, None], 0.125, u[None]) * f[None] * q[None] ** 6 * wu[None]).sum(1)
        joint = initial[:, None] * kernel * message[None]
        joint /= joint.sum()
        expected = [((boundary - a)[:, None] * joint).sum(), ((boundary - a)[None] * joint).sum()]
        np.testing.assert_allclose(result['evidence'][0, 1:3, 1], expected, rtol=1e-12, atol=1e-12)

    def test_padding_zero_fixations_and_separate_batches(self):
        result = inferred_paths(self.model, self.batch)
        padding = self.batch.fixations.clone()
        padding[torch.arange(2)[None] >= self.batch.lengths[:, None]] = 14
        changed = inferred_paths(
            self.model,
            TrialTensors(self.batch.value_indices, padding, self.batch.lengths, self.batch.choices),
        )
        np.testing.assert_array_equal(result['evidence'], changed['evidence'])
        for i, length in enumerate(result['lengths']):
            single = inferred_paths(self.model, self.batch.select(slice(i, i + 1)))
            np.testing.assert_allclose(result['evidence'][i], single['evidence'][0], rtol=1e-12, atol=1e-12)
            terminal = result['evidence'][i, length + 1]
            self.assertAlmostEqual(terminal[result['choices'][i]], float(self.model.boundary.detach()))
            self.assertTrue((terminal <= float(self.model.boundary.detach())).all())

    def test_final_path_identity_and_unchosen_mean(self):
        evidence = np.array([[[0.2, 0.8, 0.5], [1.0, 0.5, 0.1]]])
        result = path_signals(evidence, np.array([0]))
        np.testing.assert_allclose(result, [[[0.2, 0.65], [1.0, 0.3]]])

    def test_alignment_support_and_task_clustered_sem(self):
        evidence = np.zeros((2, 3, 8))
        evidence[0, 1], evidence[1, 1], evidence[1, 2] = 1.0, 0.5, 1.0
        runs = dict(
            evidence=evidence,
            times=np.array([[0.0, 1.0, np.nan], [0.0, 1.0, 2.0]]),
            lengths=np.array([0, 1]),
            choices=np.array([0, 0]),
            truncated=np.zeros(2, dtype=bool),
        )
        axis = np.arange(4.0)
        one = aligned_summary([runs], 1.0, axis, 'onset')
        repeated = aligned_summary([runs] * 3, 1.0, axis, 'onset')
        np.testing.assert_allclose(one['mean'], repeated['mean'])
        np.testing.assert_allclose(one['sem'], repeated['sem'])
        row = one[(one.signal == 'Chosen') & (one.x == 1.0)].iloc[0]
        self.assertEqual(row['mean'], 0.75)
        self.assertEqual(row['sem'], 0.25)
        self.assertEqual(one[(one.signal == 'Chosen') & (one.x == 3.0)].iloc[0].tasks, 0)
        stop = aligned_summary([runs], 1.0, np.arange(-2.0, 1.0), 'stop')
        row = stop[(stop.signal == 'Chosen') & (stop.x == 0.0)].iloc[0]
        self.assertEqual(row['mean'], 1.0)
        self.assertEqual(row.tasks, 2)
        runs['truncated'][0] = True
        excluded = aligned_summary([runs], 1.0, axis, 'onset')
        self.assertEqual(excluded[(excluded.signal == 'Chosen') & (excluded.x == 0.0)].iloc[0].tasks, 1)


if __name__ == '__main__':
    unittest.main()
