"""Posterior evidence, winner selection and variable-length averaging."""

import math
import unittest
from copy import deepcopy

import numpy as np
import torch
from scipy.integrate import quad
from scipy.special import ndtr

from analysis.evidence.distributions import (
    chosen_simulation,
    group_labels,
    inferred_evidence,
    length_groups,
    trajectory_means,
)
from uncertainty.data.datasets import BELIEF
from uncertainty.data.tensors import TrialTensors
from uncertainty.models.race_snapshot import build_model
from uncertainty.simulation.diffusion import BoundarySimulation
from uncertainty.task import make_geometry, prepare_trials


def survival(a, v, u):
    return ndtr((a - v * u) / np.sqrt(u)) - np.exp(2 * v * a) * ndtr(-(a + v * u) / np.sqrt(u))


class EvidenceByLengthTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1234)
        self.geometry = make_geometry(1.0, layout='bhv')
        config = dict(
            model=dict(
                belief=dict(deepcopy(BELIEF), memory_retention=0.99),
                race_variant='F8-8-forgetting',
                adaptive_race=dict(grid_size=65, max_distance=12.0, quadrature_order=48),
            ),
            training=dict(gamma_lambda=0.01),
        )
        self.model = build_model(config, self.geometry)
        with torch.no_grad():
            self.model.raw_boundary.fill_(math.log(math.expm1(1.5)))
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

    def test_zero_fixation_time_matches_independent_first_passage_integral(self):
        batch = self.batch.select(slice(2, 3))
        result = inferred_evidence(self.model, batch)
        boundary = float(self.model.boundary.detach())

        def winner(u):
            f = boundary / math.sqrt(2 * math.pi * u**3) * math.exp(-0.5 * (boundary - 0.25 * u) ** 2 / u)
            return f * survival(boundary, 0.25, u) ** 7

        expected = (
            quad(lambda u: u * winner(u), 0, 1, epsabs=1e-12)[0] / quad(winner, 0, 1, epsabs=1e-12)[0]
        )
        self.assertAlmostEqual(result['times'][0, 1], expected, places=7)
        np.testing.assert_array_equal(result['evidence'][0, :2], [0.0, boundary])
        self.assertTrue(np.isnan(result['evidence'][0, 2:]).all())

    def test_smoothed_endpoints_match_direct_joint_probability_enumeration(self):
        result = inferred_evidence(self.model, self.batch.select(slice(0, 1)))
        solver = self.model.race
        a = solver.grid.numpy()
        weights = solver.spatial_weights.numpy()
        u, wu = solver.times.numpy(), solver.weights.numpy()
        boundary = float(self.model.boundary.detach())
        initial = np.exp(-0.5 * (a - boundary + 0.25) ** 2) * (-np.expm1(-2 * boundary * a)) * weights
        initial /= initial.sum()
        kernel = np.exp(-0.5 * (a[None] - a[:, None] + 0.125) ** 2)
        kernel *= -np.expm1(-2 * a[:, None] * a[None])
        kernel *= weights[None] / math.sqrt(2 * math.pi)
        kernel *= np.divide(
            survival(a, 0.125, 1.0), kernel.sum(1), out=np.zeros(len(a)), where=kernel.sum(1) > 0
        )[:, None]
        terminal_mass = initial @ kernel
        terminal_mass /= terminal_mass.sum()
        q = (terminal_mass[:, None] * survival(a[:, None], 0.125, u[None])).sum(0)
        density = a[:, None] / np.sqrt(2 * math.pi * u[None] ** 3)
        density *= np.exp(-0.5 * (a[:, None] - 0.125 * u[None]) ** 2 / u[None])
        terminal_likelihood = (density * q[None] ** 7 * wu[None]).sum(1)
        joint = initial[:, None] * kernel * terminal_likelihood[None]
        joint /= joint.sum()
        expected = [((boundary - a)[:, None] * joint).sum(), ((boundary - a)[None] * joint).sum()]
        np.testing.assert_allclose(result['evidence'][0, 1:3], expected, rtol=1e-12, atol=1e-12)

    def test_padding_is_ignored_and_all_terminal_endpoints_equal_boundary(self):
        result = inferred_evidence(self.model, self.batch)
        padding = self.batch.fixations.clone()
        padding[torch.arange(2)[None] >= self.batch.lengths[:, None]] = 14
        changed = inferred_evidence(
            self.model,
            TrialTensors(self.batch.value_indices, padding, self.batch.lengths, self.batch.choices),
        )
        np.testing.assert_array_equal(result['evidence'], changed['evidence'])
        for i, length in enumerate(result['lengths']):
            self.assertAlmostEqual(result['evidence'][i, length + 1], float(self.model.boundary.detach()))
            self.assertTrue((np.diff(result['times'][i, : length + 2]) > 0).all())

    def test_equal_fixation_counts_are_never_split_across_groups(self):
        np.testing.assert_array_equal(length_groups(np.array([0, 1, 2, 2, 3, 4, 5])), [0, 0, 1, 1, 1, 2, 2])
        self.assertEqual(group_labels(5), ['0-1', '2-3', '4-5'])
        self.assertEqual(group_labels(6), ['0-1', '2-3', '4-5', '6-7'])

    def test_stopped_trials_are_not_carried_forward_and_progress_preserves_cohort(self):
        trajectories = dict(
            lengths=np.array([2, 3]),
            truncated=np.array([False, False]),
            times=np.array([[0.0, 0.5, 1.0, 2.0, np.nan], [0.0, 0.5, 1.0, 2.0, 3.0]]),
            evidence=np.array([[0.0, 0.5, 1.0, 2.0, np.nan], [0.0, 1.0, 2.0, 3.0, 4.0]]),
        )
        time = trajectory_means(trajectories, group_labels(3), progress=False, seed=-1)
        row = time[(time.group == '2-3') & (time.x == 2.5)].iloc[0]
        self.assertEqual(row.n, 1)
        self.assertEqual(row['mean'], 3.5)
        progress = trajectory_means(trajectories, group_labels(3), progress=True, seed=-1)
        row = progress[(progress.group == '2-3') & (progress.x == 0.5)].iloc[0]
        self.assertEqual(row.n, 2)
        self.assertEqual(row['mean'], 1.75)

    def test_simulation_uses_the_selected_path_not_the_largest_intermediate_evidence(self):
        evidence = np.array([[[0.2, 0.8], [1.0, 0.5]]])
        simulation = BoundarySimulation(
            fixations=np.array([[1]]),
            lengths=np.array([1]),
            choices=np.array([0]),
            truncated=np.array([False]),
            evidence=evidence,
            decision_times=np.array([[1.0, 1.5]]),
            beliefs=np.empty((1, 2, 14, 6)),
            boundaries=np.ones((1, 2)),
        )
        result = chosen_simulation(simulation)
        np.testing.assert_array_equal(result['evidence'], [[0.0, 0.2, 1.0]])
        np.testing.assert_array_equal(result['times'], [[0.0, 1.0, 1.5]])


if __name__ == '__main__':
    unittest.main()
