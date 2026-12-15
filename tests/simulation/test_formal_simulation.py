from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch

from uncertainty.models.tree_search import TARGETS, build_choices, history_logp
from uncertainty.simulation.formal import (
    first_gaze_distribution,
    simulate_belief,
    simulate_tree,
    validate_draws,
)


class TestFormalSimulation(TestCase):
    def test_equal_condition_first_gaze(self):
        first = first_gaze_distribution(
            [
                SimpleNamespace(lengths=np.array([0, 1]), fixations=np.array([[-1], [2]])),
                SimpleNamespace(lengths=np.array([1, 1, 1]), fixations=np.array([[1], [1], [1]])),
            ]
        )
        np.testing.assert_array_equal(first, [0.5, 0.5] + [0] * 12)

    def test_history_generated_from_own_prefix(self):
        rng = np.random.default_rng(44)
        state = dict(baseline=rng.normal(size=TARGETS.shape), history=np.array([0.8, 1.5, -2, 0.6]))
        lengths = np.array([0, 1, 2, 6, 9])
        first = np.eye(14)[3]
        a = simulate_tree(state, first, lengths, 8, 78)
        b = simulate_tree(state, first, lengths, 8, 78)
        validate_draws(a, observed_lengths=lengths)
        np.testing.assert_array_equal(a['fixations'], b['fixations'])
        np.testing.assert_array_equal(a['fixations'][:, 1:, 0], 4)
        # Independent slow replay of every draw using the fitting-time design matrix.
        rng = np.random.default_rng(78)
        flat = a['fixations'].reshape(-1, 9)
        horizons = a['lengths'].ravel()
        rng.choice(np.arange(1, 15), size=(horizons > 0).sum(), p=first)
        for t in range(1, 9):
            for seq in flat[horizons > t]:
                event = build_choices([seq[: t + 1]])
                p = np.exp(history_logp(event, state['baseline'], state['history'])[-1])
                self.assertEqual(seq[t], event.targets[-1, np.searchsorted(p.cumsum(), rng.random())])

    def test_empty_tree_sequences(self):
        data = simulate_tree({}, np.full(14, 1 / 14), np.zeros(3, dtype=int), 4, 1)
        self.assertEqual(data['fixations'].shape, (4, 3, 0))
        validate_draws(data, observed_lengths=np.zeros(3, dtype=int))

    def test_belief_stops_before_first_at_cap_and_after_cap(self):
        class Policy:
            def states(self, values, previous, active, draws, condition, initial):
                return values[:, None, None, :], None

            def readout(self, b, previous, t, condition):
                horizon = b[:, 0, 0]
                stop = torch.stack((t < horizon, t >= horizon), -1)[:, None].double().log()
                gaze = torch.nn.functional.one_hot((previous + 1) % 14, 14)[:, None].double().log()
                choice = torch.nn.functional.one_hot(horizon, 8)[:, None].double().log()
                return gaze, stop, choice

        values = torch.tensor([[0], [2], [3], [4]])
        result = simulate_belief(Policy(), values, 0, 3, 77, 3)
        validate_draws(result)
        np.testing.assert_array_equal(result['lengths'], np.tile([0, 2, 3, 3], (3, 1)))
        np.testing.assert_array_equal(result['choice'], np.tile([0, 2, 3, -1], (3, 1)))
        np.testing.assert_array_equal(result['truncated'], np.tile([False, False, False, True], (3, 1)))
        np.testing.assert_array_equal(result['fixations'][0, 1], [2, 4, -1])
