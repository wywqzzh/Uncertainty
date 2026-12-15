"""Small hand-computable examples for the seven observable measures."""

import unittest

import numpy as np

from analysis.comparison.behavior.compare import COLUMNS, COMPARISONS, summarize
from analysis.comparison.behavior.metrics import MODELS, statistics, stop_standardization


def examples(sequences, rewards, choices):
    lengths = np.array([len(s) for s in sequences])
    fix = np.full((len(sequences), lengths.max(initial=0)), -1, dtype=int)
    for i, nodes in enumerate(sequences):
        fix[i, : len(nodes)] = nodes
    return statistics(
        np.broadcast_to(rewards, (len(sequences), 14)), fix, lengths, np.asarray(choices), horizon=30
    )


class BehaviorTests(unittest.TestCase):
    def test_four_families_are_scored_separately(self):
        ids = np.array(MODELS[1:])
        values = np.broadcast_to(ids[None, :, None], (2, 12, len(COLUMNS)))
        scores = summarize(values)
        for label, mean in (("4-6", 5), ("8-10", 9), ("11-13", 12), ("14-16", 15)):
            np.testing.assert_allclose(scores[label]["seven_mean"], mean)
        for sampled, expected in (("11", "14"), ("12", "15"), ("13", "16")):
            self.assertIn((sampled, expected), COMPARISONS)
            np.testing.assert_allclose(scores[expected]["seven_mean"], int(expected))

    def test_empty_ties_revisits_and_padding(self):
        stats = examples([[], [1, 1, 3, 1]], np.ones(14), [0, 1])
        np.testing.assert_array_equal(stats["hist"][:4], [1, 0, 0, 1])
        np.testing.assert_array_equal(stats["optimal"], [2, 2])
        self.assertEqual(stats["better_leaf"].sum(), 0)
        self.assertEqual(stats["stop"][0, 0, 0], 1)
        self.assertEqual(stats["stop"][1, 0, 0], 2)
        self.assertEqual(stats["stop"][1].sum(), 5)
        self.assertEqual(stats["descent"][1].sum(), 2)

    def test_leaf_choice_uses_the_chosen_branch(self):
        values = np.ones(14)
        values[6:8] = [2, 6]
        stats = examples([[9], [7], [8], [7, 8], [9]], values, [1, 1, 0, 1, 3])
        np.testing.assert_array_equal(stats["better_leaf"], [[1, 1, 1], [1, 2, 1]])
        # The last trial has tied leaves but is still eligible for unseen choice.
        np.testing.assert_array_equal(stats["unseen_choice"][:, [0, 1, 5]], np.ones((2, 3)))

    def test_sibling_first_hit_and_eligibility(self):
        stats = examples(
            [[7, 8, 7, 8], [7, 3, 8, 7], [8, 3, 4, 7], [8, 7], [14, 2, 6, 3, 13]], np.ones(14), [3] * 5
        )
        np.testing.assert_array_equal(stats["sibling"], [1, 2, 4])

    def test_transitions_and_causal_completion(self):
        values = np.ones(14)
        values[[6, 7]] = [2, 6]
        stats = examples([[1, 7, 8, 3, 9]], values, [0])
        # At step four the two paths become complete together, with totals 4 and 8.
        self.assertEqual(stats["stop"][1, 3, 0], 1)
        self.assertEqual(stats["stop"][1, 4, 8], 1)
        self.assertEqual(stats["stop"][0, 5, 8], 1)
        self.assertEqual(stats["regret"][0], 4)
        np.testing.assert_array_equal(stats["descent"][:, 0], [1, 1])
        np.testing.assert_array_equal(stats["descent"][:, 6], [0, 1])

    def test_identical_step_weights(self):
        obs = np.zeros((2, 3, 19), dtype=int)
        for r in (0, 5, 10, 13):
            obs[1, :, r] = [3, 1, 4]
            obs[0, :, r] = [0, 1, 3]
        sim = obs.copy()
        sim[1, :, 0] = [1, 3, 0]
        sim[0, :, 0] = [1, 0, 0]
        rate, _, weight = stop_standardization([{"stop": obs}, {"stop": sim}])
        np.testing.assert_allclose(weight, [0.75, 0.25, 0])
        np.testing.assert_allclose(rate[0], [0.25] * 4)
        np.testing.assert_allclose(rate[1], [0.75, 0.25, 0.25, 0.25])
