"""Trial-level checks for closed-loop behavior in Figure 3."""

import unittest

import numpy as np

from scripts.analysis.figure3.step2_behavior_performance import measure


class ClosedLoopBehaviorTests(unittest.TestCase):
    paths = np.array(
        [
            [1, 3, 7],
            [1, 3, 8],
            [1, 4, 9],
            [1, 4, 10],
            [2, 5, 11],
            [2, 5, 12],
            [2, 6, 13],
            [2, 6, 14],
        ]
    )
    # Path 1 scores 18. Paths 2 and 3 tie for second at 13.
    rewards = np.array([[6, 1, 6, 1, 1, 1, 6, 1, 6, 1, 1, 1, 1, 1]])

    def test_multiple_draws_revisits_tied_children_and_padding(self):
        gaze = np.array([[[1, 1, 3, 7, 3, 8, 1, 4]], [[1, 4, 2, 5, 11, -1, -1, -1]]])
        visits, hits, totals = measure(
            gaze, np.array([[8], [5]]), np.array([[0], [2]]), self.rewards, self.paths
        )
        np.testing.assert_array_equal(visits, [[7], [5]])
        # Eligible moves: 1->3 and 3->7, then 1->4 in the independent second draw.
        # Both pairs under 2 and 5 have tied rewards.
        np.testing.assert_array_equal(hits[0, :3], [1, 2, 2])
        np.testing.assert_array_equal(totals[0], [2, 2, 3, 14])

    def test_coverage_counts_shared_nodes_once_per_path(self):
        gaze = np.array([[[1, 3, 7, 3], [1, 3, 7, 3]]])
        visits, hits, totals = measure(
            gaze, np.array([[4, 0]]), np.array([[1, 7]]), self.rewards.repeat(2, axis=0), self.paths
        )
        np.testing.assert_array_equal(visits, [[4, 0]])
        # Optimal path has 3 nodes. The remaining paths cover 2 + 1 + 1 nodes.
        np.testing.assert_array_equal(hits, [[0, 1, 2, 17], [0, 0, 0, 0]])
        np.testing.assert_array_equal(totals[:, 2], [2, 0])

    def test_ambiguous_optimum_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unique optimal"):
            measure(
                np.array([[[1]]]),
                np.array([[1]]),
                np.array([[1]]),
                np.ones_like(self.rewards),
                self.paths,
            )


class BranchSearchTests(unittest.TestCase):
    def test_descent_shares_and_two_sided_coverage(self):
        from scripts.analysis.figure3.step3_branch_exploration import measures

        # First trajectory skips L2, then crosses to the other subtree.
        # The next one has a tied L2 pair, and the last one never leaves the centre.
        gaze = np.array([[[1, 1, 7, 5, 11, -1], [3, 7, 9, -1, -1, -1], [-1] * 6]])
        rewards = ClosedLoopBehaviorTests.rewards.repeat(3, axis=0)
        rewards[1, 2:4] = 2
        result = measures(gaze, np.array([[5, 3, 0]]), rewards, ClosedLoopBehaviorTests.paths)
        np.testing.assert_equal(result["grouped_l1"].sum((0, 1, 2)), [1, 1])
        np.testing.assert_equal(result["grouped_l2"].sum((0, 1, 2)), [2, 2])
        np.testing.assert_allclose(result["relative_l1"][0, :, 0], [2 / 3, 1 / 3])
        np.testing.assert_equal(result["relative_l2"][1].sum(), 0)
        np.testing.assert_equal(result["both_contrast"][:, 0], [[1, 1], [0, 1], [0, 1]])
        np.testing.assert_equal(result["both_length"][0, 1], [1, 1])
        np.testing.assert_equal(result["both_length"][1, 1], [0, 1])

    def test_first_level_reward_pairs_are_pooled_before_rates(self):
        from scripts.analysis.figure3.step3_branch_exploration import measures

        rewards = ClosedLoopBehaviorTests.rewards.repeat(6, axis=0)
        rewards[:, 0] = np.arange(1, 7)
        gaze = np.array([[[1, target] for target in (2, 5, 3, 6, 7, 4)]])
        stats = measures(gaze, np.full((1, 6), 2), rewards, ClosedLoopBehaviorTests.paths)
        np.testing.assert_equal(stats["grouped_l1"].sum((0, 1)), [[0, 2], [1, 2], [2, 2]])
