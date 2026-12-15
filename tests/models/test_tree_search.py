import unittest

import numpy as np
from scipy.special import log_softmax, softmax

from uncertainty.models.tree_search import (
    FREE_PER_ROW,
    HISTORY_TERMS,
    N_ALTERNATIVES,
    N_STATIC,
    TARGETS,
    build_choices,
    clustered_covariance,
    coefficient_inference,
    fit_history,
    fit_static,
    history_logp,
    transition_counts,
    wald_test,
)


class TreeHistorySearchTest(unittest.TestCase):
    def test_prefix_history(self):
        data = build_choices([[1, 3, 7, 3, 8, 11], [], [2]])
        self.assertEqual(data.features.shape, (5, 13, len(HISTORY_TERMS)))
        np.testing.assert_array_equal(data.targets[np.arange(5), data.choice], [3, 7, 3, 8, 11])
        np.testing.assert_array_equal(data.step, [2, 3, 4, 5, 6])

        def feature(row, node, name):
            column = np.flatnonzero(data.targets[row] == node)[0]
            return data.features[row, column, HISTORY_TERMS.index(name)]

        # Before looking at node 7, node 8 is unvisited and its parent 3 is seen.
        self.assertEqual(feature(1, 8, "frontier"), 1)
        self.assertEqual(feature(1, 7, "recency"), 0)
        # On return to 3, 7 is a recent revisit and 8 is still at the frontier.
        self.assertEqual(feature(3, 7, "unvisited"), 0)
        self.assertEqual(feature(3, 7, "frontier"), 0)
        self.assertEqual(feature(3, 7, "recency"), 1)
        self.assertEqual(feature(3, 1, "recency"), 1 / 3)
        self.assertEqual(feature(3, 8, "frontier"), 1)
        self.assertEqual(feature(3, 11, "frontier"), 0)
        self.assertEqual(feature(3, 11, "coverage_switch"), 3 / 7)
        self.assertEqual(feature(3, 8, "coverage_switch"), 0)
        self.assertEqual(feature(0, 2, "frontier"), 0)

    def test_never_reads_future_fixations(self):
        a = build_choices([[1, 3, 7, 8]])
        b = build_choices([[1, 3, 7, 9, 10]])
        np.testing.assert_array_equal(a.features, b.features[:3])

    def test_initial_baseline_matches_smoothed_counts_including_empty_rows(self):
        counts = transition_counts(build_choices([[2, 5, 2, 6, 2, 6], [3, 7, 8, 7]]))
        self.assertEqual(counts[1, TARGETS[1].tolist().index(6)], 2)
        alpha = 0.5
        baseline, gradient = fit_static(counts, alpha)
        expected = (counts + alpha) / (counts + alpha).sum(axis=1, keepdims=True)
        np.testing.assert_allclose(softmax(baseline, axis=1), expected, atol=1e-9, rtol=0)
        np.testing.assert_array_equal(baseline[:, -1], 0)
        self.assertLess(gradient, 1e-9)

    def test_joint_fit_and_cluster_covariance_against_dense_design(self):
        rng = np.random.default_rng(1234)
        sequences = []
        for _ in range(28):
            sequence = [int(rng.integers(1, 15))]
            for _ in range(9):
                sequence.append(int(rng.choice(TARGETS[sequence[-1] - 1])))
            sequences.append(sequence)
        choices = build_choices(sequences)
        alpha = 0.5
        static, _ = fit_static(transition_counts(choices), alpha)
        baseline, weights, gradient = fit_history(choices, static, alpha)
        zero_history = history_logp(choices, static, np.zeros(len(HISTORY_TERMS)))
        np.testing.assert_allclose(zero_history, log_softmax(static, axis=1)[choices.current - 1])
        logp = history_logp(choices, baseline, weights)
        i = np.arange(len(choices.choice))
        self.assertLess(
            -logp[i, choices.choice].sum() - alpha * log_softmax(baseline, axis=1).sum(),
            -zero_history[i, choices.choice].sum() - alpha * log_softmax(static, axis=1).sum(),
        )
        self.assertLess(gradient, 1e-6)
        clusters = choices.trial
        covariance, df = clustered_covariance(choices, baseline, weights, clusters, alpha)
        indicator = np.zeros((len(TARGETS), N_ALTERNATIVES, N_STATIC))
        for node in range(len(TARGETS)):
            cols = slice(node * FREE_PER_ROW, (node + 1) * FREE_PER_ROW)
            indicator[node, :-1, cols] = np.eye(FREE_PER_ROW)
        x = np.concatenate((indicator[choices.current - 1], choices.features), axis=2)
        p = np.exp(logp)
        mu = (p[..., None] * x).sum(axis=1)
        x_centered = x - mu[:, None, :]
        observed_info = np.einsum("na,nap,naq->pq", p, x_centered, x_centered, optimize=True)
        static_p = softmax(baseline, axis=1)
        static_centered = indicator - (static_p[..., None] * indicator).sum(axis=1, keepdims=True)
        observed_info[:N_STATIC, :N_STATIC] += (
            alpha
            * N_ALTERNATIVES
            * np.einsum("na,nap,naq->pq", static_p, static_centered, static_centered, optimize=True)
        )
        scores = x[i, choices.choice] - mu
        grouped = np.zeros((len(sequences), x.shape[-1]))
        np.add.at(grouped, clusters, scores)
        influence = np.linalg.solve(observed_info, grouped.T)[N_STATIC:]
        np.testing.assert_allclose(covariance, (len(sequences) / df) * influence @ influence.T, atol=1e-10)
        self.assertEqual(df, len(sequences) - 1)
        _, t_values, _, _, p_value = coefficient_inference(weights, covariance, df)
        f_value, df_num, p_joint = wald_test(weights, covariance, [0], df)
        self.assertEqual(df_num, 1)
        self.assertAlmostEqual(f_value, t_values[0] ** 2)
        self.assertAlmostEqual(p_joint, p_value[0])


if __name__ == "__main__":
    unittest.main()
