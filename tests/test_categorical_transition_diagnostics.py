import unittest
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from scripts.descriptive.categorical.check_tree_expressiveness import logistic_loss, policy_features
from uncertainty.categorical import CategoricalConfig, CategoricalParams, belief_statistics, policy_logits

from scripts.descriptive.categorical.plot_transition_diagnostics import (
    analyze_transitions, transition_relations,
)
from uncertainty.task import make_geometry


class TransitionDiagnosticsTests(unittest.TestCase):
    def test_policy_design_matches_actual_model_for_all_previous_nodes(self):
        geometry = make_geometry(1.)
        config = CategoricalConfig(np.arange(1., 7.), np.full(6, 1 / 6),
                                   (np.ones((6, 6)) - np.eye(6)) / 5,
                                   ("distance", "side", "switch", "class", "tree"))
        params = CategoricalParams(.9, .1, 2., .2, 3., .7, .3, -.2, (.4, -.5, .6), .8)
        rng = np.random.default_rng(23)
        beliefs = rng.dirichlet(np.ones(6), size=(15, 14))
        moments = [belief_statistics(belief, config.value_levels) for belief in beliefs]
        names, features = policy_features(geometry, np.arange(15),
                                          np.array([m[0] for m in moments]),
                                          np.array([m[1] for m in moments]), config.enabled_biases)
        coefficients = [params.beta_class[int(name[-1]) - 1] if name.startswith("beta_class")
                        else getattr(params, name) for name in names]
        actual = np.array([policy_logits(belief, previous, geometry, config, params)
                           for previous, belief in enumerate(beliefs)])
        np.testing.assert_allclose(softmax(features @ coefficients, axis=1), softmax(actual, axis=1), atol=1e-14)
        np.testing.assert_allclose(features.mean(axis=1), 0., atol=1e-14)
        self.assertTrue(np.all(features[0, :, names.index("beta_switch")] == 0))

    def test_logistic_gradient_and_nested_optimization(self):
        rng = np.random.default_rng(41)
        features = rng.normal(size=(100, 14, 4))
        targets = rng.integers(0, 14, size=100)
        coefficients = rng.normal(size=4)
        _, gradient = logistic_loss(coefficients, features, targets)
        epsilon = 1e-5
        numerical = []
        for index in range(4):
            step = np.eye(4)[index] * epsilon
            numerical.append((logistic_loss(coefficients + step, features, targets)[0]
                              - logistic_loss(coefficients - step, features, targets)[0]) / (2 * epsilon))
        np.testing.assert_allclose(gradient, numerical, atol=1e-9)
        baseline = minimize(logistic_loss, np.zeros(3), args=(features[:, :, :3], targets),
                            jac=True, method="L-BFGS-B", bounds=[(-10, 10)] * 3)
        extended = minimize(logistic_loss, np.r_[baseline.x, 0.], args=(features, targets),
                            jac=True, method="L-BFGS-B", bounds=[(-10, 10)] * 4)
        self.assertTrue(baseline.success and extended.success)
        self.assertLessEqual(extended.fun, baseline.fun + 1e-10)

    def test_relations_follow_task_tree(self):
        relation, names = transition_relations(make_geometry(1.))
        for source, target, expected in (
            (0, 1, "Center"), (1, 1, "Same node"), (1, 3, "Child"),
            (1, 7, "Deeper descendant"), (3, 1, "Parent"),
            (7, 1, "Higher ancestor"), (3, 4, "Sibling"),
            (7, 9, "Other same-tree"), (1, 2, "Cross-tree"),
        ):
            self.assertEqual(names[relation[source, target - 1]], expected)

    def test_alignment_history_and_probability_aggregation(self):
        data = SimpleNamespace(fixations=np.array([[1, 3, 1, 4], [2, 6, -1, -1]]),
                               lengths=np.array([4, 2]), max_fixations=4)
        probabilities = np.full((2, 4, 14), np.nan)
        for trial, length in enumerate(data.lengths):
            for step in range(length):
                probabilities[trial, step] = .01
                probabilities[trial, step, data.fixations[trial, step] - 1] = .87
        probabilities[0, 2, 0] = .3
        probabilities[0, 2, 3] = .58
        stats = analyze_transitions(data, probabilities, make_geometry(1.))
        np.testing.assert_array_equal(stats["previous"], [0, 1, 3, 1, 0, 2])
        np.testing.assert_array_equal(stats["ranks"], [1, 1, 2, 1, 1, 1])
        self.assertFalse(stats["visited"][0].any())
        np.testing.assert_array_equal(np.flatnonzero(stats["visited"][2]) + 1, [1, 3])
        self.assertFalse(stats["visited"][4].any())
        self.assertEqual(stats["counts"].sum(), 6)
        self.assertEqual(stats["relation_errors"].sum(), 4)
        self.assertEqual(stats["observed"][1, 2], .5)
        self.assertEqual(stats["observed"][1, 3], .5)
        np.testing.assert_allclose(stats["mean_probability"][1],
                                   probabilities[0, [1, 3]].mean(axis=0))
        np.testing.assert_allclose(stats["relation_shares"].sum(axis=0), 1.)
        np.testing.assert_allclose(stats["history_shares"].sum(axis=0), 1.)
        self.assertEqual(stats["history_shares"][1, 0], .25)
        np.testing.assert_array_equal(stats["swaps"], [[3, 1, 4]])


if __name__ == "__main__":
    unittest.main()
