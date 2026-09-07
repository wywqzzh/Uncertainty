from __future__ import annotations

import unittest

import numpy as np

from uncertainty.model import (
    ChoiceParams,
    ExplorationParams,
    ModelConfig,
    ModelParams,
    StoppingParams,
    forget_belief,
    observation_variance,
    choice_probabilities,
    run_model,
    score_model,
    simulate_model,
)
from uncertainty.task import make_geometry, prepare_trials


def _trials() -> list[dict[str, object]]:
    return [
        {
            "trial_id": 1,
            "node_values": np.array([6, 2, 5, 1, 4, 3, 6, 1, 5, 2, 4, 3, 6, 1], dtype=float),
            "fixation_seq": [1, 3, 7, 8],
            "chosen_path": (1, 3, 7),
            "optimal_path": (1, 3, 7),
        },
        {
            "trial_id": 2,
            "node_values": np.array([1, 6, 2, 5, 3, 4, 1, 6, 2, 5, 3, 4, 1, 6], dtype=float),
            "fixation_seq": [2, 5, 12],
            "chosen_path": (2, 6, 14),
            "optimal_path": (2, 6, 14),
        },
    ]


def _model(policy: str, objective: str | None, forgetting: bool, biases: tuple[str, ...]) -> ModelConfig:
    return ModelConfig(3.5, 5.0, 30.0, policy, objective, forgetting, biases)


def _params(model: ModelConfig) -> ModelParams:
    sigma_min = 0.2
    sigma_max = float(np.exp(np.log(sigma_min) + 0.37 * (np.log(model.sigma_max_cap) - np.log(sigma_min))))
    enabled = set(model.enabled_biases)
    direct = model.policy == "direct"
    confidence = model.lookahead_objective == "sigma_confidence"
    return ModelParams(
        ExplorationParams(
            sigma_min, sigma_max, 1.3, 0.65 if model.forgetting else None,
            0.8 if direct else None, 1.2 if direct else None,
            4.0 if not direct else None,
            1.1 if confidence else None, 0.7 if confidence else None,
            0.35 if "distance" in enabled else None,
            0.2 if "side" in enabled else None,
            -0.15 if "switch" in enabled else None,
            (0.1, -0.2, 0.05) if "class" in enabled else None,
            0.25 if "tree" in enabled else None,
        ),
        None,
        None,
    )


class TaskAndGenerativeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.geometry = make_geometry(1.0)
        self.batch = prepare_trials(_trials(), self.geometry)

    def test_geometry_uses_one_consistent_fifteen_node_index(self) -> None:
        geometry = self.geometry
        self.assertEqual(geometry.coordinates.shape, (15, 2))
        self.assertEqual(geometry.distances.shape, (15, 15))
        self.assertEqual(geometry.tree_distances.shape, (15, 15))
        self.assertEqual(geometry.descendants.shape, (15, 15))
        self.assertEqual(geometry.ancestors.shape, (15, 15))
        self.assertEqual(geometry.same_level.shape, (15, 15))
        self.assertEqual(geometry.path_mask.shape, (8, 15))
        np.testing.assert_array_equal(np.diag(geometry.distances), 0.0)
        np.testing.assert_allclose(geometry.distances, geometry.distances.T)
        np.testing.assert_array_equal(geometry.paths[0], [1, 3, 7])
        np.testing.assert_array_equal(geometry.paths[-1], [2, 6, 14])

    def test_geometry_encodes_binary_tree_relationships(self) -> None:
        geometry = self.geometry
        np.testing.assert_array_equal(np.flatnonzero(geometry.descendants[1]), [3, 4, 7, 8, 9, 10])
        np.testing.assert_array_equal(np.flatnonzero(geometry.descendants[3]), [7, 8])
        np.testing.assert_array_equal(np.flatnonzero(geometry.ancestors[7]), [1, 3])
        np.testing.assert_array_equal(np.flatnonzero(geometry.same_level[3]), [4, 5, 6])
        np.testing.assert_array_equal(np.flatnonzero(geometry.same_level[7]), [8, 9, 10, 11, 12, 13, 14])
        self.assertFalse(np.any(geometry.descendants[0]))
        self.assertFalse(np.any(geometry.ancestors[0]))
        self.assertFalse(np.any(geometry.same_level[0]))

    def test_trial_batch_keeps_external_node_ids_and_minus_one_padding(self) -> None:
        np.testing.assert_array_equal(self.batch.fixations[0], [1, 3, 7, 8])
        np.testing.assert_array_equal(self.batch.fixations[1], [2, 5, 12, -1])
        self.assertEqual(self.batch.node_values.shape, (2, 14))

    def test_observation_variance_has_expected_endpoints(self) -> None:
        variance = observation_variance(1, self.geometry.distances, 0.2, 2.5, 1.0)
        self.assertAlmostEqual(float(np.sqrt(variance[0])), 0.2)
        self.assertTrue(np.all(variance > 0.0))

    def test_forgetting_endpoints(self) -> None:
        mu = np.linspace(2.0, 5.0, 14)
        sigma = np.linspace(2.0, 4.0, 14)
        kept_mu, kept_sigma = forget_belief(mu, sigma, 2, 3.5, 5.0, 1.0)
        np.testing.assert_allclose(kept_mu, mu)
        np.testing.assert_allclose(kept_sigma, sigma)
        reset_mu, reset_sigma = forget_belief(mu, sigma, 2, 3.5, 5.0, 0.0)
        self.assertEqual(reset_mu[1], mu[1])
        self.assertEqual(reset_sigma[1], sigma[1])
        np.testing.assert_allclose(np.delete(reset_mu, 1), 3.5)
        np.testing.assert_allclose(np.delete(reset_sigma, 1), 5.0)

    def test_four_policy_variants_match_frozen_nll(self) -> None:
        cases = (
            (_model("direct", None, False, ("distance", "side", "switch", "class", "tree")), 16.814497017970062),
            (_model("direct", None, True, ("distance", "class", "tree")), 16.733618580924585),
            (_model("lookahead", "expected_value", False, ("distance", "class", "tree")), 14.228131582393836),
            (_model("lookahead", "sigma_confidence", True, ("distance", "class", "tree")), 14.249094346743924),
        )
        for model, expected in cases:
            with self.subTest(policy=model.policy, objective=model.lookahead_objective, forgetting=model.forgetting):
                score = score_model(self.batch, self.geometry, model, _params(model))
                self.assertAlmostEqual(score.exploration_nll, expected, places=12)

    def test_run_and_score_share_the_same_kernel(self) -> None:
        cases = (
            _model("direct", None, False, ("distance", "class", "tree")),
            _model("direct", None, True, ("distance", "class", "tree")),
            _model("lookahead", "expected_value", True, ("distance", "class", "tree")),
            _model("lookahead", "sigma_confidence", True, ("distance", "class", "tree")),
        )
        for model in cases:
            with self.subTest(policy=model.policy, objective=model.lookahead_objective):
                params = _params(model)
                score = score_model(self.batch, self.geometry, model, params)
                run = run_model(self.batch, self.geometry, model, params)
                self.assertAlmostEqual(run.score.exploration_nll, score.exploration_nll, places=12)
                self.assertEqual(run.mu_trajectory.shape, (2, 5, 14))
                self.assertEqual(run.path_mu_trajectory.shape, (2, 5, 8))
                self.assertTrue(np.isnan(run.mu_trajectory[1, 4]).all())

    def test_stopping_and_choice_match_frozen_nll(self) -> None:
        model = _model("direct", None, False, ("distance", "side", "switch", "class", "tree"))
        base = _params(model)
        params = ModelParams(base.exploration, StoppingParams(1.5, 3.0), ChoiceParams(1.0, 0.5, None))
        score = score_model(self.batch, self.geometry, model, params)
        self.assertAlmostEqual(score.stopping_nll, 106.71037279152655, places=10)
        self.assertAlmostEqual(score.choice_nll, 0.09710343486323936, places=12)

    def test_optional_choice_side_bias_changes_path_probabilities(self) -> None:
        path_mu = np.zeros(8, dtype=np.float64)
        path_sigma = np.ones(8, dtype=np.float64)
        path_side = self.geometry.side[self.geometry.paths[:, 0]] - 0.5
        probabilities = choice_probabilities(
            path_mu,
            path_sigma,
            ChoiceParams(beta_value=1.0, beta_uncertainty=0.0, beta_side=2.0),
            path_side,
        )
        self.assertAlmostEqual(float(np.sum(probabilities)), 1.0)
        self.assertGreater(float(probabilities[0]), float(probabilities[-1]))

    def test_simulation_is_reproducible(self) -> None:
        model = _model("direct", None, False, ("distance", "class", "tree"))
        base = _params(model)
        params = ModelParams(base.exploration, StoppingParams(1.0, 2.0), ChoiceParams(1.0, 0.5, None))
        values = self.batch.node_values[0]
        first = simulate_model(values, self.geometry, model, params, 5, 123)
        second = simulate_model(values, self.geometry, model, params, 5, 123)
        np.testing.assert_array_equal(first.fixations, second.fixations)
        np.testing.assert_array_equal(first.chosen_paths, second.chosen_paths)


if __name__ == "__main__":
    unittest.main()
