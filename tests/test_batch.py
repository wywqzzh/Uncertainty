from __future__ import annotations

import unittest

import numpy as np

from uncertainty.model.descriptive.fitting import (
    compute_belief_trajectories,
    get_default_explore_params,
    get_explore_keys,
    negll_choice_batch,
    negll_exploration_batch,
    negll_exploration_trial_wrapper,
    negll_stopping_batch,
    prepare_choice_data,
    prepare_exploration_data,
    prepare_stopping_data,
)
from uncertainty.model.descriptive.params import normalize_model_spec
from uncertainty.task import LEGAL_PATHS, build_geometry


def _trials() -> list[dict]:
    return [
        {
            "trial_id": 1,
            "node_rewards": np.array([3, 1, 5, 2, 6, 4, 1, 3, 2, 5, 4, 1, 6, 2], dtype=float),
            "fixation_seq": [1, 3, 7],
            "chosen_path": LEGAL_PATHS[0],
        },
        {
            "trial_id": 2,
            "node_rewards": np.array([1, 6, 2, 5, 3, 4, 6, 2, 6, 1, 5, 2, 4, 3], dtype=float),
            "fixation_seq": [2, 6, 14, 13],
            "chosen_path": LEGAL_PATHS[-1],
        },
    ]


def _params(spec: dict) -> dict[str, float]:
    params = get_default_explore_params(spec)
    params.update(
        {
            "beta_v": 0.7,
            "beta_u": -0.4,
            "beta_q": 3.0,
            "beta_v_path": 1.0,
            "beta_u_path": 0.5,
            "beta_d": 0.2,
            "beta_side": 0.1,
            "beta_switch": -0.2,
            "beta_class1": 0.3,
            "beta_class2": -0.1,
            "beta_class3": 0.05,
            "beta_tree": 0.2,
            "retention": 0.7,
        }
    )
    return params


class BatchObjectiveTests(unittest.TestCase):
    def setUp(self) -> None:
        self.geom = build_geometry(l=1.0)
        self.trials = _trials()

    def _batch_nll(self, spec: dict, params: dict[str, float]) -> float:
        keys = get_explore_keys(spec)
        prepared = prepare_exploration_data(self.trials, self.geom, spec, keys)
        x = np.array([params[key] for key in keys], dtype=float)
        return negll_exploration_batch(x, prepared)

    def test_direct_batch_matches_trial_wrapper(self) -> None:
        spec = normalize_model_spec(
            {"enabled_biases": ("distance", "side", "switch", "class", "tree")}
        )
        params = _params(spec)
        batch = self._batch_nll(spec, params)
        wrapper = negll_exploration_trial_wrapper(params, self.trials, self.geom, spec)
        self.assertAlmostEqual(batch, wrapper, places=9)

    def test_direct_forgetting_batch_is_finite(self) -> None:
        spec = normalize_model_spec(
            {
                "enabled_biases": ("distance", "class", "tree"),
                "forgetting": True,
                "fixed_beta_u": 70.0,
                "fixed_gamma_obs": 1.0,
            }
        )
        params = _params(spec)
        nll = self._batch_nll(spec, params)
        self.assertTrue(np.isfinite(nll))
        self.assertNotIn("beta_u", get_explore_keys(spec))
        self.assertNotIn("gamma_obs", get_explore_keys(spec))

    def test_sigma_confidence_lookahead_batch_is_finite(self) -> None:
        spec = normalize_model_spec(
            {
                "enabled_biases": ("distance", "class", "tree"),
                "exploration_policy": "lookahead_focal",
                "lookahead_objective": "sigma_confidence",
                "forgetting": True,
                "fixed_gamma_obs": 1.0,
            }
        )
        params = _params(spec)
        nll = self._batch_nll(spec, params)
        self.assertTrue(np.isfinite(nll))
        keys = get_explore_keys(spec)
        self.assertIn("beta_q", keys)
        self.assertIn("beta_v_path", keys)
        self.assertIn("beta_u_path", keys)
        self.assertNotIn("beta_u", keys)

    def test_belief_replay_feeds_stopping_and_choice_batches(self) -> None:
        spec = normalize_model_spec({"enabled_biases": ("distance", "side")})
        params = _params(spec)
        belief_trajs = compute_belief_trajectories(params, self.trials, self.geom, spec)

        stop_prepared = prepare_stopping_data(belief_trajs)
        choice_prepared = prepare_choice_data(self.trials, belief_trajs, self.geom)
        stop_x = np.array([1.5, 3.0], dtype=float)
        choice_x = np.array([1.0, 0.5], dtype=float)
        self.assertAlmostEqual(
            negll_stopping_batch(stop_x, stop_prepared, n_jobs=1),
            negll_stopping_batch(stop_x, stop_prepared, n_jobs=2),
            places=9,
        )
        self.assertAlmostEqual(
            negll_choice_batch(choice_x, choice_prepared, n_jobs=1),
            negll_choice_batch(choice_x, choice_prepared, n_jobs=2),
            places=9,
        )


if __name__ == "__main__":
    unittest.main()
