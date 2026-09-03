from __future__ import annotations

import math
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.optimal_agent import fit_optimal_agent as fit_script  # noqa: E402
from uncertainty.task import build_geometry  # noqa: E402
from uncertainty.model.optimal_agent.fitting import (  # noqa: E402
    FIXED_PROB_BEST_TERMINAL_SCALE,
    OPTIMAL_FIT_LOSS_MODES,
    default_optimal_fit_params,
    negll_optimal_actions_batch,
    optimal_fit_param_keys,
    prepare_optimal_fit_data,
)


def _synthetic_trials() -> list[dict]:
    return [
        {
            "trial_id": 101,
            "node_rewards": np.array([1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1, 2], dtype=np.float64),
            "fixation_seq": [1, 5],
            "chosen_path": (1, 3, 7),
        },
        {
            "trial_id": 102,
            "node_rewards": np.array([6, 5, 4, 3, 2, 1, 6, 5, 4, 3, 2, 1, 6, 5], dtype=np.float64),
            "fixation_seq": [14],
            "chosen_path": (2, 5, 11),
        },
    ]


class OptimalFitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.geom = build_geometry(l=1.0)

    def _prepared(self, utility_mode: str = "expected_value") -> dict:
        return prepare_optimal_fit_data(
            _synthetic_trials(),
            self.geom,
            utility_mode=utility_mode,
            observation_samples=3,
            observation_seed=7,
            planning_seed=11,
            mc_samples=2,
            pcs_samples=5,
        )

    def test_param_keys_keep_prob_best_scale_fixed(self) -> None:
        self.assertNotIn("prob_best_terminal_scale", optimal_fit_param_keys("prob_best"))
        self.assertNotIn("risk_lambda", optimal_fit_param_keys("prob_best"))
        self.assertIn("risk_lambda", optimal_fit_param_keys("risk_adjusted"))
        self.assertIn("soft_utility_tau", optimal_fit_param_keys("soft_risk_adjusted"))
        self.assertEqual(FIXED_PROB_BEST_TERMINAL_SCALE, 30.0)
        self.assertIn("fixation_conditional", OPTIMAL_FIT_LOSS_MODES)

    def test_nll_is_reproducible_for_same_seeds(self) -> None:
        params = default_optimal_fit_params("expected_value")
        prepared_a = self._prepared("expected_value")
        prepared_b = self._prepared("expected_value")
        loss_a = negll_optimal_actions_batch(params, prepared_a, n_jobs=1)
        loss_b = negll_optimal_actions_batch(params, prepared_b, n_jobs=1)
        self.assertTrue(np.isfinite(loss_a))
        self.assertAlmostEqual(loss_a, loss_b, places=12)

    def test_action_beta_zero_gives_uniform_action_loss(self) -> None:
        prepared = self._prepared("expected_value")
        params = default_optimal_fit_params("expected_value")
        params["action_beta"] = 0.0
        loss = negll_optimal_actions_batch(params, prepared, n_jobs=1)
        expected = prepared["n_actions"] * math.log(15.0)
        self.assertAlmostEqual(loss, expected, places=10)

    def test_fixation_conditional_loss_matches_uniform_fixation_baseline(self) -> None:
        prepared = self._prepared("soft_risk_adjusted")
        params = default_optimal_fit_params("soft_risk_adjusted")
        params["action_beta"] = 0.0
        loss = negll_optimal_actions_batch(
            params,
            prepared,
            n_jobs=1,
            loss_mode="fixation_conditional",
            stop_loss_weight=0.0,
        )
        expected = int(np.sum(prepared["lengths"])) * math.log(14.0)
        self.assertAlmostEqual(loss, expected, places=10)

    def test_parallel_chunked_loss_matches_single_job(self) -> None:
        prepared = self._prepared("expected_value")
        params = default_optimal_fit_params("expected_value")
        single = negll_optimal_actions_batch(params, prepared, n_jobs=1)
        chunked = negll_optimal_actions_batch(
            params,
            prepared,
            n_jobs=2,
            parallel_backend="threading",
        )
        self.assertAlmostEqual(single, chunked, places=12)

    def test_parallel_chunked_conditional_loss_matches_single_job(self) -> None:
        prepared = self._prepared("soft_risk_adjusted")
        params = default_optimal_fit_params("soft_risk_adjusted")
        single = negll_optimal_actions_batch(
            params,
            prepared,
            n_jobs=1,
            loss_mode="fixation_conditional",
            stop_loss_weight=0.1,
            choice_loss_weight=0.2,
        )
        chunked = negll_optimal_actions_batch(
            params,
            prepared,
            n_jobs=2,
            parallel_backend="threading",
            loss_mode="fixation_conditional",
            stop_loss_weight=0.1,
            choice_loss_weight=0.2,
        )
        self.assertAlmostEqual(single, chunked, places=12)

    def test_prob_best_nll_uses_fixed_scale_and_is_finite(self) -> None:
        prepared = self._prepared("prob_best")
        params = default_optimal_fit_params("prob_best")
        loss = negll_optimal_actions_batch(params, prepared, n_jobs=1)
        self.assertTrue(np.isfinite(loss))
        self.assertEqual(prepared["prob_best_terminal_scale"], 30.0)

    def test_script_parser_and_dry_run(self) -> None:
        parser = fit_script._build_parser()
        args = parser.parse_args(
            [
                "--utility-modes",
                "expected_value,prob_best",
                "--trial-limit",
                "2",
                "--n-jobs",
                "3",
                "--loss-mode",
                "fixation_conditional",
                "--stop-loss-weight",
                "0.1",
            ]
        )
        self.assertEqual(fit_script._parse_utility_modes(args.utility_modes), ["expected_value", "prob_best"])
        self.assertEqual(args.trial_limit, 2)
        self.assertEqual(args.n_jobs, 3)
        self.assertEqual(args.loss_mode, "fixation_conditional")
        self.assertEqual(args.stop_loss_weight, 0.1)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            frame = pd.DataFrame(
                {
                    "trial_uid": [1, 2],
                    "trial_error": [0, 1],
                    "condition": [1, 1],
                    "node_rewards": [trial["node_rewards"] for trial in _synthetic_trials()],
                    "fixation_seq": [trial["fixation_seq"] for trial in _synthetic_trials()],
                    "chosen_path": [trial["chosen_path"] for trial in _synthetic_trials()],
                }
            )
            data_path = tmp / "synthetic_clean.joblib"
            joblib.dump(frame, data_path, compress=3)
            with redirect_stdout(StringIO()):
                exit_code = fit_script.main(
                    [
                        "--joblib-path",
                        str(data_path),
                        "--output-dir",
                        str(tmp / "out"),
                        "--utility-modes",
                        "expected_value",
                        "--trial-limit",
                        "1",
                        "--dry-run",
                    ]
                )
            self.assertEqual(exit_code, 0)


if __name__ == "__main__":
    unittest.main()
