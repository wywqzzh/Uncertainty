from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import OptimizeResult

from uncertainty.model.optimization import _optimize_with_strategy


class OptimizerStrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bounds = [(-5.0, 5.0), (-5.0, 5.0)]
        self.x0 = np.array([2.5, -3.0], dtype=np.float64)

    @staticmethod
    def _quadratic_objective(x: np.ndarray) -> float:
        vec = np.asarray(x, dtype=np.float64)
        return float(np.sum(np.square(vec)))

    def test_lbfgsb_returns_finite_solution(self) -> None:
        best_x, best_val = _optimize_with_strategy(
            objective=self._quadratic_objective,
            x0_base=self.x0,
            bounds=self.bounds,
            seed=0,
            verbose=False,
            optimizer="lbfgsb",
            n_restarts=2,
            stage_name="test",
            lbfgsb_options={"maxiter": 200, "ftol": 1e-10, "gtol": 1e-7},
        )
        self.assertTrue(np.isfinite(best_val))
        self.assertEqual(best_x.shape, self.x0.shape)
        self.assertLess(best_val, 1e-8)

    def _run_mocked_lbfgsb(self, result: OptimizeResult) -> tuple[np.ndarray, float]:
        with patch(
            "uncertainty.model.optimization.minimize",
            return_value=result,
        ):
            return _optimize_with_strategy(
                objective=self._quadratic_objective,
                x0_base=self.x0,
                bounds=self.bounds,
                seed=0,
                verbose=False,
                optimizer="lbfgsb",
                n_restarts=1,
                stage_name="test",
                lbfgsb_options={"maxiter": 200},
            )

    def test_lbfgsb_selects_successful_valid_result(self) -> None:
        result_x = np.array([0.5, -0.5], dtype=np.float64)
        best_x, best_val = self._run_mocked_lbfgsb(
            OptimizeResult(x=result_x, fun=0.5, success=True)
        )
        np.testing.assert_array_equal(best_x, result_x)
        self.assertEqual(best_val, self._quadratic_objective(result_x))

    def test_lbfgsb_keeps_start_when_result_fails(self) -> None:
        best_x, best_val = self._run_mocked_lbfgsb(
            OptimizeResult(
                x=np.zeros_like(self.x0),
                fun=0.0,
                success=False,
            )
        )
        np.testing.assert_array_equal(best_x, self.x0)
        self.assertEqual(best_val, self._quadratic_objective(self.x0))

    def test_lbfgsb_rejects_nonfinite_wrong_shape_and_out_of_bounds_results(self) -> None:
        invalid_results = (
            OptimizeResult(x=np.array([np.nan, 0.0]), fun=0.0, success=True),
            OptimizeResult(x=np.zeros_like(self.x0), fun=np.nan, success=True),
            OptimizeResult(x=np.array([0.0]), fun=0.0, success=True),
            OptimizeResult(x=np.array([6.0, 0.0]), fun=0.0, success=True),
        )
        for result in invalid_results:
            with self.subTest(result=result):
                best_x, best_val = self._run_mocked_lbfgsb(result)
                np.testing.assert_array_equal(best_x, self.x0)
                self.assertEqual(best_val, self._quadratic_objective(self.x0))

    def test_lbfgsb_uses_recomputed_objective_value(self) -> None:
        misleading_x = np.array([4.0, 4.0], dtype=np.float64)
        best_x, best_val = self._run_mocked_lbfgsb(
            OptimizeResult(x=misleading_x, fun=0.0, success=True)
        )
        np.testing.assert_array_equal(best_x, self.x0)
        self.assertEqual(best_val, self._quadratic_objective(self.x0))

    def test_de_returns_finite_solution(self) -> None:
        best_x, best_val = _optimize_with_strategy(
            objective=self._quadratic_objective,
            x0_base=self.x0,
            bounds=self.bounds,
            seed=0,
            verbose=False,
            optimizer="de",
            n_restarts=3,
            stage_name="test",
            lbfgsb_options={"maxiter": 200, "ftol": 1e-10, "gtol": 1e-7},
        )
        self.assertTrue(np.isfinite(best_val))
        self.assertEqual(best_x.shape, self.x0.shape)
        self.assertLess(best_val, 1e-4)

    def test_de_lbfgsb_returns_finite_solution(self) -> None:
        best_x, best_val = _optimize_with_strategy(
            objective=self._quadratic_objective,
            x0_base=self.x0,
            bounds=self.bounds,
            seed=0,
            verbose=False,
            optimizer="de_lbfgsb",
            n_restarts=4,
            stage_name="test",
            lbfgsb_options={"maxiter": 200, "ftol": 1e-10, "gtol": 1e-7},
        )
        self.assertTrue(np.isfinite(best_val))
        self.assertEqual(best_x.shape, self.x0.shape)
        self.assertLess(best_val, 1e-8)

    def test_global_restarts_select_best_run_and_record_diagnostics(self) -> None:
        candidates = [
            (np.array([1.0, 1.0]), 3.0),
            (np.array([0.1, 0.1]), 1.0),
            (np.array([0.5, 0.5]), 2.0),
        ]
        diagnostics: list[dict[str, object]] = []
        with patch(
            "uncertainty.model.optimization._run_de",
            side_effect=candidates,
        ):
            best_x, best_val = _optimize_with_strategy(
                objective=self._quadratic_objective,
                x0_base=self.x0,
                bounds=self.bounds,
                seed=17,
                verbose=False,
                optimizer="de",
                n_restarts=1,
                stage_name="test",
                lbfgsb_options={"maxiter": 200},
                n_global_restarts=3,
                global_restart_workers=1,
                diagnostics_out=diagnostics,
            )

        np.testing.assert_array_equal(best_x, candidates[1][0])
        self.assertEqual(best_val, 1.0)
        self.assertEqual([row["seed"] for row in diagnostics], [17, 18, 19])
        self.assertEqual([row["selected"] for row in diagnostics], [False, True, False])

    def test_global_restart_counts_are_validated(self) -> None:
        with self.assertRaisesRegex(ValueError, "n_global_restarts"):
            _optimize_with_strategy(
                objective=self._quadratic_objective,
                x0_base=self.x0,
                bounds=self.bounds,
                seed=0,
                verbose=False,
                optimizer="de",
                n_restarts=1,
                stage_name="test",
                lbfgsb_options={"maxiter": 10},
                n_global_restarts=0,
            )

    def _run_mocked_de_lbfgsb(
        self,
        polish_result: OptimizeResult,
    ) -> tuple[np.ndarray, float, np.ndarray, float]:
        de_x = np.array([0.5, -0.5], dtype=np.float64)
        de_val = 1.0
        with (
            patch(
                "uncertainty.model.optimization._run_de",
                return_value=(de_x, de_val),
            ),
            patch(
                "uncertainty.model.optimization.minimize",
                return_value=polish_result,
            ),
        ):
            best_x, best_val = _optimize_with_strategy(
                objective=self._quadratic_objective,
                x0_base=self.x0,
                bounds=self.bounds,
                seed=0,
                verbose=False,
                optimizer="de_lbfgsb",
                n_restarts=1,
                stage_name="test",
                lbfgsb_options={"maxiter": 200},
            )
        return best_x, best_val, de_x, de_val

    def test_de_lbfgsb_selects_successful_better_polish(self) -> None:
        polish_x = np.array([0.1, -0.1], dtype=np.float64)
        best_x, best_val, _, _ = self._run_mocked_de_lbfgsb(
            OptimizeResult(x=polish_x, fun=0.25, success=True)
        )

        np.testing.assert_array_equal(best_x, polish_x)
        self.assertEqual(best_val, 0.25)

    def test_de_lbfgsb_keeps_de_when_polish_is_not_better(self) -> None:
        for polish_val in (1.0, 1.5):
            with self.subTest(polish_val=polish_val):
                best_x, best_val, de_x, de_val = self._run_mocked_de_lbfgsb(
                    OptimizeResult(
                        x=np.array([0.1, -0.1], dtype=np.float64),
                        fun=polish_val,
                        success=True,
                    )
                )
                np.testing.assert_array_equal(best_x, de_x)
                self.assertEqual(best_val, de_val)

    def test_de_lbfgsb_keeps_de_when_polish_fails(self) -> None:
        best_x, best_val, de_x, de_val = self._run_mocked_de_lbfgsb(
            OptimizeResult(
                x=np.array([0.1, -0.1], dtype=np.float64),
                fun=0.25,
                success=False,
            )
        )

        np.testing.assert_array_equal(best_x, de_x)
        self.assertEqual(best_val, de_val)

    def test_de_lbfgsb_keeps_de_for_nonfinite_polish(self) -> None:
        invalid_results = (
            OptimizeResult(
                x=np.array([np.nan, 0.0], dtype=np.float64),
                fun=0.25,
                success=True,
            ),
            OptimizeResult(
                x=np.array([0.1, -0.1], dtype=np.float64),
                fun=np.nan,
                success=True,
            ),
        )
        for polish_result in invalid_results:
            with self.subTest(polish_result=polish_result):
                best_x, best_val, de_x, de_val = self._run_mocked_de_lbfgsb(
                    polish_result
                )
                np.testing.assert_array_equal(best_x, de_x)
                self.assertEqual(best_val, de_val)

    def test_cmaes_missing_dependency_raises_clear_error(self) -> None:
        with self.assertRaisesRegex(ImportError, "python -m pip install cma"):
            _optimize_with_strategy(
                objective=self._quadratic_objective,
                x0_base=self.x0,
                bounds=self.bounds,
                seed=0,
                verbose=False,
                optimizer="cmaes",
                n_restarts=1,
                stage_name="test",
                lbfgsb_options={"maxiter": 200, "ftol": 1e-10, "gtol": 1e-7},
            )


if __name__ == "__main__":
    unittest.main()
