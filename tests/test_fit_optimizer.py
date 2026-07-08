from __future__ import annotations

import unittest

import numpy as np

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
