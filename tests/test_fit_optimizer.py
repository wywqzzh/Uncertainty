from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from uncertainty.model.fitting import FitConfig, FreeParameter, _optimize


class OptimizerInitializationTests(unittest.TestCase):
    def test_lbfgsb_restarts_receive_different_seeded_starts(self) -> None:
        fit = FitConfig(
            "exploration",
            (FreeParameter("x", -2.0, 2.0, "identity"),),
            {},
            "lbfgsb",
            11,
            3,
            {},
        )
        starts: list[np.ndarray] = []

        class Result:
            success = True
            message = "ok"
            nfev = 1
            fun = 0.0
            x = np.zeros(1)

        def fake_minimize(objective, x0, **kwargs):
            starts.append(np.asarray(x0).copy())
            return Result()

        with patch("uncertainty.model.fitting.minimize", side_effect=fake_minimize):
            _optimize(lambda x: float(np.sum(x * x)), fit)
        self.assertEqual(len(starts), 3)
        self.assertEqual(len({float(start[0]) for start in starts}), 3)

    def test_same_seed_reproduces_lbfgsb_starts(self) -> None:
        fit = FitConfig("exploration", (FreeParameter("x", -1.0, 1.0, "identity"),), {}, "lbfgsb", 5, 2, {})
        runs: list[list[float]] = []

        class Result:
            success = True
            message = "ok"
            nfev = 1
            fun = 0.0
            x = np.zeros(1)

        for _ in range(2):
            starts: list[float] = []
            def fake_minimize(objective, x0, **kwargs):
                starts.append(float(x0[0]))
                return Result()
            with patch("uncertainty.model.fitting.minimize", side_effect=fake_minimize):
                _optimize(lambda x: float(np.sum(x * x)), fit)
            runs.append(starts)
        self.assertEqual(runs[0], runs[1])

    def test_de_restarts_use_consecutive_seeds(self) -> None:
        fit = FitConfig(
            "exploration",
            (FreeParameter("x", -2.0, 2.0, "identity"),),
            {},
            "de",
            17,
            3,
            {},
        )
        seeds: list[int] = []

        class Result:
            success = True
            message = "ok"
            nfev = 1
            fun = 0.0
            x = np.zeros(1)

        def fake_de(objective, bounds, seed, **kwargs):
            seeds.append(int(seed))
            return Result()

        with patch("uncertainty.model.fitting.differential_evolution", side_effect=fake_de):
            _optimize(lambda x: float(np.sum(x * x)), fit)
        self.assertEqual(seeds, [17, 18, 19])


if __name__ == "__main__":
    unittest.main()
