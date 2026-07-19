from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from scripts.descriptive.plot_exploration_multiseed_analysis import FitScore
from scripts.descriptive.plot_first_fixation_forgetting_factorial import (
    GROUPS,
    group_configuration,
    paired_forgetting_effects,
)


class FirstFixationForgettingFactorialTests(unittest.TestCase):
    @staticmethod
    def make_score(
        group: str,
        seed: int,
    ) -> FitScore:
        first_mode, forgetting = group_configuration(group)
        if first_mode == "condition":
            correct = 3 if forgetting else 2
            nll = 1.6 if forgetting else 2.0
            correct_counts = np.array([correct])
            total_counts = np.array([4])
            nll_sum = np.array([nll])
            start = 2
        else:
            correct = 2 if forgetting else 1
            nll = 1.6 if forgetting else 2.4
            correct_counts = np.array([1, correct])
            total_counts = np.array([2, 4])
            nll_sum = np.array([1.0, nll])
            start = 1
        return FitScore(
            dataset="demo",
            fit_seed=seed,
            log_likelihood=-float(seed),
            path=Path(f"{group}-{seed}.joblib"),
            step_correct_counts=correct_counts,
            step_total_counts=total_counts,
            step_nll_sum=nll_sum,
            first_predicted_fixation=start,
        )

    def test_group_configuration(self) -> None:
        self.assertEqual(group_configuration("C-fixed"), ("condition", False))
        self.assertEqual(group_configuration("P-forgetting"), ("predict", True))

    def test_paired_effects_use_all_four_selected_seed_intersection(self) -> None:
        selected = {
            group: {
                "demo": [self.make_score(group, seed) for seed in (1, 2)]
            }
            for group in GROUPS
        }

        seeds, effects = paired_forgetting_effects(selected, "demo")

        self.assertEqual(seeds, (1, 2))
        np.testing.assert_allclose(effects["C"][0], np.full(2, 0.25))
        np.testing.assert_allclose(effects["C"][1], np.full(2, -0.1))
        np.testing.assert_allclose(effects["P"][0], np.full(2, 0.25))
        np.testing.assert_allclose(effects["P"][1], np.full(2, -0.2))


if __name__ == "__main__":
    unittest.main()
