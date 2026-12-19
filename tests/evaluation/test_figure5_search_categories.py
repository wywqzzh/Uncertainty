"""Check the shared classification and conditional random-gaze control in Figure 5e,f."""

import unittest
from itertools import combinations, product

import numpy as np
import pandas as pd

from scripts.analysis.figure5.search import NODES, PATHS, classify, random_gaze, with_choice
from scripts.analysis.figure5.step4_search_strategy import summarize


class TestSearchCategories(unittest.TestCase):
    def test_random_gaze_matches_enumeration(self):
        # For P1, enumerate all 21 rival pairs and every possible one- or two-look suffix.
        for pair in combinations(range(1, len(PATHS)), 2):
            for stop, chosen in ((True, "P1"), (True, "P2"), (False, "P1")):
                outcomes = []
                for gaze in product(NODES, repeat=1 if stop else 2):
                    _, further, revised = classify(0, pair, gaze, 0)
                    outcomes.append(with_choice(further, revised, "P1", chosen))
                expected = [
                    outcomes.count(k) / len(outcomes) for k in ("Confirmation", "Alternative")
                ]
                actual = random_gaze(0, pair, stop_after_next=stop, chose_target=chosen == "P1")
                np.testing.assert_allclose(actual, expected)

    def test_panel_f_uses_resolved_categories_with_all_trials_in_denominator(self):
        data = pd.DataFrame(
            dict(
                monkey="Xixi",
                session=[1, 1, 2, 2, 3],
                original=["Shared", "Shared", "Shared", "Alternative", "Other"],
                category=["Confirmation", "Alternative", "Shared", "Alternative", "Other"],
                chance_confirmation=[0.1, 0.2, 0.1, 0.1, 0.1],
                chance_alternative=[0.2, 0.3, 0.2, 0.2, 0.2],
            )
        )
        table = summarize(data)
        e = table[table.panel == "e"].set_index("category")
        f = table[table.panel == "f"].set_index("category")
        np.testing.assert_array_equal(f.hits, [1, 2])
        np.testing.assert_allclose(f.rate, [0.2, 0.4])
        pd.testing.assert_frame_equal(f[["hits", "rate"]], e.loc[f.index, ["hits", "rate"]])
        np.testing.assert_allclose(f.chance, [0.12, 0.22])
        np.testing.assert_allclose(f.difference, f.rate - f.chance)
