"""Paper model selection must change presentation, never the curve identity."""
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.paper import style
from scripts.paper.figure3 import plot as prediction
from scripts.paper.figure4 import plot as generation
from scripts.paper.figure5 import plot as evidence
from scripts.paper.figure6 import plot as comparison


class PaperModelDisplayTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_model_keys_names_and_styles_are_shared(self):
        expected = ("non_ddm_per_condition", "forgetting")
        self.assertEqual(style.PAPER_MODELS, expected)
        self.assertEqual(prediction.MODELS, expected)
        self.assertEqual(generation.MODELS, expected)
        self.assertEqual(comparison.MODELS, ("transition", *expected))
        handles = style.model_handles()
        self.assertEqual([h.get_label() for h in handles], ["Non-DDM", "DDM"])
        self.assertEqual([h.get_linestyle() for h in handles], ["-", "--"])
        self.assertEqual(evidence.VARIANTS, ("forgetting",))
        self.assertEqual(comparison.INK[expected[0]], "#0072B2")

    def test_merged_fixation_uses_non_ddm_values_not_relabeled_old_ddm(self):
        values = {"non_ddm_per_condition": .45, "forgetting": .6, "excluded_model": .95}
        table = pd.DataFrame([
            dict(monkey=monkey, condition=condition, model=model, step=step,
                 mean=value, lower=value-.02, upper=value+.02, n=30)
            for monkey in ("Xixi", "Yaya") for condition in style.COLORS
            for model, value in values.items() for step in (1, 2, 3)
        ])
        fig = plt.figure()
        with patch.object(prediction.pd, "read_csv", return_value=table):
            prediction.fixation(fig, (0, 0, 1, 1), None)
        self.assertEqual(len(fig.axes), 2)
        for ax in fig.axes:
            self.assertEqual(len(ax.lines), 11)  # Two models x five conditions + chance.
            for condition in range(5):
                for offset, model in enumerate(style.PAPER_MODELS):
                    line = ax.lines[condition*2+offset]
                    np.testing.assert_array_equal(line.get_ydata(), np.full(3, values[model]))
                    self.assertEqual(line.get_linestyle(), style.MODEL_LINES[model])

    def test_behavior_tables_exclude_hidden_model_without_changing_rows(self):
        table = pd.DataFrame(dict(source=["real", "excluded_model", "forgetting", "non_ddm_per_condition"],
                                  mean=[.2, .9, .3, .4], lower=[.1, .8, .2, .3]))
        with patch.object(generation.pd, "read_csv", return_value=table):
            actual = generation.table("counts")
        pd.testing.assert_frame_equal(actual, table.iloc[[0, 2, 3]])

    def test_population_has_only_ddm_rows_and_retains_its_evidence(self):
        rows = []
        for model, value in (("excluded_model", .95), ("forgetting", .4)):
            for source in ("Inferred", "Simulated"):
                for monkey in ("Xixi", "Yaya"):
                    for signal in ("Chosen", "Unchosen"):
                        for condition in style.COLORS:
                            for x in (0., 1.):
                                rows.append(dict(model=model, source=source, monkey=monkey,
                                    signal=signal, condition=condition, x=x, mean=value, sem=.01,
                                    tasks=30, expected_tasks=30., boundary=4.))
        fig = plt.figure()
        evidence.average_evidence(fig, (0, 0, 1, 1), {"population": pd.DataFrame(rows)})
        self.assertEqual(len(fig.axes), 8)  # Inferred/simulated x two monkeys x two signals.
        for ax in fig.axes:
            for line in ax.lines[:5]:
                np.testing.assert_array_equal(line.get_ydata(), [.4, .4])


if __name__ == "__main__":
    unittest.main()
