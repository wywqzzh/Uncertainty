"""Numerical checks for the paper's denominators, pairing, and standardization."""

import unittest
import numpy as np
import pandas as pd
from scripts.paper.figures2_6.behavior import tables
from scripts.paper.figures2_6.common import standardized, ratio
from scripts.paper.figures2_6.generation import count_distribution
from scripts.paper.figures2_6.prediction import summarize_prediction


class PaperAnalysisTests(unittest.TestCase):
    def frame(self, sequences):
        return pd.DataFrame(
            [
                dict(
                    trial_uid=i,
                    session_id=str(i % 2),
                    fixation_seq=seq,
                    node_values=np.ones(14, dtype=int),
                    chosen_path=[1, 3, 7],
                )
                for i, seq in enumerate(sequences)
            ]
        )

    def test_zero_visits_and_tied_optima(self):
        states, trials, _ = tables(self.frame([[], [1, 3, 7]]))
        np.testing.assert_array_equal(states.groupby("trial_uid").stop.sum(), [1, 1])
        np.testing.assert_array_equal(states.groupby("trial_uid").size(), [1, 4])
        np.testing.assert_array_equal(trials.optimal_chance, [1.0, 1.0])
        np.testing.assert_array_equal(trials.optimal, [1, 1])

    def test_remove_last_two_is_not_first_two(self):
        _, trials, _ = tables(self.frame([[1, 3, 7, 2, 5]]))
        self.assertEqual(trials.attention_drop2.iloc[0], 3)
        self.assertEqual(trials.early_attention_imbalance.iloc[0], 2)

    def test_standardization_uses_real_weights(self):
        rows = []
        for source, counts in [("real", [9, 1]), ("sim", [1, 9])]:
            for group in (0, 1):
                for stratum, n in enumerate(counts):
                    rows.extend(
                        dict(
                            source=source,
                            cell=f"{source}{group}",
                            stratum=stratum,
                            y=float(stratum),
                            session_id=str(i % 2),
                            trial_uid=len(rows) + i,
                        )
                        for i in range(n)
                    )
        result, _ = standardized(
            pd.DataFrame(rows), "y", "cell", ["real0", "real1", "sim0", "sim1"], ["stratum"], draws=20
        )
        np.testing.assert_allclose([r["mean"] for r in result], 0.1)
        np.testing.assert_allclose([r["real_coverage"] for r in result], 1.0)

    def test_common_support_is_same_for_every_model(self):
        rows = pd.DataFrame(
            [
                dict(
                    source=source,
                    group=source,
                    session_id="one",
                    trial_uid=i,
                    stratum=stratum,
                    y=float(stratum),
                )
                for i, (source, stratum) in enumerate([("real", 0), ("real", 1), ("sim", 0)])
            ]
        )
        result, _ = standardized(rows, "y", "group", ["real", "sim"], ["stratum"], draws=20)
        np.testing.assert_allclose([r["mean"] for r in result], 0.0)
        np.testing.assert_allclose([r["real_coverage"] for r in result], 0.5)

    def test_score_has_event_and_trial_denominators(self):
        rows = pd.DataFrame(
            dict(
                trial_uid=[0, 1],
                session_id=["a", "b"],
                length=[0, 4],
                fixation_nll=[0.0, 8.0],
                stop_nll=[1.0, 3.0],
                choice_nll=[2.0, 4.0],
                fixation_hits=[0, 2],
                continue_hits=[0, 3],
                terminal_hits=[1, 0],
                choice_hits=[1, 1],
            )
        )
        summary, _ = summarize_prediction(rows)
        self.assertAlmostEqual(summary["score"]["mean"], 8 / 4 + 4 / 2 + 6 / 2)
        self.assertEqual(summary["fixation_top1"]["mean"], 0.5)
        self.assertEqual(summary["continue_specificity"]["mean"], 0.75)

    def test_simulation_replicates_do_not_change_task_distribution(self):
        frame = self.frame([[], [1], [1, 3]])
        real = np.array([0, 1, 2])
        sim = np.tile(real[:, None], (1, 3))
        bins, pr, ps, br, bs, w1, boot = count_distribution(frame, real, sim)
        np.testing.assert_allclose(pr, ps)
        np.testing.assert_allclose(br, bs)
        self.assertEqual(w1, 0)
        np.testing.assert_allclose(boot, 0)
        self.assertAlmostEqual(pr.sum(), 1.0)

    def test_ratio_is_ratio_of_sums(self):
        frame = self.frame([[], [1]])
        result, _ = ratio(frame, [0.0, 4.0], [0.0, 2.0], draws=20)
        self.assertEqual(result["mean"], 2.0)


if __name__ == "__main__":
    unittest.main()
