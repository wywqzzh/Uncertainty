from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import pandas as pd

from scripts.figure4.stage_behavior import coefficients, events
from scripts.figure4.phase_comparison import FORKS
from scripts.shared.samples import load_single_draw


class SingleDrawTest(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "paired.npz"
        self.cache = dict(
            repeats=128,
            trial_ids=[15, 2],
            lengths=np.tile([0, 2], (128, 1)),
            fixations=np.tile([[0, 0], [1, 3]], (128, 1, 1)),
            choice=np.tile([3, 1], (128, 1)),
            truncated=np.zeros((128, 2), bool),
        )

    def test_first_trajectory_is_paired_and_zero_fixations_survive(self):
        self.cache["choice"][1:] = 7
        self.cache["fixations"][1:, 1] = [2, 6]
        np.savez(self.path, **self.cache)
        sample = load_single_draw(self.path)
        self.assertEqual(sample["repeats"], 1)
        np.testing.assert_array_equal(sample["trial_ids"], [15, 2])
        for key in ["lengths", "fixations", "choice", "truncated"]:
            np.testing.assert_array_equal(sample[key], self.cache[key][:1])
        with np.load(self.path) as original:
            self.assertEqual(original["lengths"].shape, (128, 2))

    def test_broken_pairing_is_rejected(self):
        for bad in (
            dict(trial_ids=[2, 2]),
            dict(choice=np.zeros((128, 1))),
            dict(truncated=np.ones((128, 2), bool)),
        ):
            np.savez(self.path, **(self.cache | bad))
            with self.assertRaises(ValueError):
                load_single_draw(self.path)

    def test_stage_events_count_only_earlier_visits(self):
        left, right = FORKS[3]
        gaze = np.array([[0] * 4, [3, left, 3, right]])
        paths = [[1, 3, right], [1, 3, right]]
        rows = list(events(gaze, [0, 4], paths, np.ones((2, 14)), [10, 11]))
        self.assertEqual(
            [r["phase"] for r in rows],
            ["Choice"] * 2 + ["Exploration"] * 2 + ["Choice"] * 2,
        )
        self.assertEqual(
            [r["less_visited"] for r in rows if r["parent"] == 3], [0, 0, -1, 0]
        )

    def test_regressions_share_observed_scale_and_preserve_phase_contrast(self):
        rng = np.random.default_rng(4321)
        data = pd.DataFrame(
            rng.normal(size=(600, 3)), columns=["gap", "less_visited", "downstream"]
        )
        data["phase"] = np.tile(["Exploration", "Choice"], 300)
        data["picked_left"] = rng.integers(2, size=len(data))
        data["session"] = np.repeat(np.arange(20), 30)
        data = data.assign(monkey="Xixi", dataset="mask", parent=1)
        both = pd.concat(
            [
                data.assign(source="Monkey"),
                data.assign(source="Simulation", gap=2 * data.gap),
            ],
            ignore_index=True,
        )
        table = coefficients(both)
        self.assertTrue(table.groupby("term").unit_sd.nunique().eq(1).all())
        fit = table.pivot(index=["panel", "term"], columns="phase", values="estimate")
        np.testing.assert_allclose(fit.Choice - fit.Exploration, fit.Difference)
        np.testing.assert_allclose(
            fit.loc[("Monkey", "gap")], 2 * fit.loc[("Simulation", "gap")]
        )
