from unittest import TestCase

import numpy as np
import pandas as pd
import torch

from scripts.analysis.figure4.step1_extract_decisions import trial_events
from scripts.analysis.figure4.step2_sibling_comparison import grouped
from scripts.analysis.figure4.terminal_choice import fork_events, replay
from uncertainty.task import make_geometry


class TerminalChoiceTest(TestCase):
    def test_all_paths_match_observed_forks_with_padding_revisits_and_zero_gaze(self):
        paths = np.asarray(make_geometry(1, layout="bhv").paths)
        values = np.tile([1, 4, 3, 5, 1, 6, 4, 1, 1, 2, 5, 2, 3, 6], (8, 1))
        means = values / 2 + 2
        entropy = np.arange(14)[None, :] * np.linspace(0, 0.07, 8)[:, None]
        gaze = paths[:, [1, 2, 1, 1, 2]]
        lengths = np.array([0, 2, 4, 1, 3, 5, 2, 4])
        got = fork_events(gaze, lengths, paths, values, means, entropy)
        records = []
        for i, path in enumerate(paths):
            for row in trial_events(gaze[i, : lengths[i]].tolist(), path, values[i]):
                if row["phase"] == "Choice":
                    l_idx, r_idx = row["left"] - 1, row["right"] - 1
                    row["delta_mu"] = means[i, l_idx] - means[i, r_idx]
                    row["delta_h"] = entropy[i, l_idx] - entropy[i, r_idx]
                    records.append(row)
        expected = pd.DataFrame(records)[got.columns]
        for belief in (False, True):
            pd.testing.assert_frame_equal(grouped(got, belief), grouped(expected, belief))

    def test_replay_uses_stop_time_and_own_path_for_each_draw(self):
        class Belief:
            def __call__(self, values, gaze, lengths, k):
                # Encode time in the mean of each node with a distinct slope.
                t = torch.arange(gaze.shape[1] + 1)
                return (t[None, :, None] + 1) * torch.arange(14) + values[:, None]

            def statistics(self, state):
                return state, torch.zeros_like(state)

        paths = np.asarray(make_geometry(1, layout="bhv").paths)
        sim = dict(
            paths=paths,
            choice=np.array([[1, 5], [3, 6]]),
            node_values=np.ones((2, 14)),
            lengths=np.array([[2, 0], [1, 3]]),
            fixations=np.array([[[3, 8, 8], [5, 5, 5]], [[4, 10, 10], [2, 6, 13]]]),
            truncated=np.zeros((2, 2), dtype=bool),
        )
        fake = type("Model", (), {"belief": Belief()})()
        got = pd.concat(replay(fake, 0, sim, np.array([10, 11]), "cpu", batch_size=3))
        self.assertEqual(got.session.tolist(), [11, 11, 10, 10, 10, 10, 11, 11])
        self.assertEqual(got.delta_mu.abs().tolist(), [1, 1, 2, 2, 3, 3, 4, 4])
        self.assertEqual((got.visits_left + got.visits_right).tolist(), [0, 0, 1, 0, 1, 1, 1, 1])
