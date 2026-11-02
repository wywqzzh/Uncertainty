"""Topology, history and held-out-control checks for the exploration figure."""

import unittest
import numpy as np
import pandas as pd
from scripts.paper.figure2.analyze import (
    bouts,
    motif_presence,
    sequence_tables,
    transition_models,
    observed_transitions,
    second_order,
    markov_sequences,
)


def frame(sequences):
    return pd.DataFrame(
        [
            dict(trial_uid=i, session_id="one", fixation_seq=s, node_values=np.arange(14) % 6 + 1)
            for i, s in enumerate(sequences)
        ]
    )


class ExplorationSequenceTests(unittest.TestCase):
    def test_topology_not_depth_alone(self):
        self.assertEqual(motif_presence([1, 3, 7])[0], 1)
        self.assertEqual(motif_presence([1, 5, 11])[0], 0)
        self.assertEqual(motif_presence([3, 7, 8])[1], 1)
        self.assertEqual(motif_presence([3, 7, 9])[1], 0)

    def test_return_is_on_compressed_branches_and_roots_break_it(self):
        self.assertEqual(motif_presence([3, 7, 5, 11, 8])[2], 1)
        self.assertEqual(motif_presence([3, 7, 1, 5, 11, 8])[2], 0)
        self.assertEqual(
            bouts([1, 3, 7, 8, 1]), [(0, 0, 1, False), (2, 1, 3, False), (0, 4, 1, True)]
        )

    def test_zero_trial_and_last_bout(self):
        trials, events, bs, visits = sequence_tables(frame([[], [3, 7]]))
        self.assertEqual(trials.length.tolist(), [0, 2])
        self.assertEqual(len(events), 1)
        self.assertEqual(events.coverage.tolist(), [1])
        self.assertEqual(bs.terminal.tolist(), [True])
        self.assertEqual(visits.node.tolist(), [3, 7])

    def test_direction_partitions_transitions_revisit_is_separate(self):
        _, events, _, _ = sequence_tables(frame([[1, 3, 7, 3, 4, 2, 5]]))
        np.testing.assert_array_equal(
            events[["within", "same_side_other", "cross_side"]].sum(axis=1), 1
        )
        self.assertEqual(events.next_revisit.sum(), 1)

    def test_history_features_do_not_read_future(self):
        a = frame([[1, 3, 7, 5]])
        b = frame([[1, 3, 8, 11]])
        b.at[0, "node_values"] = np.array([1, 6, 3, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6])
        # Same visited rewards; changes to future rewards cannot affect earlier predictors.
        ea = sequence_tables(a)[1]
        eb = sequence_tables(b)[1]
        cols = ["step", "node", "depth", "revisit", "reward_group", "coverage"]
        pd.testing.assert_frame_equal(ea[cols].iloc[:2], eb[cols].iloc[:2])

    def test_empirical_transitions_use_all_edges_and_respect_trial_boundaries(self):
        _, _, _, visits = sequence_tables(frame([[1, 3, 7], [1, 3, 8], [2], [], [3, 1]]))
        table = observed_transitions(visits)
        self.assertEqual(table["count"].sum(), 5)
        one = table.loc[table.source.eq(1)]
        self.assertEqual(one.source_count.iloc[0], 2)
        self.assertEqual(one.source_trials.iloc[0], 2)
        self.assertEqual(one.loc[one.target.eq(3), "probability"].iloc[0], 1)
        three = table.loc[table.source.eq(3)]
        np.testing.assert_allclose(three.loc[three.target.isin([1, 7, 8]), "probability"], 1 / 3)
        self.assertTrue(table.loc[table.source.isin([2, 7, 8]), "probability"].isna().all())
        supported = table.loc[table.source_count.gt(0)].groupby("source").probability.sum()
        np.testing.assert_allclose(supported, 1)

    def test_control_excludes_self_and_center_and_preserves_length(self):
        p1, counts = transition_models(frame([[1, 3, 7], [2, 5, 11], []]))
        np.testing.assert_allclose(p1.sum(-1), 1)
        np.testing.assert_array_equal(np.diag(p1), 0)
        p2 = second_order(p1, counts, 5)
        np.testing.assert_allclose(p2.sum(-1), 1)
        for current in range(14):
            np.testing.assert_array_equal(p2[:, current, current], 0)
        a = markov_sequences(p1, 3, 10, 100, np.random.default_rng(12))
        b = markov_sequences(p1, 3, 10, 100, np.random.default_rng(12))
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.shape, (100, 10))
        self.assertTrue(np.all(a[:, 0] == 3))
        self.assertTrue(np.all(a >= 1) and np.all(a <= 14))
        self.assertTrue(np.all(a[:, 1:] != a[:, :-1]))


if __name__ == "__main__":
    unittest.main()
