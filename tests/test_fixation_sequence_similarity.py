import unittest

from uncertainty.analysis.fixation_sequence_similarity import (
    compute_sequence_similarity_rows,
    lcs_similarity,
    multiset_overlap,
    unique_jaccard,
)
from scripts.analysis.plot_fixation_sequence_similarity import load_random_length_matched_sequences


class FixationSequenceSimilarityTests(unittest.TestCase):
    def test_unique_jaccard_ignores_order_and_repeats(self):
        self.assertEqual(unique_jaccard([3, 8, 11, 8], [8, 3, 11]), 1.0)
        self.assertAlmostEqual(unique_jaccard([1, 2, 3], [2, 3, 4]), 0.5)

    def test_multiset_overlap_preserves_repeat_counts(self):
        self.assertAlmostEqual(multiset_overlap([3, 8, 8, 11], [3, 8, 11]), 0.75)
        self.assertEqual(multiset_overlap([], []), 1.0)

    def test_lcs_similarity_allows_gaps_but_preserves_order(self):
        self.assertAlmostEqual(lcs_similarity([3, 8, 2, 11], [3, 2, 11]), 0.75)
        self.assertAlmostEqual(lcs_similarity([3, 8, 11], [11, 8, 3]), 1.0 / 3.0)

    def test_compute_rows_aligns_shared_trials(self):
        rows = compute_sequence_similarity_rows(
            dataset="demo",
            real_sequences={1: [1, 2, 3], 2: [4]},
            candidate_sequences={1: [2, 1, 3], 3: [4]},
            source="model",
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["trial_uid"], 1)
        self.assertEqual(rows[0]["unique_jaccard"], 1.0)
        self.assertEqual(rows[0]["real_len"], 3)
        self.assertEqual(rows[0]["candidate_len"], 3)

    def test_random_length_matched_sequences_are_reproducible(self):
        real = {1: [1, 2, 3], 2: [], 3: [4, 5]}
        first = load_random_length_matched_sequences(real, seed=7, node_count=14)
        second = load_random_length_matched_sequences(real, seed=7, node_count=14)
        self.assertEqual(first, second)
        self.assertEqual({key: len(value) for key, value in first.items()}, {1: 3, 2: 0, 3: 2})
        for sequence in first.values():
            for node in sequence:
                self.assertGreaterEqual(node, 1)
                self.assertLessEqual(node, 14)


if __name__ == "__main__":
    unittest.main()
