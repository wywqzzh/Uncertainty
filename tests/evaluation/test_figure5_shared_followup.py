"""Reassign shared fixations by the immediate next gaze or terminal choice."""

import unittest

from scripts.analysis.figure5.search import classify, with_choice


class TestSharedFollowup(unittest.TestCase):
    def test_immediate_stop_requires_exact_choice(self):
        self.assertEqual(with_choice("Stop", "Shared", "P1", "P1"), "Confirmation")
        # P2 shares both leading nodes with P1 but ends at a different leaf.
        self.assertEqual(with_choice("Stop", "Shared", "P1", "P2"), "Shared")
        self.assertEqual(with_choice("Other", "Shared", "P1", "P1"), "Shared")
        self.assertEqual(with_choice(None, "Alternative", "P1", "P1"), "Alternative")

    def test_shared_uses_exactly_one_further_fixation(self):
        # P1: 1,3,7. P2: 1,3,8. P3: 1,4,9. Shared nodes: 1,3.
        for suffix, further, revised in (
            ([], "Stop", "Shared"),
            ([7], "Confirmation", "Confirmation"),
            ([4], "Alternative", "Alternative"),
            ([1, 7], "Shared", "Shared"),
            ([3, 8], "Shared", "Shared"),
            ([2, 7], "Other", "Shared"),
        ):
            with self.subTest(suffix=suffix):
                result = classify(0, [1, 2], [7, 1, *suffix], 1)
                self.assertEqual(result, ("Shared", further, revised))

    def test_unshared_does_not_change(self):
        for node, label in ((7, "Confirmation"), (9, "Alternative"), (12, "Other")):
            result = classify(0, [1, 2], [1, node, 3], 1)
            self.assertEqual(result, (label, None, label))
