from math import isnan
from unittest import TestCase

from scripts.analysis.figure1.supp.conditional_errors import conditional_counts


class ConditionalErrorTests(TestCase):
    def test_only_correct_prefixes_reach_the_next_level(self):
        # Letters after the first deviation can include ties on a different branch.
        choices = ["CTT"] * 40 + ["ICT"] * 30 + ["III"] * 10 + ["IIC"] * 20
        rows = list(conditional_counts("IIC", choices))
        self.assertEqual([r["eligible"] for r in rows], [100, 60, 30])
        self.assertEqual([r["errors"] for r in rows], [40, 30, 10])
        self.assertEqual([r["error_rate"] for r in rows], [0.4, 0.5, 1 / 3])

    def test_no_eligible_trials_is_distinct_from_zero_errors(self):
        first, second, third = conditional_counts("ICC", ["IIT", "III"])
        self.assertEqual(first["error_rate"], 0)
        self.assertEqual(second["error_rate"], 1)
        self.assertEqual(third["eligible"], 0)
        self.assertTrue(isnan(third["error_rate"]))
