from unittest import TestCase

import numpy as np

from scripts.analysis.figure1.step2_branch_decisions import second_branch
from uncertainty.task import make_geometry


class BranchLevelTests(TestCase):
    def test_use_entered_subtree_after_suboptimal_first_choice(self):
        # The left subtree wins overall. In the right subtree, 5 + 1 loses to 2 + 6.
        values = np.array([[6, 1, 6, 1, 5, 2, 6, 1, 1, 1, 1, 1, 6, 1]])
        result = second_branch(
            values, np.array([[2, 6, 14]]) - 1, make_geometry(1).paths - 1, ["day"]
        )
        self.assertEqual(result.group.iloc[0], "Incongruent")
        self.assertTrue(result.correct.iloc[0])

    def test_immediate_tie_and_attainable_value_tie_are_distinct(self):
        values = np.array(
            [
                [5, 1, 3, 3, 1, 1, 5, 1, 1, 2, 1, 1, 1, 1],
                [5, 1, 3, 6, 1, 1, 5, 1, 1, 2, 1, 1, 1, 1],
            ]
        )
        result = second_branch(
            values, np.array([[1, 3, 7], [1, 3, 7]]) - 1, make_geometry(1).paths - 1, ["a", "b"]
        )
        self.assertEqual(result.group.tolist(), ["Immediate tie", "Value tie"])
        self.assertTrue(result.correct.iloc[0])
