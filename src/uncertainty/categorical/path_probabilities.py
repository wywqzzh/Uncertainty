"""Exact optimal-path probabilities for independent six-category node beliefs."""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def path_choice_probabilities(beliefs: np.ndarray, paths: np.ndarray) -> np.ndarray:
    """Return eight optimal-path probabilities, splitting ties uniformly.

    ``beliefs`` is (14, 6), with independent node values 1..6 and normalized
    probability rows. ``paths`` is the current TaskGeometry.paths: (8, 3),
    external node IDs 1..14, sibling paths adjacent and left subtree first.
    Inputs are not modified. This computes path probabilities, not a belief
    update or the fitted behavioral choice policy.
    """
    # mass stores P(maximum score, tie count). choice additionally includes
    # the probability of selecting a path uniformly among those tied winners.
    branch_mass = np.zeros((4, 13, 3), dtype=np.float64)
    branch_choice = np.zeros((4, 2, 13, 3), dtype=np.float64)

    # Compare each sibling leaf pair directly, then add their common parent.
    for branch in range(4):
        parent = paths[2 * branch, 1] - 1
        left_leaf = paths[2 * branch, 2] - 1
        right_leaf = paths[2 * branch + 1, 2] - 1
        left_below = 0.0
        right_below = 0.0
        for leaf_value in range(1, 7):
            left_prob = beliefs[left_leaf, leaf_value - 1]
            right_prob = beliefs[right_leaf, leaf_value - 1]
            left_win = left_prob * right_below
            right_win = right_prob * left_below
            tie = left_prob * right_prob
            for parent_value in range(1, 7):
                prob = beliefs[parent, parent_value - 1]
                score = parent_value + leaf_value
                branch_mass[branch, score, 1] += prob * (left_win + right_win)
                branch_choice[branch, 0, score, 1] += prob * left_win
                branch_choice[branch, 1, score, 1] += prob * right_win
                branch_mass[branch, score, 2] += prob * tie
                branch_choice[branch, 0, score, 2] += 0.5 * prob * tie
                branch_choice[branch, 1, score, 2] += 0.5 * prob * tie
            left_below += left_prob
            right_below += right_prob

    subtree_mass = np.zeros((2, 13, 5), dtype=np.float64)
    subtree_choice = np.zeros((2, 4, 13, 5), dtype=np.float64)

    # Merge each pair of branches. CDFs handle unequal scores; tied scores
    # reweight the already-uniform local choices by their share of all ties.
    for side in range(2):
        left = 2 * side
        right = left + 1
        left_below = 0.0
        right_below = 0.0
        for score in range(2, 13):
            for ties in range(1, 3):
                subtree_mass[side, score, ties] += (
                    branch_mass[left, score, ties] * right_below
                    + branch_mass[right, score, ties] * left_below
                )
                for path in range(2):
                    subtree_choice[side, path, score, ties] += (
                        branch_choice[left, path, score, ties] * right_below
                    )
                    subtree_choice[side, path + 2, score, ties] += (
                        branch_choice[right, path, score, ties] * left_below
                    )
            for left_ties in range(1, 3):
                left_prob = branch_mass[left, score, left_ties]
                if left_prob == 0.0:
                    continue
                for right_ties in range(1, 3):
                    right_prob = branch_mass[right, score, right_ties]
                    if right_prob == 0.0:
                        continue
                    ties = left_ties + right_ties
                    subtree_mass[side, score, ties] += left_prob * right_prob
                    left_weight = right_prob * (left_ties / ties)
                    right_weight = left_prob * (right_ties / ties)
                    for path in range(2):
                        subtree_choice[side, path, score, ties] += (
                            branch_choice[left, path, score, left_ties] * left_weight
                        )
                        subtree_choice[side, path + 2, score, ties] += (
                            branch_choice[right, path, score, right_ties] * right_weight
                        )
            left_below += branch_mass[left, score, 1] + branch_mass[left, score, 2]
            right_below += branch_mass[right, score, 1] + branch_mass[right, score, 2]

    root_mass = np.zeros((2, 19, 5), dtype=np.float64)
    root_choice = np.zeros((2, 4, 19, 5), dtype=np.float64)

    # A common root shifts all four path scores without changing their choices.
    for side in range(2):
        root = paths[4 * side, 0] - 1
        for score in range(2, 13):
            for ties in range(1, 5):
                prob = subtree_mass[side, score, ties]
                if prob == 0.0:
                    continue
                for value in range(1, 7):
                    root_prob = beliefs[root, value - 1]
                    shifted_score = score + value
                    root_mass[side, shifted_score, ties] += prob * root_prob
                    for path in range(4):
                        root_choice[side, path, shifted_score, ties] += (
                            subtree_choice[side, path, score, ties] * root_prob
                        )

    # At the final merge only the eight answers are needed, not another message.
    probabilities = np.zeros(8, dtype=np.float64)
    left_below = 0.0
    right_below = 0.0
    for score in range(3, 19):
        for ties in range(1, 5):
            for path in range(4):
                probabilities[path] += root_choice[0, path, score, ties] * right_below
                probabilities[path + 4] += root_choice[1, path, score, ties] * left_below
        for left_ties in range(1, 5):
            left_prob = root_mass[0, score, left_ties]
            if left_prob == 0.0:
                continue
            for right_ties in range(1, 5):
                right_prob = root_mass[1, score, right_ties]
                if right_prob == 0.0:
                    continue
                ties = left_ties + right_ties
                left_weight = right_prob * (left_ties / ties)
                right_weight = left_prob * (right_ties / ties)
                for path in range(4):
                    probabilities[path] += root_choice[0, path, score, left_ties] * left_weight
                    probabilities[path + 4] += root_choice[1, path, score, right_ties] * right_weight
        for ties in range(1, 5):
            left_below += root_mass[0, score, ties]
            right_below += root_mass[1, score, ties]
    return probabilities / probabilities.sum()
