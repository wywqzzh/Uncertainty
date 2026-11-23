"""Independent NumPy convolution and posterior comparison audit."""

import numpy as np
from scipy.special import expit, softmax


def posterior_winner(nodes, paths):
    """Integrate the number of tied maximizers with scalar tree operations."""
    abscissa, weights = np.polynomial.legendre.leggauss(4)
    result = np.zeros(8)
    for x, weight in zip((abscissa + 1) / 2, weights / 2):
        # Each entry is (ordinary maximum PMF, tie-count generating PMF).
        def maximum(left, right):
            p, a = left
            q, b = right
            below_p, below_q = np.r_[0, np.cumsum(p)[:-1]], np.r_[0, np.cumsum(q)[:-1]]
            return p * below_q + q * below_p + p * q, a * below_q + b * below_p + a * b

        def add(node, pair):
            return tuple(np.convolve(node, item) for item in pair)

        leaves = [(nodes[path[2]], x * nodes[path[2]]) for path in paths]
        branches = [
            add(nodes[paths[2 * i, 1]], maximum(leaves[2 * i], leaves[2 * i + 1])) for i in range(4)
        ]
        halves = [
            add(nodes[paths[4 * i, 0]], maximum(branches[2 * i], branches[2 * i + 1])) for i in range(2)
        ]
        for p, (root, middle, leaf) in enumerate(paths):
            winning = nodes[leaf].copy()
            for competitor, parent in (
                (leaves[p ^ 1], middle),
                (branches[(p // 2) ^ 1], root),
                (halves[(p // 4) ^ 1], None),
            ):
                pmf, ties = competitor
                winning *= np.r_[0, np.cumsum(pmf)[:-1]] + ties
                if parent is not None:
                    winning = np.convolve(nodes[parent], winning)
            result[p] += weight * winning.sum()
    return result


def decision(model, nodes, base_fixation):
    paths = model.path_rewards.path_nodes.cpu().numpy()
    choice = posterior_winner(nodes, paths)
    largest = np.clip(choice.max(), 1e-12, 1 - 1e-12)
    stop = float(model.stop_bias) + float(model.confidence_weight) * np.log(largest / (1 - largest))
    return softmax(base_fixation), choice, expit(stop)
