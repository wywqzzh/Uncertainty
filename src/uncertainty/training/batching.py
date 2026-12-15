"""Condition-balanced trial batches shared by joint fits."""

import math

import numpy as np


def balanced_indices(sizes, batch_size, rng):
    """Equal condition batches; reshuffle smaller conditions after each pass."""
    steps = math.ceil(max(sizes) / batch_size)
    count = steps * batch_size
    orders = []
    for size in sizes:
        orders.append(
            np.concatenate([rng.permutation(size) for _ in range(math.ceil(count / size))])[:count]
        )
    for start in range(0, count, batch_size):
        yield [order[start : start + batch_size] for order in orders]
