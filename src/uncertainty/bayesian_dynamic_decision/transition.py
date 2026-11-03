"""First-order fixation transitions conditioned on a known start and length."""

import numpy as np


class TransitionModel:
    def __init__(self, probabilities):
        self.probabilities = np.asarray(probabilities, dtype=np.float64)

    @classmethod
    def fit(cls, sequences, pseudocount=0.5):
        counts = np.full((14, 14), pseudocount, dtype=np.float64)
        np.fill_diagonal(counts, 0.0)
        for sequence in sequences:
            nodes = np.asarray(sequence, dtype=int) - 1
            np.add.at(counts, (nodes[:-1], nodes[1:]), 1)
        return cls(counts / counts.sum(axis=1, keepdims=True))

    def predict(self, current_node):
        return self.probabilities[np.asarray(current_node) - 1]

    def sample(self, initial_node, length, repeats, rng):
        sequence = np.empty((repeats, length), dtype=np.int8)
        if length == 0:
            return sequence
        sequence[:, 0] = initial_node
        cdf = self.probabilities.cumsum(axis=1)
        cdf[:, -1] = 1.0
        for t in range(1, length):
            sequence[:, t] = (rng.random(repeats)[:, None] >= cdf[sequence[:, t - 1] - 1]).sum(
                axis=1
            ) + 1
        return sequence

    def nll(self, sequence):
        nodes = np.asarray(sequence, dtype=int) - 1
        return -np.log(self.probabilities[nodes[:-1], nodes[1:]]).sum()
