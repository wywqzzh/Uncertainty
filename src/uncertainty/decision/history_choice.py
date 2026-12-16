"""Path logits from observed fixation IDs alone, at the observed stopping time."""

import numpy as np
from scipy.special import log_softmax


class HistoryChoice:
    """Index visits once. Each lag counts all subsequent fixations, at any depth."""

    def __init__(self, fixations, lengths, geometry):
        self.paths = geometry.paths
        self.shape = (len(lengths), geometry.node_count + 1)
        depth = np.zeros(self.shape[1], dtype=int)
        depth[self.paths] = np.arange(3)
        trial, time = np.nonzero(np.arange(fixations.shape[1]) < lengths[:, None])
        nodes = fixations[trial, time]
        if np.any((nodes < 1) | (nodes > geometry.node_count)):
            raise ValueError("Invalid fixation node")
        self.index = trial * self.shape[1] + nodes
        self.depth = depth[nodes]
        self.lag = lengths[trial] - time - 1
        self.ages = np.arange(fixations.shape[1])

    def _features(self, powers):
        visits = np.bincount(
            self.index, weights=powers[self.depth, self.lag], minlength=np.prod(self.shape)
        )
        return visits.reshape(self.shape)[:, self.paths]

    def log_probabilities(self, retention, weights):
        powers = np.asarray(retention)[:, None] ** self.ages
        return log_softmax(self._features(powers) @ weights, axis=1)

    def loss_gradient(self, theta, labels):
        """Mean choice NLL and analytic derivatives for three retentions and three weights."""
        retention, weights = theta[:3], theta[3:]
        powers = retention[:, None] ** self.ages
        derivative = np.zeros_like(powers)
        derivative[:, 1:] = powers[:, :-1] * self.ages[1:]
        features = self._features(powers)
        lp = log_softmax(features @ weights, axis=1)
        target = (np.arange(len(labels)), labels)
        residual = np.exp(lp)
        residual[target] -= 1
        residual /= len(labels)
        grad_r = weights * np.einsum("np,npd->d", residual, self._features(derivative))
        grad_w = np.einsum("np,npd->d", residual, features)
        return -lp[target].mean(), np.r_[grad_r, grad_w]
