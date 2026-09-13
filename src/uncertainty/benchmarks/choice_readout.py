"""Independent terminal choice mathematics; no exploration parameters or eye loss.

Inputs are frozen terminal beliefs, including center-updated empty trials.
The linear head reuses categorical path_features/choice_score_gradient. The
600-parameter MLP maps [14 means/6, 14 normalized entropies] through 16 tanh
units to eight paths, with both layer intercepts. Training uses mean choice
cross entropy plus lambda times mean squared network parameters only. Validation
uses unregularized choice NLL, never eye accuracy, gamma, or an accuracy surrogate.
Torch is optional until network construction/training; saved-state replay is NumPy.
"""

import numpy as np

from uncertainty.categorical.decision import path_features, choice_score_gradient
from uncertainty.categorical.generative import belief_statistics


def terminal_features(beliefs, value_levels, paths):
    """Return linear (N,8,2) and neural (N,28) float64 features, without labels."""
    beliefs = np.asarray(beliefs, dtype=np.float64)
    if beliefs.ndim != 3 or beliefs.shape[1:] != (14, 6) or not beliefs.shape[0] or not np.isfinite(beliefs).all():
        raise ValueError('terminal beliefs must be finite nonempty (N,14,6).')
    if not np.array_equal(value_levels, np.arange(1, 7)):
        raise ValueError('choice readouts require the fixed value levels 1..6.')
    means, entropy = belief_statistics(beliefs.reshape(-1, 6), value_levels)
    means, entropy = means.reshape(-1, 14), entropy.reshape(-1, 14)
    linear = np.stack([path_features(mu, h, paths) for mu, h in zip(means, entropy)])
    return linear, np.concatenate((means / 6., entropy), axis=1)


def linear_loss_gradient(coefficients, features, targets):
    """Mean convex choice NLL and gradient; targets use path indices 0..7."""
    if not np.asarray(targets).size:
        raise ValueError('choice loss requires at least one trial.')
    loss, gradient = choice_score_gradient(features, targets, coefficients)
    return loss / len(targets), gradient / len(targets)


def make_network():
    """Create a float64 CPU 28->16 tanh->8 network; caller owns seed/device."""
    import torch
    from torch import nn
    return nn.Sequential(nn.Linear(28, 16, dtype=torch.float64), nn.Tanh(),
                         nn.Linear(16, 8, dtype=torch.float64))


def network_loss(logits, targets, *, new_parameters=(), regularization=0.):
    """Mean CE plus mean-square network penalty; prevalidate tensor contents."""
    import torch
    if logits.ndim != 2 or logits.shape[1] != 8 or not logits.shape[0]:
        raise ValueError('choice logits must be nonempty (N,8).')
    if logits.dtype != torch.float64:
        raise TypeError('choice logits must use float64.')
    if targets.shape != (logits.shape[0],) or targets.dtype != torch.int64:
        raise ValueError('choice targets must be int64 (N,), path indices 0..7.')
    if not np.isfinite(regularization) or regularization < 0:
        raise ValueError('regularization must be finite and nonnegative.')
    loss = torch.nn.functional.cross_entropy(logits, targets)
    if regularization:
        parameters = tuple(new_parameters)
        size = sum(p.numel() for p in parameters)
        if not size:
            raise ValueError('regularization requires network parameters.')
        loss = loss + regularization * sum(p.square().sum() for p in parameters) / size
    return loss


def network_logits(weights, inputs):
    """Replay saved network.state_dict() NumPy arrays without importing torch."""
    inputs = np.asarray(inputs, dtype=np.float64)
    if inputs.ndim != 2 or inputs.shape[1] != 28 or not np.isfinite(inputs).all():
        raise ValueError('network inputs must be finite (N,28).')
    arrays = []
    for key, shape in (('0.weight', (16, 28)), ('0.bias', (16,)), ('2.weight', (8, 16)), ('2.bias', (8,))):
        value = np.asarray(weights[key], dtype=np.float64)
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f'invalid saved choice parameter: {key}')
        arrays.append(value)
    first, first_bias, second, second_bias = arrays
    return np.tanh(inputs @ first.T + first_bias) @ second.T + second_bias


__all__ = ['terminal_features', 'linear_loss_gradient', 'make_network', 'network_loss', 'network_logits']
