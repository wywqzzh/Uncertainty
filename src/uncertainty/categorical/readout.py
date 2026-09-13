"""Belief-to-logit maps. Bias and optional information terms stay additive.

Inputs may have leading batch dimensions. Global readouts use means / 6 and
normalized entropy, matching the retained experiments. No belief update or
optimizer lives in this module; Torch is imported only for network creation.
"""

from __future__ import annotations

import numpy as np
from numba import njit


def parameter_count(kind, hidden_size=16):
    if kind == "local":
        return 0
    if kind == "linear":
        return 28 * 14 + 14
    if kind == "mlp" and isinstance(hidden_size, (int, np.integer)) and hidden_size > 0:
        return 28 * hidden_size + hidden_size + hidden_size * 14 + 14
    raise ValueError("readout must be local, linear or mlp with a positive integer hidden size.")


def parameter_names(kind, hidden_size=16):
    return tuple(f"readout_{i}" for i in range(parameter_count(kind, hidden_size)))


@njit(cache=True)
def _hidden_state(means, entropy, weights, hidden_size):
    hidden = weights[28 * hidden_size:29 * hidden_size].copy()
    for i in range(28):
        feature = means[i] / 6.0 if i < 14 else entropy[i - 14]
        for k in range(hidden_size):
            hidden[k] += feature * weights[i * hidden_size + k]
    return np.tanh(hidden)


@njit(cache=True)
def fill_global_logits(means, entropy, weights, kind, hidden_size, logits):
    """Compiled linear (1) or tanh MLP (2), using C-order weight matrices."""
    if kind == 1:
        logits[:] = weights[392:406]
        for i in range(28):
            feature = means[i] / 6.0 if i < 14 else entropy[i - 14]
            for j in range(14):
                logits[j] += feature * weights[i * 14 + j]
    else:
        hidden = _hidden_state(means, entropy, weights, hidden_size)
        offset = 29 * hidden_size
        logits[:] = weights[offset + hidden_size * 14:offset + hidden_size * 14 + 14]
        for k in range(hidden_size):
            for j in range(14):
                logits[j] += hidden[k] * weights[offset + k * 14 + j]


@njit(cache=True)
def accumulate_global_gradient(means, entropy, weights, kind, hidden_size, residual, gradient):
    """Accumulate the vector-Jacobian product into the flat weight gradient."""
    if kind == 1:
        for i in range(28):
            feature = means[i] / 6.0 if i < 14 else entropy[i - 14]
            for j in range(14):
                gradient[i * 14 + j] += feature * residual[j]
        gradient[392:406] += residual
    else:
        hidden = _hidden_state(means, entropy, weights, hidden_size)
        offset = 29 * hidden_size
        gradient[offset + hidden_size * 14:offset + hidden_size * 14 + 14] += residual
        for k in range(hidden_size):
            error = 0.0
            for j in range(14):
                gradient[offset + k * 14 + j] += hidden[k] * residual[j]
                error += weights[offset + k * 14 + j] * residual[j]
            error *= 1.0 - hidden[k] * hidden[k]
            gradient[28 * hidden_size + k] += error
            for i in range(28):
                feature = means[i] / 6.0 if i < 14 else entropy[i - 14]
                gradient[i * hidden_size + k] += feature * error


def summary_inputs(means, entropy):
    """Pack (...,14) summaries into (...,28) global inputs."""
    means = np.asarray(means, dtype=np.float64)
    entropy = np.asarray(entropy, dtype=np.float64)
    if means.shape != entropy.shape or means.ndim == 0 or means.shape[-1] != 14:
        raise ValueError("means and entropy must have matching (...,14) shapes.")
    return np.concatenate((means / 6.0, entropy), axis=-1)


def local_logits(means, entropy, beta_value, beta_uncertainty, *,
                 value_offset=0.0, value_scale=1.0):
    """Shared node coefficients; scaling is supplied by the model configuration."""
    return (beta_value * (np.asarray(means) - value_offset) * value_scale
            + beta_uncertainty * np.asarray(entropy))


def linear_logits(inputs, weights, intercept):
    """Map (...,28) inputs using (28,14) weights and (14,) intercepts."""
    return inputs @ weights + intercept


def make_mlp(input_size, hidden_size):
    """Construct the retained float64 tanh readout; caller owns RNG/device."""
    import torch
    from torch import nn

    if input_size <= 0 or hidden_size <= 0:
        raise ValueError("network widths must be positive.")
    return nn.Sequential(
        nn.Linear(input_size, hidden_size, dtype=torch.float64),
        nn.Tanh(),
        nn.Linear(hidden_size, 14, dtype=torch.float64),
    )
