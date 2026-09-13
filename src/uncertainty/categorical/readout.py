"""Belief-to-logit maps. Bias and optional information terms stay additive.

Inputs may have leading batch dimensions. Global readouts use means / 6 and
normalized entropy, matching the retained experiments. No belief update or
optimizer lives in this module; Torch is imported only for network creation.
"""

from __future__ import annotations

import numpy as np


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
