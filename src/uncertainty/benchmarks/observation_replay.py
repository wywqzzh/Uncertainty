"""Historical O0/Oc/Op/Oconf/Orep replay for saved choice experiments.

Not a configurable branch of the maintained categorical model.
"""

from dataclasses import replace
import math
from typing import NamedTuple

import numpy as np
from numba import njit

from uncertainty.categorical.generative import (
    CategoricalConfig, CategoricalData, CategoricalParams,
    _enumerated_update_inplace, _fill_belief_statistics,
    _fill_observation_kernels, _pack_params, _validate_geometry,
)
from uncertainty.task import TaskGeometry


class BeliefReplay(NamedTuple):
    """Trial-major pre-prediction arrays, with no padding or policy outputs."""

    beliefs: np.ndarray
    means: np.ndarray
    entropy: np.ndarray
    current: np.ndarray
    terminal_beliefs: np.ndarray


@njit(cache=True)
def _tempered_update_inplace(belief, true_value, kernel, alpha, workspace, log_posterior):
    """Temper subjective evidence, retaining the original observation weights/support."""
    workspace[:] = 0.0
    for observation in range(6):
        weight = kernel[observation, true_value]
        if weight == 0.0:
            continue
        maximum = -np.inf
        for value in range(6):
            log_posterior[value] = -np.inf
            if belief[value] > 0.0 and kernel[observation, value] > 0.0:
                log_posterior[value] = (math.log(belief[value])
                                        + alpha * math.log(kernel[observation, value]))
                maximum = max(maximum, log_posterior[value])
        if not math.isfinite(maximum):
            raise ValueError("tempered observation has zero predictive probability.")
        denominator = 0.0
        for value in range(6):
            log_posterior[value] = math.exp(log_posterior[value] - maximum)
            denominator += log_posterior[value]
        for value in range(6):
            workspace[value] += weight * log_posterior[value] / denominator
    total = workspace.sum()
    if total <= 0.0 or not math.isfinite(total):
        raise ValueError("tempered posterior is invalid.")
    for value in range(6):
        belief[value] = workspace[value] / total


@njit(cache=True)
def _replay_beliefs(value_indices, fixations, lengths, prior, levels, kernels, variant, strength):
    count = value_indices.shape[0]
    predictions = int(lengths.sum())
    beliefs = np.empty((predictions, 14, 6), dtype=np.float64)
    means = np.empty((predictions, 14), dtype=np.float64)
    entropy = np.empty((predictions, 14), dtype=np.float64)
    current = np.empty(predictions, dtype=np.int64)
    terminal = np.empty((count, 14, 6), dtype=np.float64)
    belief = np.empty((14, 6), dtype=np.float64)
    workspace = np.empty(6, dtype=np.float64)
    log_posterior = np.empty(6, dtype=np.float64)
    visits = np.empty(14, dtype=np.int64)

    # Kernel changes affect both branch generation and assimilation, unlike Orep.
    if variant == 1 and strength != 1.0:
        kernels[0] = strength * kernels[0] + (1.0 - strength) / 6.0
    elif variant == 2 and strength != 1.0:
        for source in range(1, 15):
            for node in range(14):
                if node != source - 1:
                    kernels[source, node] = strength * kernels[source, node] + (1.0 - strength) / 6.0

    prediction = 0
    for trial in range(count):
        visits[:] = 0
        for node in range(14):
            belief[node] = prior
            _enumerated_update_inplace(belief[node], value_indices[trial, node], kernels[0, node], workspace)
        previous = 0
        for step in range(lengths[trial]):
            beliefs[prediction] = belief
            _fill_belief_statistics(belief, levels, means[prediction], entropy[prediction])
            current[prediction] = previous
            fixation = fixations[trial, step]
            for node in range(14):
                if variant == 4 and strength > 0.0 and node == fixation - 1 and visits[node] > 0:
                    alpha = 1.0 / (1.0 + strength * visits[node])
                    _tempered_update_inplace(belief[node], value_indices[trial, node],
                                              kernels[fixation, node], alpha, workspace, log_posterior)
                else:
                    _enumerated_update_inplace(belief[node], value_indices[trial, node],
                                               kernels[fixation, node], workspace)
            visits[fixation - 1] += 1
            previous = fixation
            prediction += 1
        terminal[trial] = belief
    return beliefs, means, entropy, current, terminal


def replay_beliefs(
    data: CategoricalData,
    geometry: TaskGeometry,
    config: CategoricalConfig,
    params: CategoricalParams,
    variant: str = "O0",
    strength: float = 1.0,
) -> BeliefReplay:
    """Replay observations without evaluating a policy or using terminal labels.

    Outputs are ``beliefs (P,14,6)``, raw ``means (P,14)``, normalized
    ``entropy (P,14)``, ``current (P,)`` and ``terminal_beliefs (N,14,6)``.
    P is sum(data.lengths); current is 0 before the first fixation and otherwise
    the previous external node ID (1..14). Empty trials retain their post-center
    terminal belief. All probability/statistic arrays are float64.

    Strength is eta in [0,1] for Oc/Op/Oconf and rho in [0,10] for Orep.
    O0 ignores strength (still validated in [0,1]). Oc/Op at 1 and Oconf/Orep
    at 0 reproduce O0. Only Orep tempers the posterior rather than the kernel.
    Forgetting is unsupported and rejected; no MI or policy is computed.
    """
    variants = ("O0", "Oc", "Op", "Oconf", "Orep")
    if variant not in variants:
        raise ValueError(f"variant must be one of {variants}.")
    upper = 10.0 if variant == "Orep" else 1.0
    if not np.isscalar(strength) or not np.isfinite(strength) or not 0.0 <= strength <= upper:
        raise ValueError(f"strength must be finite and in [0, {upper}].")
    if config.forgetting:
        raise ValueError("observation variants do not support forgetting.")
    _validate_geometry(geometry)
    if variant == "Oconf" and strength != 0.0:
        uniform_wrong = (np.ones((6, 6), dtype=np.float64) - np.eye(6)) / 5.0
        config = replace(config, confusion=(1.0 - strength) * config.confusion + strength * uniform_wrong)
    kernels = np.empty((15, 14, 6, 6), dtype=np.float64)
    _fill_observation_kernels(geometry.distances, config.confusion, _pack_params(config, params), kernels)
    return BeliefReplay(*_replay_beliefs(
        data.value_indices, data.fixations, data.lengths, config.prior,
        config.value_levels, kernels, variants.index(variant), float(strength),
    ))
