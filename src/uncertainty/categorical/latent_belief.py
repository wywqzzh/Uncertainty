"""Fixed-observation Monte Carlo perception histories for plan section 8.

``prepare_observation_kernels(geometry, config, params)`` reuses the categorical
kernel on raw observation distances. ``sample_perception_history`` handles one
trial, returning predecision beliefs (T,M,14,6) and optionally terminal beliefs
(M,14,6). It samples observations, applies the shared standard Bayes update,
and never averages beliefs, resamples particles, or reads a future choice.
Sampling is independent of policy weights. Save integration_seed separately
from fit seeds; the seed is paired with the stable trial_id, not a batch index.

``mixture_loss_gradient(logits, targets)`` returns
(loss_sum, nll_sum, probabilities, gradient, ess). Inputs are (T,M,14) logits
and external targets 1..14. Uniform initial weights are filtered by past actual
fixations. The reverse pass differentiates through that filtering history, not
just the current prediction. Accuracy uses the mixture log probabilities.
No parameter/gamma regularization or prediction-count normalization is added.

ESS[t] = 1 / sum_m w[t,m]**2 is measured BEFORE observing target t; ESS[0]=M.
Low ESS diagnoses weight concentration, not accuracy or convergence. These
finite-M estimates are Monte Carlo approximations: integration-seed and M
convergence checks remain necessary before any formal experiment. No formal
fit, resampling scheme, stopping model, or observation-parameter gradient is
implemented here. Cache at trial granularity to control memory.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from .generative import (
    _bayesian_update_inplace,
    _fill_observation_kernels,
    _pack_params,
    _validate_geometry,
)


def prepare_observation_kernels(geometry, config, params):
    """Return fixed (15,14,6,6) kernels, indexed [source,node,observation,value].

    Source 0 is center; array node indices 0..13 denote external nodes 1..14.
    Policy feature normalization has no effect on observation distances.
    Forgetting is outside this sampler; use a configuration without it.
    """
    if config.forgetting or params.retention not in (None, 1.):
        raise ValueError("perception histories require forgetting to be disabled.")
    _validate_geometry(geometry)
    packed = _pack_params(config, params)
    kernels = np.empty((15, 14, 6, 6), dtype=np.float64)
    _fill_observation_kernels(geometry.distances, config.confusion, packed, kernels)
    return kernels


def _integer(value, name, minimum=0):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or value < minimum):
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def _node_sequence(values, name):
    array = np.asarray(values)
    if (array.ndim != 1 or (array.size and array.dtype.kind not in "iu")
            or np.any(array < 1) or np.any(array > 14)):
        raise ValueError(f"{name} must be a vector of external node IDs 1..14.")
    return np.ascontiguousarray(array, dtype=np.int64)


@njit(cache=True)
def _sample_history(value_indices, fixations, prior, kernels, uniforms):
    steps, particles = fixations.size, uniforms.shape[1]
    states = np.empty((steps, particles, 14, 6))
    belief = np.empty((particles, 14, 6))
    for particle in range(particles):
        for node in range(14):
            belief[particle, node] = prior
    for update in range(uniforms.shape[0]):
        source = 0 if update == 0 else fixations[update - 1]
        for particle in range(particles):
            for node in range(14):
                kernel = kernels[source, node]
                # Search only positive-mass categories, preserving exact zeros.
                draw = uniforms[update, particle, node]
                cumulative = 0.
                observation = 0
                for category in range(6):
                    mass = kernel[category, value_indices[node]]
                    if mass > 0.:
                        observation = category
                        cumulative += mass
                        if draw < cumulative:
                            break
                _bayesian_update_inplace(belief[particle, node], observation, kernel)
        if update < steps:
            states[update] = belief
    return states, belief


def sample_perception_history(value_indices, fixations, prior, kernels, *, particles,
                              integration_seed, trial_id, return_terminal=False):
    """Sample one trial; return (predecision_beliefs, terminal_beliefs_or_None).

    value_indices: integer (14,), categorical indices 0..5 from CategoricalData.
    fixations: (T,) external nodes 1..14, without padding. prior: positive (6,).
    kernels: (15,14,6,6), column-normalized observations conditional on value.

    At t=0 the center has already updated belief; at t>0 only fixations[:t]
    have updated it. Terminal belief also includes the final actual fixation.
    A zero-fixation trial has empty states and an optional center-updated terminal.
    Time-major draws preserve prefixes when future fixations/length change or
    terminal output is toggled. A local SeedSequence([integration_seed,trial_id])
    makes results independent of trial processing order and global RNG state.
    Particle-count changes do not promise nested/common random draws.
    """
    particles = _integer(particles, "particles", 1)
    integration_seed = _integer(integration_seed, "integration_seed")
    trial_id = _integer(trial_id, "trial_id")
    if not isinstance(return_terminal, (bool, np.bool_)):
        raise ValueError("return_terminal must be boolean.")
    values = np.asarray(value_indices)
    if (values.shape != (14,) or values.dtype.kind not in "iu"
            or np.any(values < 0) or np.any(values >= 6)):
        raise ValueError("value_indices must be integer (14,) with categories 0..5.")
    fixations = _node_sequence(fixations, "fixations")
    prior = np.asarray(prior, dtype=np.float64)
    if (prior.shape != (6,) or not np.all(np.isfinite(prior)) or np.any(prior <= 0)
            or not np.isclose(prior.sum(), 1., rtol=0., atol=1e-12)):
        raise ValueError("prior must be a strictly positive normalized (6,) vector.")
    kernels = np.asarray(kernels, dtype=np.float64)
    if (kernels.shape != (15, 14, 6, 6) or not np.all(np.isfinite(kernels))
            or np.any(kernels < 0) or np.any(kernels > 1)
            or not np.allclose(kernels.sum(axis=2), 1., rtol=0., atol=1e-12)):
        raise ValueError("kernels must be finite (15,14,6,6) column-stochastic matrices.")
    rng = np.random.default_rng(np.random.SeedSequence([integration_seed, trial_id]))
    updates = fixations.size + int(return_terminal)
    uniforms = rng.random((updates, particles, 14))
    states, terminal = _sample_history(np.ascontiguousarray(values, dtype=np.int64), fixations,
                                       prior, kernels, uniforms)
    return states, terminal if return_terminal else None


@njit(cache=True, inline="always")
def _sigmoid(value):
    if value >= 0.:
        return 1. / (1. + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1. + exponential)


@njit(cache=True)
def _mixture_loss_gradient(logits, targets, accuracy_lambda, tau):
    steps, particles, nodes = logits.shape
    # Reuse the log-policy buffer for the output gradient during reverse time.
    gradient = np.empty_like(logits)
    logweights = np.empty((steps, particles))
    logp = np.empty((steps, nodes))
    probability = np.empty((steps, nodes))
    ess = np.empty(steps)
    weights = np.full(particles, -math.log(particles))
    nll = accuracy = 0.
    for step in range(steps):
        squared_sum = 0.
        for particle in range(particles):
            logweights[step, particle] = weights[particle]
            squared_sum += math.exp(2 * weights[particle])
            maximum = np.max(logits[step, particle])
            total = 0.
            for node in range(nodes):
                total += math.exp(logits[step, particle, node] - maximum)
            normalizer = math.log(total)
            for node in range(nodes):
                gradient[step, particle, node] = logits[step, particle, node] - maximum - normalizer
        ess[step] = 1. / squared_sum
        for node in range(nodes):
            maximum = -np.inf
            for particle in range(particles):
                maximum = max(maximum, weights[particle] + gradient[step, particle, node])
            total = 0.
            for particle in range(particles):
                total += math.exp(weights[particle] + gradient[step, particle, node] - maximum)
            logp[step, node] = maximum + math.log(total)
            probability[step, node] = math.exp(logp[step, node])
        target = targets[step] - 1
        nll -= logp[step, target]
        if accuracy_lambda:
            competitor = 1 if target == 0 else 0
            for node in range(nodes):
                if node != target and logp[step, node] > logp[step, competitor]:
                    competitor = node
            accuracy += _sigmoid((logp[step, competitor] - logp[step, target]) / tau)
        for particle in range(particles):
            weights[particle] += gradient[step, particle, target] - logp[step, target]

    adjoint = np.zeros(particles)
    immediate = np.empty(nodes)
    row_gradient = np.empty(nodes)
    for step in range(steps - 1, -1, -1):
        target = targets[step] - 1
        immediate[:] = 0.
        immediate[target] = -1.
        if accuracy_lambda:
            competitor = 1 if target == 0 else 0
            for node in range(nodes):
                if node != target and logp[step, node] > logp[step, competitor]:
                    competitor = node
            error = _sigmoid((logp[step, competitor] - logp[step, target]) / tau)
            slope = accuracy_lambda * error * (1. - error) / tau
            immediate[competitor] += slope
            immediate[target] -= slope
        adjoint_sum = adjoint.sum()
        for particle in range(particles):
            logweight = logweights[step, particle]
            responsibility = math.exp(logweight + gradient[step, particle, target] - logp[step, target])
            correction = adjoint[particle] - adjoint_sum * responsibility
            total = 0.
            for node in range(nodes):
                responsibility = math.exp(logweight + gradient[step, particle, node] - logp[step, node])
                value = responsibility * immediate[node]
                if node == target:
                    value += correction
                row_gradient[node] = value
                total += value
            # This row sum is also the derivative with respect to the prior log weight.
            adjoint[particle] = total
            for node in range(nodes):
                gradient[step, particle, node] = row_gradient[node] - math.exp(gradient[step, particle, node]) * total
    return nll + accuracy_lambda * accuracy, nll, probability, gradient, ess


def mixture_loss_gradient(logits, targets, accuracy_lambda=2., tau=.02):
    """Return (lossSUM, nllSUM, prob(T,14), gradient(T,M,14), ESS(T)).

    Stable log-space forward filtering and a Numba reverse pass use O(T*M*14)
    time/storage without a dependency graph. Targets are external nodes 1..14.
    Accuracy is sigmoid((best wrong mixture logp - true mixture logp)/tau),
    using the first wrong node at a tie. Finite logits imply positive mathematical
    probabilities; returned probabilities may underflow without clipping NLL.
    Empty trials return zero sums and correctly shaped empty arrays.
    """
    logits = np.asarray(logits, dtype=np.float64)
    if (logits.ndim != 3 or logits.shape[1] == 0 or logits.shape[2] != 14
            or not np.all(np.isfinite(logits))):
        raise ValueError("logits must be finite (T,M,14), with M > 0.")
    targets = _node_sequence(targets, "targets")
    if targets.shape != (logits.shape[0],):
        raise ValueError("targets must have shape (T,).")
    if not np.isfinite(accuracy_lambda) or accuracy_lambda < 0:
        raise ValueError("accuracy_lambda must be finite and nonnegative.")
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be finite and positive.")
    return _mixture_loss_gradient(np.ascontiguousarray(logits), targets, float(accuracy_lambda), float(tau))


__all__ = ["prepare_observation_kernels", "sample_perception_history", "mixture_loss_gradient"]
