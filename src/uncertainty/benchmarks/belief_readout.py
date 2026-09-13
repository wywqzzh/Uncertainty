"""Historical fixed-belief experiment replay and retained R4/R5 training helpers.

New categorical models use categorical.readout and the shared generative loop.
R1--R3 and B variants below only support saved experiment evaluation; their
training entry points are retired. They are not categorical model options.

Public workflow: ``prepare_readout`` once, then ``readout_logits`` or
``readout_loss_gradient(theta, prepared, targets)``. Theta packs readout weights
first, shared bias coefficients last. Targets and paths use external nodes
1..14; current includes center 0. All NumPy computation uses float64.

R0 uses raw means and entropy (two existing, unpenalized coefficients). R1--R3
use shared node functions. R4 packs a C-order (28,14) weight matrix followed by
14 output intercepts; its inputs are [means/6, entropy]. Bias features may be a
compact (S,14,B) table with explicit row indices, or already indexed (N,14,B).
``categorical_bias_features`` supplies the exact existing (15,14,12) static
bias table and its parameter names, including zero columns for disabled biases.
Callers own bounds, fixed coefficients, and any conversion of a normalized
baseline value coefficient to R0's raw-mean scale.

R3 requires training-only ``interaction_center`` (2,3), computed with
``fit_interaction_center``. Optional ``columns`` select local features, with
``independent_feature_columns`` identifying unsupported directions on A only.
Keep both metadata arrays unchanged for validation and scoring.

Neural workflow: ``network_inputs``, ``make_network``, ``torch_readout_logits``,
``torch_readout_loss(..., new_parameters=network.parameters())``. Shared bias
weights are caller-owned tensors and must not enter ``new_parameters``. All
network parameters, including intercepts, enter the mean-square regularizer.
Frozen gamma regularization is a reporting constant, omitted from these losses.
No fitting, file I/O, device placement, or global random-state changes live here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.linalg import qr
from scipy.special import expit, logsumexp
from uncertainty.categorical.readout import summary_inputs, linear_logits, make_mlp


NETWORK_SIZES = {"R5": (28, 16), "B0": (28, 16), "B1": (84, 7),
                 "B2": (84, 16), "B3": (28, 37)}


def _finite(values, name):
    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite.")
    return array


def _indices(values, count, upper, name, lower=0):
    array = np.asarray(values)
    if (array.shape != (count,) or array.dtype.kind not in "iu"
            or np.any(array < lower) or np.any(array >= upper)):
        raise ValueError(f"{name} must be integer ({count},) in [{lower},{upper - 1}].")
    return np.asarray(array, dtype=np.int64)


def _summaries(means, entropy):
    means, entropy = _finite(means, "means"), _finite(entropy, "entropy")
    if means.ndim != 2 or means.shape[1] != 14 or means.shape[0] == 0 or entropy.shape != means.shape:
        raise ValueError("means and entropy must have matching nonempty (N,14) shapes.")
    if np.any(means < 1 - 1e-12) or np.any(means > 6 + 1e-12):
        raise ValueError("means must be in [1,6].")
    if np.any(entropy < -1e-12) or np.any(entropy > 1 + 1e-12):
        raise ValueError("normalized entropy must be in [0,1].")
    return means, entropy


def categorical_bias_features(geometry, config):
    """Return (table, names), reusing categorical packing/scales/logit Jacobian.

    This is Python preparation, not a second implementation of geometry math.
    Only static switch is supported by this experiment's shared table.
    """
    from uncertainty.categorical.generative import (
        _bias_parameter_indices, _pack_biases, _parameter_names,
        _policy_bias_jacobian, _prepare_policy_features,
    )

    if config.switch_mode != "static":
        raise ValueError("belief readout requires static switch.")
    distances, tree, _ = _prepare_policy_features(geometry, config)
    table = _policy_bias_jacobian(
        distances, tree, geometry.descendants, geometry.ancestors,
        geometry.same_level, geometry.side, np.sign(geometry.coordinates[:, 1]),
        geometry.node_class, _pack_biases(config),
    )
    return table, tuple(_parameter_names[i] for i in _bias_parameter_indices)


def hinge_basis(values):
    """Return phi(x) = [x, (x-1/3)+, (x-2/3)+] along a new last axis."""
    values = _finite(values, "basis input")
    return np.stack((values, np.maximum(values - 1 / 3, 0),
                     np.maximum(values - 2 / 3, 0)), axis=-1)


def path_advantage(means, paths):
    """Best path through each node minus best excluding it; paths are (8,3)."""
    means = _finite(means, "means")
    paths = np.asarray(paths)
    if means.ndim != 2 or means.shape[1] != 14:
        raise ValueError("means must have shape (N,14).")
    if (paths.shape != (8, 3) or paths.dtype.kind not in "iu"
            or np.any(paths < 1) or np.any(paths > 14)
            or np.any(np.diff(np.sort(paths, axis=1), axis=1) == 0)):
        raise ValueError("paths must be integer (8,3), with distinct nodes 1..14 per path.")
    membership = np.any(paths[:, :, None] == np.arange(1, 15), axis=1)
    if not np.all(membership.any(axis=0) & (~membership).any(axis=0)):
        raise ValueError("each node needs a path containing it and a path excluding it.")
    sums = means[:, paths - 1].sum(axis=2)
    return np.stack([sums[:, membership[:, j]].max(axis=1)
                     - sums[:, ~membership[:, j]].max(axis=1) for j in range(14)], axis=1)


def fit_interaction_center(means, entropy, paths):
    """Fit two pooled prediction/node basis means on training A only: H, then M."""
    means, entropy = _summaries(means, entropy)
    margin = (path_advantage(means, paths) + 15) / 30
    return np.stack((hinge_basis(entropy).mean(axis=(0, 1)),
                     hinge_basis(margin).mean(axis=(0, 1))))


def independent_feature_columns(features, *, rtol=None):
    """Training-only rank check of a local (N,14,K) block modulo softmax offsets.

    Return all columns when full rank; otherwise retain a pivoted-QR basis in
    original order. This does not prune shared bias coefficients or diagnose
    dependencies between this block and caller-owned bias features.
    """
    features = _finite(features, "features")
    if features.ndim != 3 or features.shape[1] != 14 or features.shape[0] == 0:
        raise ValueError("features must be nonempty (N,14,K).")
    if rtol is not None and (not np.isfinite(rtol) or rtol < 0):
        raise ValueError("rtol must be finite and nonnegative.")
    width = features.shape[2]
    if width == 0:
        return np.empty(0, dtype=np.int64)
    design = (features[:, 1:] - features[:, :1]).reshape(-1, width)
    _, triangular, pivots = qr(design, mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(triangular))
    tolerance = (np.finfo(np.float64).eps * max(design.shape) if rtol is None else rtol)
    rank = np.count_nonzero(diagonal > tolerance * diagonal.max(initial=0.))
    return np.sort(pivots[:rank])


@dataclass(frozen=True)
class ReadoutFeatures:
    """Prepared local/global inputs and a bias table; no full global design tensor."""

    kind: str
    features: np.ndarray
    bias_features: np.ndarray
    bias_indices: np.ndarray
    interaction_center: np.ndarray | None = None
    columns: np.ndarray | None = None

    @property
    def readout_size(self):
        return 28 * 14 + 14 if self.kind == "R4" else self.features.shape[-1]

    @property
    def parameter_count(self):
        return self.readout_size + self.bias_features.shape[-1]


def prepare_readout(kind, means, entropy, *, bias_features, current=None,
                    bias_indices=None, paths=None, interaction_center=None, columns=None):
    """Prepare R0--R4. Mapping bias columns retain insertion order.

    ``current`` indexes a (15,14,B) table. Alternatively ``bias_indices`` indexes
    an arbitrary (S,14,B) table; pass neither for already indexed (N,14,B).
    Local feature orders: R0=[mu,H], R1=[phi(mu/6),phi(H)], R2 appends phi(M),
    R3 appends nine centered H-major/M-minor products. R4 has no column selection.
    """
    means, entropy = _summaries(means, entropy)
    if kind not in ("R0", "R1", "R2", "R3", "R4"):
        raise ValueError("kind must be R0..R4.")
    count = means.shape[0]
    if isinstance(bias_features, Mapping):
        bias_features = np.stack(tuple(bias_features.values()), axis=-1)
    biases = _finite(bias_features, "bias_features")
    if biases.ndim != 3 or biases.shape[1] != 14 or biases.shape[0] == 0:
        raise ValueError("bias_features must have shape (S,14,B), S > 0.")
    if current is not None and bias_indices is not None:
        raise ValueError("pass current or bias_indices, not both.")
    if current is not None:
        if biases.shape[0] != 15:
            raise ValueError("current requires a (15,14,B) bias table.")
        indices = _indices(current, count, 15, "current")
    elif bias_indices is not None:
        indices = _indices(bias_indices, count, biases.shape[0], "bias_indices")
    else:
        if biases.shape[0] != count:
            raise ValueError("already indexed bias_features must have N rows.")
        indices = np.arange(count)

    center = None
    if kind == "R4":
        features = summary_inputs(means, entropy)
    elif kind == "R0":
        features = np.stack((means, entropy), axis=-1)
    else:
        h = hinge_basis(entropy)
        parts = [hinge_basis(means / 6), h]
        if kind in ("R2", "R3"):
            m = hinge_basis((path_advantage(means, paths) + 15) / 30)
            parts.append(m)
        if kind == "R3":
            if interaction_center is None:
                raise ValueError("R3 requires interaction_center fitted on training A.")
            center = _finite(interaction_center, "interaction_center").copy()
            if center.shape != (2, 3):
                raise ValueError("interaction_center must have shape (2,3).")
            products = (h - center[0])[..., :, None] * (m - center[1])[..., None, :]
            parts.append(products.reshape(count, 14, 9))
        features = np.concatenate(parts, axis=-1)
    if columns is not None:
        if kind in ("R0", "R4"):
            raise ValueError("column selection is only supported for R1..R3.")
        columns = np.asarray(columns)
        columns = _indices(columns, columns.size, features.shape[-1], "columns")
        if np.unique(columns).size != columns.size:
            raise ValueError("columns must not repeat.")
        features = features[..., columns]
    return ReadoutFeatures(kind, features, biases, indices, center, columns)


def readout_logits(theta, prepared):
    """Return (N,14) logits. R4 theta is [W.ravel(), intercepts, shared biases]."""
    theta = _finite(theta, "theta")
    if theta.shape != (prepared.parameter_count,):
        raise ValueError(f"theta must have shape ({prepared.parameter_count},).")
    size = prepared.readout_size
    if prepared.kind == "R4":
        logits = linear_logits(prepared.features, theta[:392].reshape(28, 14), theta[392:406])
    else:
        logits = np.einsum("njk,k->nj", prepared.features, theta[:size])
    table_logits = prepared.bias_features @ theta[size:]
    return logits + table_logits[prepared.bias_indices]


def readout_probabilities(theta, prepared):
    """Stable normalized node probabilities in external node order 1..14."""
    logits = readout_logits(theta, prepared)
    shifted = logits - logits.max(axis=1, keepdims=True)
    return np.exp(shifted - logsumexp(shifted, axis=1, keepdims=True))


def _loss_settings(regularization, accuracy_lambda, tau):
    for name, value in (("regularization", regularization), ("accuracy_lambda", accuracy_lambda)):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be finite and positive.")


def logit_loss_gradient(logits, targets, *, accuracy_lambda=2., tau=.02):
    """Mean NLL + accuracy_lambda * mean sigmoid margin, and dloss/dlogits.

    Targets are external 1..14. At tied wrong logits, choose the smallest node,
    matching categorical replay's valid max subgradient (and torch max).
    """
    _loss_settings(0., accuracy_lambda, tau)
    logits = _finite(logits, "logits")
    if logits.ndim != 2 or logits.shape[1] != 14 or logits.shape[0] == 0:
        raise ValueError("logits must be nonempty (N,14).")
    count = logits.shape[0]
    targets = _indices(targets, count, 15, "targets", lower=1) - 1
    rows = np.arange(count)
    shifted = logits - logits.max(axis=1, keepdims=True)
    logp = shifted - logsumexp(shifted, axis=1, keepdims=True)
    loss = -logp[rows, targets].mean()
    residual = np.exp(logp)
    residual[rows, targets] -= 1
    if accuracy_lambda:
        wrong = shifted.copy()
        wrong[rows, targets] = -np.inf
        competitor = wrong.argmax(axis=1)
        smooth_error = expit((shifted[rows, competitor] - shifted[rows, targets]) / tau)
        loss += accuracy_lambda * smooth_error.mean()
        slope = accuracy_lambda * smooth_error * (1 - smooth_error) / tau
        residual[rows, competitor] += slope
        residual[rows, targets] -= slope
    return float(loss), residual / count


def readout_loss_gradient(theta, prepared, targets, *, regularization=0.,
                          accuracy_lambda=2., tau=.02, compute_gradient=True):
    """SciPy-ready (mean objective, analytic gradient), excluding old biases from L2.

    R0 has no new weights and no L2. Other readouts penalize the mean square of
    their retained readout coefficients, including R4 output intercepts.
    """
    _loss_settings(regularization, accuracy_lambda, tau)
    theta = np.asarray(theta, dtype=np.float64)
    loss, residual = logit_loss_gradient(readout_logits(theta, prepared), targets,
                                         accuracy_lambda=accuracy_lambda, tau=tau)
    size = prepared.readout_size
    penalized = regularization and prepared.kind != "R0" and size
    if penalized:
        loss += regularization * np.mean(theta[:size] ** 2)
    if not compute_gradient:
        return float(loss), None
    gradient = np.empty(prepared.parameter_count, dtype=np.float64)
    if prepared.kind == "R4":
        gradient[:392] = (prepared.features.T @ residual).ravel()
        gradient[392:406] = residual.sum(axis=0)
    else:
        gradient[:size] = np.einsum("nj,njk->k", residual, prepared.features)
    table_residual = np.zeros(prepared.bias_features.shape[:2], dtype=np.float64)
    np.add.at(table_residual, prepared.bias_indices, residual)
    gradient[size:] = np.einsum("sj,sjk->k", table_residual, prepared.bias_features)
    if penalized:
        gradient[:size] += (2 * regularization / size) * theta[:size]
    return float(loss), gradient


def network_inputs(kind, means=None, entropy=None, belief=None):
    """R5/B0/B3: [mu/6,H]; B1/B2: node-major flattened probabilities (N,84)."""
    if kind not in NETWORK_SIZES:
        raise ValueError("network kind must be R5 or B0..B3.")
    if NETWORK_SIZES[kind][0] == 28:
        means, entropy = _summaries(means, entropy)
        return summary_inputs(means, entropy)
    belief = _finite(belief, "belief")
    if belief.ndim != 3 or belief.shape[1:] != (14, 6) or belief.shape[0] == 0:
        raise ValueError("belief must be nonempty (N,14,6).")
    if (np.any(belief < 0) or np.any(belief > 1)
            or not np.allclose(belief.sum(axis=2), 1., rtol=0., atol=1e-12)):
        raise ValueError("belief must contain normalized categorical probabilities.")
    return belief.reshape(-1, 84)


def make_network(kind):
    """Return a CPU float64 tanh MLP with output bias; caller sets torch seed."""
    if kind not in NETWORK_SIZES:
        raise ValueError("network kind must be R5 or B0..B3.")
    width, hidden = NETWORK_SIZES[kind]
    return make_mlp(width, hidden)


def torch_readout_logits(network, inputs, bias_weights, bias_features, bias_indices=None):
    """Add shared bias tensors without expanding a table into (N,14,B).

    Inputs/table/weights must be float64 tensors on the network's device.
    Optional bias_indices is int64 (N,), e.g. current for a 15-row table.
    Tensor contents should be prevalidated during Python data preparation.
    """
    import torch

    if any(x.dtype != torch.float64 for x in (inputs, bias_weights, bias_features)):
        raise TypeError("inputs and bias tensors must use float64.")
    if (inputs.ndim != 2 or inputs.shape[0] == 0 or bias_features.ndim != 3
            or bias_features.shape[1] != 14 or bias_weights.shape != (bias_features.shape[2],)):
        raise ValueError("expected inputs (N,D), bias_features (S,14,B), bias_weights (B,).")
    biases = bias_features @ bias_weights
    if bias_indices is not None:
        if bias_indices.shape != (inputs.shape[0],) or bias_indices.dtype != torch.int64:
            raise ValueError("bias_indices must be int64 (N,).")
        biases = biases[bias_indices]
    if biases.shape != (inputs.shape[0], 14):
        raise ValueError("bias rows must match the prediction count.")
    return network(inputs) + biases


def torch_readout_loss(logits, targets, *, new_parameters=(), regularization=0.,
                       accuracy_lambda=2., tau=.02):
    """Differentiable NumPy-equivalent loss; targets are int64 external 1..14.

    Pass network.parameters() as new_parameters, never shared bias weights.
    Nonempty finite logits and valid target ranges are a preflight contract;
    only shapes/dtypes are checked here to avoid device synchronization.
    """
    import torch

    _loss_settings(regularization, accuracy_lambda, tau)
    if logits.ndim != 2 or logits.shape[1] != 14 or logits.shape[0] == 0:
        raise ValueError("logits must be nonempty (N,14).")
    if logits.dtype != torch.float64:
        raise TypeError("logits must use float64.")
    if targets.shape != (logits.shape[0],) or targets.dtype != torch.int64:
        raise ValueError("targets must be int64 (N,) with external nodes 1..14.")
    indices = (targets - 1)[:, None]
    shifted = logits - logits.max(dim=1, keepdim=True).values
    target_logits = shifted.gather(1, indices).squeeze(1)
    loss = (torch.logsumexp(shifted, dim=1) - target_logits).mean()
    if accuracy_lambda:
        wrong = shifted.scatter(1, indices, -torch.inf)
        margin = wrong.max(dim=1).values - target_logits
        loss = loss + accuracy_lambda * torch.sigmoid(margin / tau).mean()
    if regularization:
        parameters = tuple(new_parameters)
        size = sum(p.numel() for p in parameters)
        if not size:
            raise ValueError("regularization requires nonempty new_parameters.")
        loss = loss + regularization * sum(p.square().sum() for p in parameters) / size
    return loss


__all__ = ["NETWORK_SIZES", "ReadoutFeatures", "categorical_bias_features", "hinge_basis",
           "path_advantage", "fit_interaction_center", "independent_feature_columns",
           "prepare_readout", "readout_logits", "readout_probabilities", "logit_loss_gradient",
           "readout_loss_gradient", "network_inputs", "make_network", "torch_readout_logits",
           "torch_readout_loss"]
