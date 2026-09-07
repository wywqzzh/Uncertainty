#!/usr/bin/env python
"""Diagnose MI redundancy and local policy fit with saved beliefs held fixed.

All results are printed; no fitted models or derived data are saved.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
for root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from scripts.descriptive.categorical.fit_multiseed import load_data, result_objective

import joblib
import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from uncertainty.categorical import CategoricalParams, parse_model_config, run_model
from uncertainty.categorical.path_information import fill_path_information_batch, information_batch_kernel
from uncertainty.task import make_geometry


@njit(cache=True)
def policy_loss(coefficients, features, targets):
    """Mean multinomial NLL and analytic gradient at fixed belief features."""
    gradient = np.zeros(coefficients.size)
    loss = 0.0
    logits = np.empty(14)
    for step in range(len(targets)):
        for node in range(14):
            logits[node] = 0.0
            for feature in range(coefficients.size):
                logits[node] += features[step, node, feature] * coefficients[feature]
        maximum = np.max(logits)
        total = np.exp(logits - maximum).sum()
        target = targets[step]
        loss += np.log(total) + maximum - logits[target]
        for node in range(14):
            error = np.exp(logits[node] - maximum) / total - (1.0 if node == target else 0.0)
            for feature in range(coefficients.size):
                gradient[feature] += error * features[step, node, feature]
    return loss / len(targets), gradient / len(targets)


def prediction_features(payload, data_path):
    config = payload["config"]
    geometry = make_geometry(config["task"]["scale"])
    model = parse_model_config(config["model"])
    params = CategoricalParams(**payload["fit_result"]["params"])
    data = load_data(data_path, geometry, model)
    np.testing.assert_array_equal(data.trial_ids, payload["trial_ids"])
    run = run_model(data, geometry, model, params)
    active = np.arange(data.max_fixations)[None, :] < data.lengths[:, None]
    beliefs = np.ascontiguousarray(run.belief_trajectory[:, 1:-1][active])
    information = np.empty((len(beliefs), 14))
    function, _ = information_batch_kernel()
    fill_path_information_batch(beliefs, information, function)
    current = np.zeros_like(data.fixations)
    current[:, 1:] = data.fixations[:, :-1]
    current = current[active]
    names = ["beta_value", "beta_uncertainty"]
    columns = [run.value_trajectory[:, 1:-1][active], run.uncertainty_trajectory[:, 1:-1][active]]
    if "distance" in model.enabled_biases:
        names.append("beta_distance")
        columns.append(-geometry.distances[current, 1:])
    if "side" in model.enabled_biases:
        names.append("beta_side")
        columns.append(np.broadcast_to(geometry.side[1:] - 0.5, information.shape))
    if "switch" in model.enabled_biases:
        names.append("beta_switch")
        columns.append(np.where(current[:, None] == 0, 0.0,
                                np.where(geometry.side[current, None] != geometry.side[None, 1:], 0.5, -0.5)))
    if "class" in model.enabled_biases:
        for cls in range(3):
            names.append(f"beta_class{cls + 1}")
            columns.append(np.broadcast_to((geometry.node_class[1:] == cls).astype(float), information.shape))
    if "tree" in model.enabled_biases:
        names.append("beta_tree")
        columns.append(geometry.tree_distances[current, 1:])
    names.append("beta_path_information")
    columns.append(information)
    features = np.stack(columns, axis=2)
    features -= features.mean(axis=1, keepdims=True)
    flat = dict(payload["fit_result"]["params"])
    if params.beta_class is not None:
        flat.update({f"beta_class{i+1}": value for i, value in enumerate(params.beta_class)})
    flat["beta_path_information"] = params.beta_path_information or 0.0
    coefficients = np.array([flat[name] for name in names])
    targets = data.fixations[active] - 1
    probabilities = softmax(features @ coefficients, axis=1)
    np.testing.assert_allclose(probabilities, run.fixation_probabilities[active], atol=1e-12, rtol=0)
    return features, coefficients, targets, probabilities, information, current, names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Xixi_mask_8_mask-20")
    parser.add_argument("--result-dir", type=Path, default=PROJECT_ROOT / "exploration/categorical_path_information/data")
    parser.add_argument("--fit-file", type=Path)
    args = parser.parse_args()
    if args.fit_file:
        payload = joblib.load(args.fit_file)
    else:
        payload = min((joblib.load(p) for p in (args.result_dir / args.dataset).glob("*.joblib")), key=result_objective)
    features, initial, targets, probabilities, raw_mi, current, names = prediction_features(
        payload, PROJECT_ROOT / "data/processed" / f"{args.dataset}.joblib")
    count = len(targets)
    print(f"seed={payload['fit_seed']} decisions={count}; all following fits hold observation parameters fixed", flush=True)
    y = features[:, :, -1]
    x = features[:, :, :-1]
    flat_x, flat_y = x.reshape(-1, x.shape[-1]), y.ravel()
    print("MI range:", raw_mi.min(), raw_mi.max(), "centered RMS:", np.sqrt(np.mean(y*y)))
    print("Feature: within-choice-set correlation with MI")
    for index, name in enumerate(names[:-1]):
        correlation = flat_x[:, index] @ flat_y / np.sqrt((flat_x[:, index]**2).sum() * (flat_y**2).sum())
        print(f"  {name}: {correlation:.6f}")
    groups = {
        "value": [names.index("beta_value")],
        "entropy": [names.index("beta_uncertainty")],
        "distance": [i for i, name in enumerate(names[:-1]) if name == "beta_distance"],
        "class": [i for i, name in enumerate(names[:-1]) if name.startswith("beta_class")],
        "tree": [i for i, name in enumerate(names[:-1]) if name == "beta_tree"],
        "side_switch": [i for i, name in enumerate(names[:-1]) if name in ("beta_side", "beta_switch")],
        "all_biases": list(range(2, x.shape[-1])),
        "all_existing": list(range(x.shape[-1])),
    }
    print("Group: unweighted / policy-probability-weighted linear R2")
    weighted_x = x - (probabilities[:, :, None] * x).sum(axis=1, keepdims=True)
    weighted_y = y - (probabilities*y).sum(axis=1, keepdims=True)
    wx = (weighted_x * np.sqrt(probabilities[:, :, None])).reshape(flat_x.shape)
    wy = (weighted_y * np.sqrt(probabilities)).ravel()
    for group, indices in groups.items():
        if not indices:
            continue
        r2 = []
        for design, response in ((flat_x, flat_y), (wx, wy)):
            part = design[:, indices]
            fitted = part @ np.linalg.lstsq(part, response, rcond=None)[0]
            r2.append(1 - np.sum((response - fitted)**2) / np.sum(response**2))
        print(f"  {group}: {r2[0]:.6f} / {r2[1]:.6f}")
    row = np.arange(count)
    logits = features @ initial
    base_nll = (logsumexp(logits, axis=1) - logits[row, targets]).sum()
    predicted_mi = np.sum(probabilities * raw_mi, axis=1)
    actual_mi = raw_mi[row, targets]
    print("MI means: actual=", actual_mi.mean(), "model-weighted=", predicted_mi.mean())
    for label, selected in (("all", np.ones(count, dtype=bool)), ("first", current == 0), ("later", current != 0)):
        print(f"MI NLL derivative {label}:", np.sum((predicted_mi-actual_mi)[selected]))
    print("Fixed other coefficients, beta_I -> delta NLL")
    for beta in (0, 0.1, 1, 5, 10, 50, 100):
        new_logits = logits + (beta - initial[-1]) * y
        nll = (logsumexp(new_logits, axis=1) - new_logits[row, targets]).sum()
        print(f"  {beta}: {nll-base_nll:.6f}")
    rules = payload["config"]["fit"]["parameters"]
    bounds = [rules[name].get("bounds", [rules[name].get("fixed")]*2) for name in names[:-1]] + [[0, 100]]
    print("Local policy refits: removed | beta_I | MI NLL gain | no-MI NLL | MI NLL | projected gradient | success", flush=True)
    for removed in ("none", *groups):
        excluded = [] if removed == "none" else groups[removed]
        if removed == "all_existing":
            continue
        indices = [i for i in range(len(names)-1) if i not in excluded]
        results = []
        for mi in (False, True):
            used = indices + ([len(names)-1] if mi else [])
            design = np.ascontiguousarray(features[:, :, used])
            result = minimize(policy_loss, initial[used], args=(design, targets), jac=True,
                              bounds=[bounds[i] for i in used], method="L-BFGS-B",
                              options={"maxiter": 1500, "ftol": 1e-13, "gtol": 1e-9, "maxls": 40})
            results.append(result)
        a, b = results
        projected = b.x - np.clip(b.x - b.jac, np.array([bounds[i][0] for i in used]),
                                 np.array([bounds[i][1] for i in used]))
        print(f"  {removed}: {b.x[-1]:.6f} | {(a.fun-b.fun)*count:.6f} | {a.fun*count:.6f} | {b.fun*count:.6f} | {np.max(np.abs(projected)):.3g} | {a.success}/{b.success}", flush=True)
    signed = minimize(policy_loss, initial, args=(features, targets), jac=True,
                      bounds=bounds[:-1] + [[-100, 100]], method="L-BFGS-B",
                      options={"maxiter":1500, "ftol":1e-13, "gtol":1e-9, "maxls":40})
    print("Diagnostic signed MI fit (not production): beta_I=", signed.x[-1],
          "NLL=", signed.fun*count, "success=", signed.success, flush=True)


if __name__ == "__main__":
    main()
