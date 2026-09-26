#!/usr/bin/env python
"""Fit simple stop-only one-bound DDM-style models to fixation counts."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from scripts.descriptive.bayesian_dynamic_decision.common import DATASET_PATHS, save_result


MODEL_ORDER = ("fixed", "boundary_var", "drift_var")
MODEL_LABELS = {
    "fixed": "fixed boundary",
    "boundary_var": "boundary variability",
    "drift_var": "drift variability",
}
COLORS = {
    "real": "#222222",
    "fixed": "#4c78a8",
    "boundary_var": "#f58518",
    "drift_var": "#54a24b",
}


def softplus(x):
    return np.logaddexp(0.0, x)


def inverse_softplus(x):
    x = np.asarray(x, dtype=float)
    return np.log(np.expm1(np.maximum(x, 1e-12)))


def log_sigmoid(x):
    return -np.logaddexp(0.0, -x)


def log1m_sigmoid(x):
    return -np.logaddexp(0.0, x)


def quadrature(order: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.hermite.hermgauss(order)
    return np.sqrt(2.0) * nodes, weights / np.sqrt(np.pi)


def single_log_pmf(drift: float, boundary: float, max_count: int) -> np.ndarray:
    evidence = (np.arange(max_count + 1, dtype=float) + 1.0) * drift
    z = evidence - boundary
    log_stop = log_sigmoid(z)
    log_continue = log1m_sigmoid(z)
    before = np.concatenate(([0.0], np.cumsum(log_continue[:-1])))
    return before + log_stop


def fixed_log_pmf(params: np.ndarray, max_count: int, quad_order: int) -> np.ndarray:
    drift = softplus(params[0])
    boundary = softplus(params[1])
    return single_log_pmf(drift, boundary, max_count)


def boundary_var_log_pmf(params: np.ndarray, max_count: int, quad_order: int) -> np.ndarray:
    drift = softplus(params[0])
    boundary_location = params[1]
    boundary_scale = softplus(params[2]) + 1e-8
    nodes, weights = quadrature(quad_order)
    components = []
    for node, weight in zip(nodes, weights):
        boundary = softplus(boundary_location + boundary_scale * node)
        components.append(np.log(weight) + single_log_pmf(drift, boundary, max_count))
    return logsumexp(np.vstack(components), axis=0)


def drift_var_log_pmf(params: np.ndarray, max_count: int, quad_order: int) -> np.ndarray:
    drift_location = params[0]
    drift_scale = softplus(params[1]) + 1e-8
    boundary = softplus(params[2])
    nodes, weights = quadrature(quad_order)
    components = []
    for node, weight in zip(nodes, weights):
        drift = softplus(drift_location + drift_scale * node)
        components.append(np.log(weight) + single_log_pmf(drift, boundary, max_count))
    return logsumexp(np.vstack(components), axis=0)


LOG_PMF = {
    "fixed": fixed_log_pmf,
    "boundary_var": boundary_var_log_pmf,
    "drift_var": drift_var_log_pmf,
}


@dataclass(frozen=True)
class Fit:
    model: str
    params: np.ndarray
    nll: float
    success: bool
    message: str


def nll(params: np.ndarray, model: str, counts: np.ndarray, max_count: int, quad_order: int) -> float:
    log_pmf = LOG_PMF[model](params, max_count, quad_order)
    if not np.all(np.isfinite(log_pmf)):
        return np.inf
    return float(-np.sum(counts * log_pmf))


def start_points(model: str, observed_mean: float) -> list[np.ndarray]:
    drifts = np.array([0.25, 0.5, 0.8, 1.2, 1.8])
    boundaries = np.maximum((observed_mean + 1.0) * drifts, 0.2)
    starts = []
    if model == "fixed":
        for drift, boundary in zip(drifts, boundaries):
            starts.append(np.array([inverse_softplus(drift), inverse_softplus(boundary)], dtype=float))
    elif model == "boundary_var":
        for drift, boundary in zip(drifts, boundaries):
            for scale in (0.25, 0.75, 1.5, 2.5):
                starts.append(np.array([inverse_softplus(drift), inverse_softplus(boundary), inverse_softplus(scale)], dtype=float))
    elif model == "drift_var":
        for drift, boundary in zip(drifts, boundaries):
            for scale in (0.1, 0.35, 0.75, 1.25):
                starts.append(np.array([inverse_softplus(drift), inverse_softplus(scale), inverse_softplus(boundary)], dtype=float))
    return starts


def fit_model(model: str, counts: np.ndarray, max_count: int, observed_mean: float, quad_order: int) -> Fit:
    best = None
    for start in start_points(model, observed_mean):
        result = minimize(
            nll,
            start,
            args=(model, counts, max_count, quad_order),
            method="L-BFGS-B",
            bounds=[(-20.0, 20.0)] * len(start),
            options={"maxiter": 2000, "ftol": 1e-10, "gtol": 1e-7},
        )
        candidate = Fit(model, result.x, float(result.fun), bool(result.success), str(result.message))
        if best is None or candidate.nll < best.nll:
            best = candidate
    return best


def summarize_params(model: str, params: np.ndarray) -> dict:
    if model == "fixed":
        return {"drift": softplus(params[0]), "boundary": softplus(params[1])}
    if model == "boundary_var":
        return {
            "drift": softplus(params[0]),
            "boundary_location": params[1],
            "boundary_scale": softplus(params[2]),
        }
    if model == "drift_var":
        return {
            "drift_location": params[0],
            "drift_scale": softplus(params[1]),
            "boundary": softplus(params[2]),
        }
    raise ValueError(model)


def predicted_pmf(fit: Fit, max_count: int, quad_order: int) -> np.ndarray:
    log_pmf = LOG_PMF[fit.model](fit.params, max_count, quad_order)
    return np.exp(log_pmf)


def metrics_from_pmf(pmf: np.ndarray) -> dict:
    counts = np.arange(len(pmf), dtype=float)
    total = pmf.sum()
    mean = float((counts * pmf).sum())
    variance = float(((counts - mean) ** 2 * pmf).sum())
    return {
        "probability_mass_plotted": float(total),
        "mean": mean,
        "std": float(np.sqrt(max(variance, 0.0))),
        "p0": float(pmf[0]),
        "p_ge_10": float(pmf[10:].sum()) if len(pmf) > 10 else 0.0,
        "p_ge_15": float(pmf[15:].sum()) if len(pmf) > 15 else 0.0,
        "p_ge_20": float(pmf[20:].sum()) if len(pmf) > 20 else 0.0,
    }


def load_counts(dataset: str) -> np.ndarray:
    frame = joblib.load(DATASET_PATHS[dataset])
    frame = frame.loc[frame.choice_valid]
    return frame.fixation_seq.map(len).to_numpy(dtype=np.int64)


def plot_distribution(dataset: str, observed: np.ndarray, fits: list[Fit], max_plot: int, quad_order: int, output: Path) -> None:
    values = np.arange(max_plot + 1)
    observed_counts = np.bincount(observed, minlength=max_plot + 1)[:max_plot + 1]
    observed_pmf = observed_counts / observed_counts.sum()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(values, observed_pmf, color="#dddddd", edgecolor=COLORS["real"], linewidth=1.0, label="real", alpha=0.85)
    for fit in fits:
        pmf = predicted_pmf(fit, max_plot, quad_order)
        ax.plot(values, pmf, marker="o", markersize=3, linewidth=2.0, color=COLORS[fit.model], label=MODEL_LABELS[fit.model])
    ax.set_title(f"Stop-only one-bound fit: {dataset}")
    ax.set_xlabel("Fixation count")
    ax.set_ylabel("Probability")
    ax.set_xticks(values[::2])
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)


def run(dataset: str, output_dir: Path, max_plot: int, quad_order: int) -> dict:
    observed = load_counts(dataset)
    max_fit = int(observed.max())
    counts = np.bincount(observed, minlength=max_fit + 1).astype(float)
    observed_mean = float(observed.mean())
    fits = [fit_model(model, counts, max_fit, observed_mean, quad_order) for model in MODEL_ORDER]

    summary_rows = []
    observed_pmf = np.bincount(observed, minlength=max_plot + 1)[:max_plot + 1] / len(observed)
    summary_rows.append({
        "model": "real",
        "n_parameters": 0,
        "nll": np.nan,
        "aic": np.nan,
        **metrics_from_pmf(observed_pmf),
    })
    for fit in fits:
        pmf = predicted_pmf(fit, max_plot, quad_order)
        params = summarize_params(fit.model, fit.params)
        summary_rows.append({
            "model": fit.model,
            "n_parameters": len(fit.params),
            "nll": fit.nll,
            "aic": 2 * len(fit.params) + 2 * fit.nll,
            "success": fit.success,
            "message": fit.message,
            **metrics_from_pmf(pmf),
            **params,
        })

    dataset_dir = output_dir / dataset
    dataset_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(dataset_dir / "summary.csv", index=False)
    save_result(dataset_dir / "stop_only_fit.joblib", {
        "dataset": dataset,
        "trial_count": int(len(observed)),
        "observed_counts": observed,
        "max_fit": max_fit,
        "max_plot": max_plot,
        "quad_order": quad_order,
        "fits": [{"model": fit.model, "params": fit.params, "nll": fit.nll,
                  "success": fit.success, "message": fit.message} for fit in fits],
        "summary": summary,
    })
    plot_distribution(dataset, observed, fits, max_plot, quad_order, dataset_dir / "stop_only_fit.png")
    return {"dataset": dataset, "path": str(dataset_dir), "best": summary.iloc[1:].sort_values("aic").iloc[0].to_dict()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["Xixi_mask_bhv-c0.25_dedup"])
    parser.add_argument("--output-dir", type=Path, default=ROOT / "exploration" / "stop_only_ddm")
    parser.add_argument("--max-plot", type=int, default=30)
    parser.add_argument("--quad-order", type=int, default=40)
    args = parser.parse_args(argv)
    for dataset in dict.fromkeys(args.datasets):
        print(run(dataset, args.output_dir, args.max_plot, args.quad_order), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
