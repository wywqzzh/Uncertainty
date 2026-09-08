#!/usr/bin/env python
"""Plot switch probabilities and fit an unbounded exponential curve."""

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from scripts.descriptive.categorical.fit_multiseed import load_data, select_first_basin
from scripts.descriptive.categorical.plot_diagnostics import (
    _load_results, _params, plot_dynamic_switch,
)
from uncertainty.categorical import parse_model_config, run_model
from uncertainty.task import make_geometry


def switch_counts(sequences, side) -> tuple[np.ndarray, np.ndarray]:
    """Count switches and opportunities, excluding steps without a next fixation."""
    runs, switched = [], []
    for sequence in sequences:
        length = 1
        for previous, current in zip(sequence[:-1], sequence[1:]):
            is_switch = side[previous] != side[current]
            runs.append(length)
            switched.append(is_switch)
            if is_switch:
                length = 1
            else:
                length += 1
    runs = np.asarray(runs, dtype=np.int64)
    return (np.bincount(runs[np.asarray(switched, dtype=bool)], minlength=max(runs, default=0) + 1)[1:],
            np.bincount(runs)[1:])


def exponential_curve(r, r0: float, tau: float, bias: float) -> np.ndarray:
    return 0.5 * np.expm1((np.asarray(r) - r0) / tau) + bias


def fit_exponential(positions, probabilities, opportunities) -> np.ndarray:
    """Weight each rate by its number of observed next-fixation decisions."""
    weights = np.sqrt(opportunities / opportunities.sum())

    def residual(parameters):
        return weights * (exponential_curve(positions, *parameters) - probabilities)

    fits = [least_squares(
        residual, [np.median(positions), tau, 0.5],
        bounds=([-np.inf, 1e-6, -np.inf], [np.inf, np.inf, np.inf]),
        max_nfev=10000, ftol=1e-12, xtol=1e-12, gtol=1e-12,
    ) for tau in (1.0, 2.0, 4.0, 8.0)]
    return min(fits, key=lambda fit: np.dot(fit.fun, fit.fun)).x


def plot_model_switch(args, frame) -> Path:
    geometry = make_geometry(1.0)
    selected = select_first_basin(_load_results(args.results_dir / args.dataset))
    best = selected[0]
    model = parse_model_config(best["config"]["model"])
    data = load_data(ROOT / "data" / "processed" / f"{args.dataset}.joblib", geometry, model)
    run = run_model(data, geometry, model, _params(best))
    output = args.output_dir / "dynamic_switch_diagnostics.png"
    plot_dynamic_switch(
        data, run, model, _params(best), geometry, args.output_dir,
        f"{args.dataset} | best fit seed={best['fit_seed']}",
        "Single best fit; no cross-seed averaging.",
    )
    print(f"Selected basin: {len(selected)} fits; best seed={best['fit_seed']}")
    print(f"beta_switch={_params(best).beta_switch:.9f}; replay NLL={run.score.exploration_nll:.6f}")
    print(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path)
    args = parser.parse_args()
    frame = joblib.load(ROOT / "data" / "processed" / f"{args.dataset}.joblib")
    frame = frame.loc[frame["choice_valid"]]
    switches, opportunities = switch_counts(frame["fixation_seq"], make_geometry(1.0).side)
    if not len(opportunities):
        raise ValueError("No adjacent fixation transitions in this dataset.")
    probabilities = switches / opportunities
    positions = np.arange(1, len(opportunities) + 1)
    r0, tau, bias = fit_exponential(positions, probabilities, opportunities)
    fitted = exponential_curve(positions, r0, tau, bias)
    weighted_rmse = np.sqrt(np.average((fitted - probabilities) ** 2, weights=opportunities))
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    bars = ax.bar(positions, probabilities, color="#3687a5", width=0.72,
                  alpha=0.8, label="Observed switch probability")
    for position, probability, count in zip(positions, probabilities, opportunities):
        ax.text(position, probability + 0.015,
                f"{probability:.1%}\nn={count:,}", ha="center", va="bottom", fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set(xlabel="Current consecutive same-side fixations (r)",
           ylabel="Probability of switching on the next fixation", xticks=positions,
           ylim=(min(0, fitted.min() - 0.05), max(1.13, fitted.max() + 0.1)),
           yticks=np.arange(0, 1.01, 0.2),
           title=f"Next-fixation switch probability by run length\n{args.dataset}")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.spines[["top", "right"]].set_visible(False)
    grid = np.linspace(1, len(opportunities), 300)
    curve, = ax.plot(grid, exponential_curve(grid, r0, tau, bias),
                     color="#ba4050", linewidth=2.2, zorder=2,
                     label="Decision-count-weighted exponential fit (no clipping)")
    ax.text(0.03, 0.95,
            "$g(r)=\\frac{1}{2}[\\exp((r-r_0)/\\tau)-1]+b$\n"
            rf"$r_0={r0:.3f},\quad \tau={tau:.3f},\quad b={bias:.3f}$"
            f"\nWeighted RMSE: {weighted_rmse:.2%}",
            transform=ax.transAxes, va="top", fontsize=11)
    fig.legend(handles=[bars, curve], loc="outside lower center", frameon=False,
               fontsize=9, ncols=2)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "switch_probability_by_run_length.png"
    fig.savefig(output, dpi=180)
    plt.close(fig)
    for length, count, total in zip(positions, switches, opportunities):
        print(f"r={length}: {count}/{total} = {count / total:.2%}")
    print(f"r0={r0:.9f}, tau={tau:.9f}, b={bias:.9f}; weighted RMSE={weighted_rmse:.9f}")
    print(f"Fitted rates: {fitted}")
    print(output)

    if args.results_dir is not None:
        plot_model_switch(args, frame)


if __name__ == "__main__":
    main()
