#!/usr/bin/env python
"""Compare categorical fits across ranking-loss weights."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

PROJECT_ROOT = Path(__file__).resolve().parents[3]
for root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from scripts.descriptive.categorical.fit_multiseed import load_data, select_first_basin
from scripts.descriptive.categorical.plot_diagnostics import (
    _flat_params,
    _load_results,
    _params,
)
from uncertainty.categorical import parse_model_config, run_model
from uncertainty.task import make_geometry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--lambdas", nargs="+", type=float, required=True)
    parser.add_argument("--results-dir", type=Path,
                        default=PROJECT_ROOT / "exploration" / "categorical_rank_sweep")
    parser.add_argument("--lambda-one-dir", type=Path,
                        default=PROJECT_ROOT / "exploration" / "categorical_relations_tree_mi_rank1" / "data")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "processed")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "exploration" / "categorical_rank_sweep" / "figs")
    args = parser.parse_args(argv)

    rows = []
    for rank_lambda in args.lambdas:
        directory = (args.lambda_one_dir / args.dataset if rank_lambda == 1
                     else args.results_dir / f"rank-{rank_lambda:g}" / "data" / args.dataset)
        results = [result for result in _load_results(directory)
                   if 1234 <= int(result["fit_seed"]) < 1284]
        selected = select_first_basin(results)
        best = selected[0]
        config = best["config"]
        geometry = make_geometry(float(config["task"]["scale"]))
        model = parse_model_config(config["model"])
        data = load_data(args.data_dir / f"{args.dataset}.joblib", geometry, model)
        run = run_model(data, geometry, model, _params(best))
        active = np.arange(data.max_fixations)[None, :] < data.lengths[:, None]
        probabilities = run.fixation_probabilities[active]
        targets = data.fixations[active] - 1
        predictions = np.argmax(probabilities, axis=1)
        top2 = np.argsort(-probabilities, axis=1, kind="stable")[:, :2]
        log_probabilities = np.log(np.maximum(probabilities, 1e-300))
        wrong = log_probabilities.copy()
        wrong[np.arange(len(targets)), targets] = -np.inf
        ranking_loss = np.logaddexp(
            0.0,
            wrong.max(axis=1) - log_probabilities[np.arange(len(targets)), targets],
        ).sum()
        parameters = [_flat_params(result) for result in selected]
        beta_mi = np.array([item["beta_path_information"] for item in parameters])
        score = best["fit_result"]["score"]
        rows.append({
            "lambda": rank_lambda,
            "selected": len(selected),
            "top1": float(np.mean(predictions == targets)),
            "top2": float(np.mean(np.any(top2 == targets[:, None], axis=1))),
            "nll": float(score["exploration_nll"]),
            "rank": float(ranking_loss),
            "predictions": int(score["prediction_count"]),
            "beta_mi": float(beta_mi.mean()),
            "beta_mi_std": float(beta_mi.std()),
            "seed": int(best["fit_seed"]),
        })

    labels = [f"{row['lambda']:g}" for row in rows]
    x = np.arange(len(rows))
    width = 0.38
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)

    axes[0, 0].bar(x - width / 2, [row["top1"] for row in rows], width, label="Top-1")
    axes[0, 0].bar(x + width / 2, [row["top2"] for row in rows], width, label="Top-2")
    axes[0, 0].set(title="Prediction accuracy", ylabel="Accuracy", ylim=(0, 1), xticks=x, xticklabels=labels)
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0, 0].legend()

    baseline = rows[0]["nll"] / rows[0]["predictions"]
    axes[0, 1].bar(x, [row["nll"] / row["predictions"] - baseline for row in rows])
    axes[0, 1].axhline(0, color="#444444", linewidth=.8)
    axes[0, 1].set(title="Raw NLL cost relative to lambda=0", ylabel="Delta NLL / prediction",
                   xticks=x, xticklabels=labels)

    axes[1, 0].bar(x, [row["beta_mi"] for row in rows],
                   yerr=[row["beta_mi_std"] for row in rows], capsize=3)
    axes[1, 0].set(title="Path-information coefficient", ylabel="beta_path_information",
                   xlabel="rank lambda", xticks=x, xticklabels=labels)

    axes[1, 1].bar(x, [row["rank"] / row["predictions"] for row in rows])
    axes[1, 1].set(title="Unweighted ranking loss", ylabel="Ranking loss / prediction",
                   xlabel="rank lambda", xticks=x, xticklabels=labels)

    for axis in axes.flat:
        axis.grid(axis="y", alpha=.2)
    figure.suptitle(
        f"Rank-loss sweep | {args.dataset}\n"
        "50 paired fit seeds per lambda; first-basin fit selection",
        fontsize=14,
    )
    output = args.output_dir / args.dataset
    output.mkdir(parents=True, exist_ok=True)
    path = output / "rank_lambda_comparison.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)

    print("lambda selected seed top1 top2 nll_per_prediction rank_per_prediction beta_mi")
    for row in rows:
        print(f"{row['lambda']:g} {row['selected']} {row['seed']} "
              f"{row['top1']:.6f} {row['top2']:.6f} "
              f"{row['nll'] / row['predictions']:.6f} "
              f"{row['rank'] / row['predictions']:.6f} {row['beta_mi']:.6f}")
    print(f"saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
