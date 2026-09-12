#!/usr/bin/env python
"""Compare GA accuracy weights on the same dataset, without ranking weighted objectives."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.descriptive.categorical import plot_diagnostics as diagnostics
from uncertainty.categorical import parse_model_config
from uncertainty.categorical.generative import _prepare_score
from uncertainty.task import make_geometry
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dirs", type=Path, nargs="+", required=True,
                        help="Each path is a dataset directory containing fit joblibs")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    results = [diagnostics._load_results(path)[0] for path in args.result_dirs]
    results.sort(key=lambda result: result["config"]["fit"]["regularization"].get("accuracy_lambda", 0))
    config = results[0]["config"]
    dataset = results[0]["dataset"]
    geometry = make_geometry(config["task"]["scale"])
    model = parse_model_config(config["model"])
    path = args.data_dir / f"{dataset}.joblib"
    if dataset == "Xixi_mask_8" or dataset.startswith("Xixi_mask_8_"):
        path = args.data_dir / "Xixi_mask_8" / path.name
    data = diagnostics.load_data(path, geometry, model)
    tau = config["fit"]["regularization"].get("accuracy_tau", 0.02)
    scorer = _prepare_score(data, geometry, model, include_accuracy=True, accuracy_tau=tau)
    rows = []
    for result in results:
        current = result["config"]
        if (result["dataset"] != dataset or current["model"] != config["model"]
                or current["fit"]["regularization"].get("accuracy_tau", 0.02) != tau):
            raise ValueError("Comparison requires the same dataset, model and accuracy temperature.")
        metrics = diagnostics.replay_metrics([result], data, geometry, model)
        params = diagnostics._params(result)
        score = scorer(params)
        weight = current["fit"]["regularization"].get("accuracy_lambda", 0)
        row = (weight, metrics["overall_accuracy"][0], metrics["overall_top2"][0],
               score.exploration_nll / score.prediction_count,
               score.accuracy_loss / score.prediction_count, params.gamma)
        rows.append(row)
        print(f"lambda={weight:g} seed={result['fit_seed']} Top1={row[1]:.8%} Top2={row[2]:.8%} "
              f"NLL={score.exploration_nll:.8f} accuracy_loss_per_prediction={row[4]:.8f} "
              f"gamma={params.gamma:.8f} fit_seconds={result['fit_seconds']:.2f}", flush=True)
    values = np.asarray(rows)
    x = np.arange(len(rows))
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    figure.suptitle(f"Accuracy-weight comparison\n{dataset} | {int(data.lengths.sum()):,} predictions")
    for offset, column, label, color in ((-.18, 1, "Top-1", "#315b8a"), (.18, 2, "Top-2", "#458651")):
        bars = axes[0, 0].bar(x + offset, values[:, column], .34, label=label, color=color)
        axes[0, 0].bar_label(bars, labels=[f"{v:.2%}" for v in values[:, column]], padding=3, fontsize=9)
    axes[0, 0].set(title="Prediction accuracy", ylim=(0, 1), ylabel="Accuracy")
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0, 0].legend()
    for axis, column, title, ylabel, color in (
        (axes[0, 1], 3, "Raw NLL (lower is better)", "Nats / prediction", "#ac7540"),
        (axes[1, 0], 4, "Unweighted smooth accuracy loss", "Loss / prediction", "#976080"),
        (axes[1, 1], 5, "Distance exponent", "Gamma", "#606b70"),
    ):
        bars = axis.bar(x, values[:, column], .65, color=color)
        axis.bar_label(bars, fmt="%.4f", padding=3)
        axis.set(title=title, ylabel=ylabel, ylim=(0, max(values[:, column].max() * 1.18, .01)))
    for axis in axes.flat:
        axis.set_xticks(x, [f"{row[0]:g}" for row in rows])
        axis.set_xlabel("Accuracy lambda")
        axis.spines[["top", "right"]].set_visible(False)
    figure.supxlabel("One fit per weight. Same trials; no cross-seed intervals. Weighted objectives are not compared.", fontsize=10)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=170, facecolor="white")
    plt.close(figure)
    print(f"saved {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
