from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATASET = "Xixi_mask_bhv-c0.0625_dedup"
LAMBDAS = ["0", "0p1", "0p2", "0p5", "0p8", "1"]
LAMBDA_VALUES = {"0": 0.0, "0p1": 0.1, "0p2": 0.2, "0p5": 0.5, "0p8": 0.8, "1": 1.0}


def load_fit(run_dir: Path) -> dict:
    path = run_dir / "data" / DATASET / f"{DATASET}_seed-1234.joblib"
    return joblib.load(path)


def load_mechanism(run_dir: Path) -> dict:
    path = run_dir / "mechanism_comparison" / "data" / DATASET / "mechanism_metrics.joblib"
    return joblib.load(path)


def probability(frame: pd.DataFrame, source: str) -> pd.Series:
    part = frame.loc[frame["source"] == source, ["fixation_count", "probability"]]
    return part.set_index("fixation_count")["probability"]


def tail_probability(dist: pd.Series, cutoff: int) -> float:
    return float(dist.loc[dist.index >= cutoff].sum())


def total_variation(real: pd.Series, model: pd.Series) -> float:
    counts = sorted(set(real.index) | set(model.index))
    real = real.reindex(counts, fill_value=0.0)
    model = model.reindex(counts, fill_value=0.0)
    return float(0.5 * np.abs(real.to_numpy() - model.to_numpy()).sum())


def collect(base: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_rows = []
    count_rows = []
    for tag in LAMBDAS:
        run_dir = base / f"lambda_{tag}"
        fit = load_fit(run_dir)
        test = fit["test"]
        metrics = load_mechanism(run_dir)
        summary = metrics["summary"]
        counts = metrics["fixation_counts"].copy()
        counts["terminal_lambda"] = LAMBDA_VALUES[tag]
        count_rows.append(counts)

        real_dist = probability(counts, "real")
        model_dist = probability(counts, "model")
        real_summary = summary.loc[summary["source"] == "real"].iloc[0]
        model_summary = summary.loc[summary["source"] == "model"].iloc[0]
        metric_rows.append(
            {
                "terminal_lambda": LAMBDA_VALUES[tag],
                "best_epoch": fit["best_epoch"],
                "epochs": fit["epochs"],
                "validation_selection_score": fit["validation"]["selection_score"],
                "test_fixation_top1": test["fixation_top1"],
                "test_fixation_top2": test["fixation_top2"],
                "test_balanced_stop_top1": test["balanced_stop_top1"],
                "test_terminal_stop_top1": test["terminal_stop_top1"],
                "test_continue_top1": test["continue_top1"],
                "test_choice_top1": test["choice_top1"],
                "test_choice_top2": test["choice_top2"],
                "test_stop_time_nll": test["stop_time_nll_mean"],
                "test_fixation_nll": test["fixation_nll_mean"],
                "test_choice_nll": test["choice_nll_mean"],
                "stop_boundary": float(np.logaddexp(0.0, fit["state_dict"]["raw_stop_boundary"])),
                "stop_temperature": float(np.logaddexp(0.0, fit["state_dict"]["raw_stop_temperature"])),
                "real_fixation_count_mean": real_summary["fixation_count_mean"],
                "model_fixation_count_mean": model_summary["fixation_count_mean"],
                "real_fixation_count_std": real_summary["fixation_count_std"],
                "model_fixation_count_std": model_summary["fixation_count_std"],
                "real_tail_ge10": tail_probability(real_dist, 10),
                "model_tail_ge10": tail_probability(model_dist, 10),
                "real_tail_ge15": tail_probability(real_dist, 15),
                "model_tail_ge15": tail_probability(model_dist, 15),
                "fixation_count_tv": total_variation(real_dist, model_dist),
            }
        )
    return pd.DataFrame(metric_rows), pd.concat(count_rows, ignore_index=True)


def plot_accuracy(metrics: pd.DataFrame, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    columns = [
        ("test_fixation_top1", "fixation top1"),
        ("test_balanced_stop_top1", "balanced stop top1"),
        ("test_terminal_stop_top1", "terminal stop top1"),
        ("test_choice_top1", "choice top1"),
    ]
    x = metrics["terminal_lambda"].to_numpy()
    for column, label in columns:
        ax.plot(x, metrics[column] * 100, marker="o", linewidth=2, label=label)
    ax.set_xlabel("terminal lambda")
    ax.set_ylabel("test accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_xticks(x)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def plot_count_grid(counts: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8), sharex=True, sharey=True)
    for ax, lam in zip(axes.ravel(), sorted(counts["terminal_lambda"].unique())):
        part = counts[counts["terminal_lambda"] == lam]
        for source, color in [("real", "black"), ("model", "tab:orange")]:
            source_part = part[part["source"] == source].sort_values("fixation_count")
            ax.plot(
                source_part["fixation_count"],
                source_part["probability"] * 100,
                marker="o",
                markersize=3,
                linewidth=1.8,
                color=color,
                label=source,
            )
        ax.set_title(f"lambda={lam:g}")
        ax.grid(alpha=0.2)
        ax.set_xlim(-0.5, 21.5)
    for ax in axes[-1, :]:
        ax.set_xlabel("fixation count")
    for ax in axes[:, 0]:
        ax.set_ylabel("trial probability (%)")
    axes[0, 0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def plot_count_summary(metrics: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    x = metrics["terminal_lambda"].to_numpy()
    axes[0].plot(x, metrics["real_fixation_count_mean"], color="black", marker="o", label="real")
    axes[0].plot(x, metrics["model_fixation_count_mean"], color="tab:orange", marker="o", label="model")
    axes[0].set_title("mean count")
    axes[1].plot(x, metrics["real_tail_ge10"] * 100, color="black", marker="o", label="real")
    axes[1].plot(x, metrics["model_tail_ge10"] * 100, color="tab:orange", marker="o", label="model")
    axes[1].set_title("P(count >= 10)")
    axes[2].plot(x, metrics["fixation_count_tv"], color="tab:blue", marker="o")
    axes[2].set_title("distribution TV distance")
    for ax in axes:
        ax.set_xlabel("terminal lambda")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("fixation count")
    axes[1].set_ylabel("probability (%)")
    axes[2].set_ylabel("TV")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("exploration/bayesian_dynamic_decision_mlp_xixi00625_terminal_sweep"))
    args = parser.parse_args()
    output = args.base / "summary"
    output.mkdir(parents=True, exist_ok=True)
    metrics, counts = collect(args.base)
    metrics.to_csv(output / "lambda_sweep_metrics.csv", index=False)
    counts.to_csv(output / "fixation_count_distributions.csv", index=False)
    plot_accuracy(metrics, output / "1_test_accuracy_by_terminal_lambda.png")
    plot_count_grid(counts, output / "2_fixation_count_distribution_by_terminal_lambda.png")
    plot_count_summary(metrics, output / "3_fixation_count_summary_by_terminal_lambda.png")
    print(metrics.to_string(index=False))
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
