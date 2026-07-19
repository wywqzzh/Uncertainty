#!/usr/bin/env python
"""Analyze parameter stability for fixed-beta_u fits with optional forgetting."""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import SymLogNorm
from matplotlib.ticker import MaxNLocator, PercentFormatter
from scipy.stats import spearmanr


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.descriptive import plot_exploration_multiseed_analysis as multiseed  # noqa: E402
from uncertainty.model.descriptive.params import EXPLORE_BOUNDS_BASE, normalize_model_spec  # noqa: E402
from uncertainty.outputs import load_fit_result  # noqa: E402
from uncertainty.paths import exploration_comparison_dir, exploration_data_dir  # noqa: E402


DEFAULT_NO_FORGETTING_DIR = exploration_data_dir("04_skip_first_sep", "fixed")
DEFAULT_FORGETTING_DIR = exploration_data_dir("04_skip_first_sep", "forget")
DEFAULT_OUTPUT_DIR = exploration_comparison_dir("skip_first_sep")
SUMMARY_FILENAME = "parameter_stability_comparison.png"
RETENTION_FILENAME = "forgetting_retention_parameter_compensation.png"
GROUPS = ("B-fixed", "B-forgetting")
COLORS = {"B-fixed": "#2F6B9A", "B-forgetting": "#B14E3A"}
MARKERS = {"B-fixed": "o", "B-forgetting": "s"}
PARAMETER_ORDER = (
    "log_sigma_min_obs_init",
    "sigma_max_frac_obs_init",
    "log_sigma_min_obs_explore",
    "sigma_max_frac_obs_explore",
    "gamma_obs",
    "beta_v",
    "beta_d",
    "retention",
    "beta_side",
    "beta_switch",
    "beta_class1",
    "beta_class2",
    "beta_class3",
)
PARAMETER_LABELS = (
    "log sigma_min init",
    "sigma_max frac init",
    "log sigma_min explore",
    "sigma_max frac explore",
    "gamma_obs",
    "beta_v",
    "beta_d",
    "retention",
    "beta_side",
    "beta_switch",
    "beta_class1",
    "beta_class2",
    "beta_class3",
)


def _display_group(group: str, first_fixation_mode: str) -> str:
    prefix = "P" if first_fixation_mode == "predict" else "C"
    return f"{prefix}-{group.removeprefix('B-')}"


@dataclass(frozen=True)
class ParameterFit:
    dataset: str
    group: str
    fit_seed: int
    log_likelihood: float
    params: dict[str, float]
    optimizer_param_keys: tuple[str, ...]
    model_spec: dict[str, object]


def load_parameter_fit(item: tuple[str, str, Path]) -> ParameterFit:
    group, dataset, path = item
    result = load_fit_result(path, require_complete=False)
    if result.get("status") != "exploration_complete":
        raise ValueError(f"Expected exploration_complete result: {path}")
    model_spec = normalize_model_spec(result["run"].get("model_spec"))
    params = {
        str(key): float(value)
        for key, value in result["exploration"]["params"].items()
    }
    keys = tuple(str(key) for key in result["exploration"]["optimizer_param_keys"])
    missing = [key for key in keys if key not in params or key not in EXPLORE_BOUNDS_BASE]
    if missing:
        raise ValueError(f"Missing fitted parameter values or bounds in {path}: {missing}")
    return ParameterFit(
        dataset=dataset,
        group=group,
        fit_seed=int(result["run"]["seed"]),
        log_likelihood=float(result["exploration"]["ll"]),
        params=params,
        optimizer_param_keys=keys,
        model_spec=model_spec,
    )


def load_groups(
    group_dirs: dict[str, Path],
    datasets: tuple[str, ...],
    expected_count: int,
    workers: int,
) -> dict[str, dict[str, list[ParameterFit]]]:
    items: list[tuple[str, str, Path]] = []
    for group, root in group_dirs.items():
        paths_by_dataset = multiseed.discover_result_paths(root, datasets, expected_count)
        items.extend(
            (group, dataset, path)
            for dataset, paths in paths_by_dataset.items()
            for path in paths
        )
    if workers == 1:
        loaded = [load_parameter_fit(item) for item in items]
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            loaded = list(executor.map(load_parameter_fit, items, chunksize=1))
    grouped = {
        group: {dataset: [] for dataset in datasets}
        for group in group_dirs
    }
    for fit in loaded:
        grouped[fit.group][fit.dataset].append(fit)
    for dataset in datasets:
        seed_sets = {
            frozenset(fit.fit_seed for fit in grouped[group][dataset])
            for group in group_dirs
        }
        if len(seed_sets) != 1:
            raise ValueError(f"Groups do not contain paired fit seeds for {dataset}.")
    return grouped


def validate_group_specs(
    grouped: dict[str, dict[str, list[ParameterFit]]],
    *,
    first_fixation_mode: str,
) -> None:
    for group, by_dataset in grouped.items():
        expected_forgetting = group == "B-forgetting"
        for fits in by_dataset.values():
            key_sets = {fit.optimizer_param_keys for fit in fits}
            if len(key_sets) != 1:
                raise ValueError(f"Inconsistent optimizer keys within {group}: {key_sets}")
            for fit in fits:
                spec = fit.model_spec
                if (
                    bool(spec.get("forgetting", False)) != expected_forgetting
                    or float(spec.get("fixed_beta_u", np.nan)) != 70.0
                    or spec.get("update_mode") != "separate"
                    or spec.get("initialization_mode") != "center_observation"
                    or spec.get("first_fixation_mode") != first_fixation_mode
                    or spec.get("normalization") != "raw"
                    or spec.get("sigma_prior_mode") != "fixed"
                    or float(spec.get("sigma_prior_value", np.nan)) != 5.0
                ):
                    raise ValueError(f"Unexpected model specification in {group}.")
                if "beta_u" in fit.optimizer_param_keys:
                    raise ValueError("Fixed beta_u must not appear in optimizer_param_keys.")


def select_leading_basin(
    fits: list[ParameterFit],
) -> list[ParameterFit]:
    if not fits:
        raise ValueError("At least one fit is required.")
    proxy_scores = [
        multiseed.FitScore(
            dataset=fit.dataset,
            fit_seed=fit.fit_seed,
            log_likelihood=fit.log_likelihood,
            path=Path(),
        )
        for fit in fits
    ]
    basin_count, _, _, _ = multiseed.detect_high_quality_count(proxy_scores)
    selected = sorted(
        fits, key=lambda fit: (-fit.log_likelihood, fit.fit_seed)
    )[:basin_count]
    if len(selected) < 3:
        raise ValueError(
            f"Leading likelihood basin must contain at least 3 fits, got {len(selected)}."
        )
    return sorted(selected, key=lambda fit: fit.fit_seed)


def normalized_parameter_matrix(
    fits: list[ParameterFit],
    parameter_keys: tuple[str, ...],
) -> np.ndarray:
    values = np.empty((len(fits), len(parameter_keys)), dtype=np.float64)
    for col, key in enumerate(parameter_keys):
        lower, upper = EXPLORE_BOUNDS_BASE[key]
        values[:, col] = [
            (float(fit.params[key]) - float(lower)) / float(upper - lower)
            for fit in fits
        ]
    if not np.all(np.isfinite(values)):
        raise ValueError("Normalized parameter values must be finite.")
    return values


def stability_metrics(
    fits: list[ParameterFit],
) -> dict[str, object]:
    keys = fits[0].optimizer_param_keys
    if any(fit.optimizer_param_keys != keys for fit in fits):
        raise ValueError("Fits must use one optimizer parameter order.")
    matrix = normalized_parameter_matrix(fits, keys)
    q05, median, q95 = np.quantile(matrix, [0.05, 0.5, 0.95], axis=0)
    w90 = q95 - q05
    boundary_rate = np.mean((matrix <= 0.02) | (matrix >= 0.98), axis=0)
    correlation = np.full((len(keys), len(keys)), np.nan, dtype=np.float64)
    for row in range(len(keys)):
        for col in range(len(keys)):
            if np.std(matrix[:, row]) <= 1e-12 or np.std(matrix[:, col]) <= 1e-12:
                continue
            correlation[row, col] = float(
                spearmanr(matrix[:, row], matrix[:, col]).statistic
            )
    max_abs_correlation = np.zeros(len(keys), dtype=np.float64)
    for index in range(len(keys)):
        candidates = np.abs(np.delete(correlation[index], index))
        finite = candidates[np.isfinite(candidates)]
        max_abs_correlation[index] = float(np.max(finite)) if finite.size else 0.0
    return {
        "keys": keys,
        "matrix": matrix,
        "q05": q05,
        "median": median,
        "q95": q95,
        "w90": w90,
        "boundary_rate": boundary_rate,
        "correlation": correlation,
        "max_abs_correlation": max_abs_correlation,
    }


def _metric_on_common_axis(
    metrics: dict[str, object],
    field: str,
) -> np.ndarray:
    output = np.full(len(PARAMETER_ORDER), np.nan, dtype=np.float64)
    key_to_index = {key: index for index, key in enumerate(metrics["keys"])}
    values = np.asarray(metrics[field], dtype=np.float64)
    for output_index, key in enumerate(PARAMETER_ORDER):
        if key in key_to_index:
            output[output_index] = values[key_to_index[key]]
    return output


def print_stability_summary(
    grouped: dict[str, dict[str, list[ParameterFit]]],
    datasets: tuple[str, ...],
) -> dict[str, dict[str, tuple[list[ParameterFit], dict[str, object]]]]:
    analyzed: dict[str, dict[str, tuple[list[ParameterFit], dict[str, object]]]] = {
        group: {} for group in GROUPS
    }
    for dataset in datasets:
        for group in GROUPS:
            fits = grouped[group][dataset]
            selected = select_leading_basin(fits)
            metrics = stability_metrics(selected)
            analyzed[group][dataset] = (selected, metrics)
            w90 = np.asarray(metrics["w90"], dtype=np.float64)
            boundary = np.asarray(metrics["boundary_rate"], dtype=np.float64)
            max_corr = np.asarray(metrics["max_abs_correlation"], dtype=np.float64)
            unstable_keys = [
                key for key, value in zip(metrics["keys"], w90, strict=True)
                if value >= 0.20
            ]
            widest = sorted(
                zip(metrics["keys"], w90, strict=True),
                key=lambda item: item[1],
                reverse=True,
            )[:3]
            boundary_keys = [
                f"{key}:{value:.0%}"
                for key, value in zip(metrics["keys"], boundary, strict=True)
                if value >= 0.50
            ]
            print(
                f"{dataset} {group}: leading_basin={len(selected)}/{len(fits)} "
                f"median_W90={np.median(w90):.6f} "
                f"max_W90={np.max(w90):.6f} mean_boundary2={np.mean(boundary):.3%} "
                f"max_abs_rho={np.max(max_corr):.6f} unstable_W90_ge_0.2={unstable_keys}",
                flush=True,
            )
            print(
                "  widest_W90="
                + ", ".join(f"{key}:{value:.6g}" for key, value in widest)
                + f" boundary_rate_ge_50={boundary_keys}",
                flush=True,
            )
            if "retention" in metrics["keys"]:
                retention_values = np.asarray(
                    [fit.params["retention"] for fit in selected], dtype=np.float64
                )
                retention_q05, retention_q95 = np.quantile(
                    retention_values, [0.05, 0.95]
                )
                print(
                    f"  retention={np.mean(retention_values):.8f} +/- "
                    f"{np.std(retention_values):.8f} "
                    f"q05-q95=[{retention_q05:.8f}, {retention_q95:.8f}]",
                    flush=True,
                )
            sensitivity: list[str] = []
            best_ll = max(fit.log_likelihood for fit in fits)
            for threshold in (0.5, 1.0, 2.0, 5.0):
                subset = [
                    fit for fit in fits if best_ll - fit.log_likelihood <= threshold
                ]
                if len(subset) < 3:
                    sensitivity.append(f"d{threshold:g}:n={len(subset)}")
                    continue
                subset_w90 = np.asarray(stability_metrics(subset)["w90"], dtype=np.float64)
                sensitivity.append(
                    f"d{threshold:g}:n={len(subset)},maxW90={np.max(subset_w90):.6g}"
                )
            print("  threshold_sensitivity " + " ".join(sensitivity), flush=True)
    return analyzed


def plot_stability_summary(
    analyzed: dict[str, dict[str, tuple[list[ParameterFit], dict[str, object]]]],
    datasets: tuple[str, ...],
    output_path: str | Path,
    *,
    first_fixation_mode: str,
) -> Path:
    fig, axes = plt.subplots(
        4,
        len(datasets),
        figsize=(6.2 * len(datasets), 17.5),
        sharex="col",
        squeeze=False,
    )
    x = np.arange(len(PARAMETER_ORDER), dtype=np.float64)
    offsets = {"B-fixed": -0.15, "B-forgetting": 0.15}
    width = 0.28
    for col, dataset in enumerate(datasets):
        axes[0, col].set_title(dataset, fontsize=12)
        for group in GROUPS:
            selected, metrics = analyzed[group][dataset]
            color = COLORS[group]
            offset_x = x + offsets[group]
            q05 = _metric_on_common_axis(metrics, "q05")
            median = _metric_on_common_axis(metrics, "median")
            q95 = _metric_on_common_axis(metrics, "q95")
            valid = np.isfinite(median)
            axes[0, col].errorbar(
                offset_x[valid],
                median[valid],
                yerr=np.vstack((median[valid] - q05[valid], q95[valid] - median[valid])),
                color=color,
                marker=MARKERS[group],
                markersize=4.5,
                linewidth=1.2,
                capsize=2.0,
                label=(
                    f"{_display_group(group, first_fixation_mode)} "
                    f"(n={len(selected)})"
                ),
            )
            w90 = _metric_on_common_axis(metrics, "w90")
            boundary = _metric_on_common_axis(metrics, "boundary_rate")
            max_corr = _metric_on_common_axis(metrics, "max_abs_correlation")
            valid = np.isfinite(w90)
            axes[1, col].bar(
                offset_x[valid], w90[valid], width=width, color=color, alpha=0.82,
                edgecolor="white", linewidth=0.35,
            )
            axes[2, col].bar(
                offset_x[valid], boundary[valid], width=width, color=color, alpha=0.82,
                edgecolor="white", linewidth=0.35,
            )
            axes[3, col].bar(
                offset_x[valid], max_corr[valid], width=width, color=color, alpha=0.82,
                edgecolor="white", linewidth=0.35,
            )

        axes[0, col].set_ylim(-0.04, 1.04)
        axes[0, col].set_ylabel("Normalized median and 5-95% interval")
        axes[0, col].legend(frameon=False, fontsize=8, loc="best")
        axes[1, col].axhline(0.20, color="#46515C", linestyle="--", linewidth=1.0)
        axes[1, col].set_yscale("symlog", linthresh=1e-4, linscale=1.0)
        axes[1, col].set_ylim(0.0, 0.25)
        axes[1, col].set_ylabel("Normalized 90% width (symlog)")
        axes[2, col].set_ylim(0.0, 1.0)
        axes[2, col].set_ylabel("Within 2% of either bound")
        axes[2, col].yaxis.set_major_formatter(PercentFormatter(1.0))
        axes[3, col].set_ylim(0.0, 1.0)
        axes[3, col].set_ylabel("Max |Spearman rho| with another parameter")
        axes[3, col].set_xticks(x)
        axes[3, col].set_xticklabels(PARAMETER_LABELS, rotation=58, ha="right", fontsize=7.5)
        axes[3, col].set_xlabel("Optimized parameter")
        for row in range(4):
            axes[row, col].set_xlim(-0.6, len(PARAMETER_ORDER) - 0.4)
            axes[row, col].grid(axis="y", color="#D9DEE3", linewidth=0.7, alpha=0.75)
            axes[row, col].spines["top"].set_visible(False)
            axes[row, col].spines["right"].set_visible(False)
    fig.suptitle(
        "Parameter stability within the leading likelihood basin",
        fontsize=15,
        y=0.995,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.985), h_pad=2.0, w_pad=1.2)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def strongest_retention_relationship(
    metrics: dict[str, object],
) -> tuple[str, float]:
    keys = tuple(metrics["keys"])
    if "retention" not in keys:
        raise ValueError("Retention relationship requires a fitted retention parameter.")
    index = keys.index("retention")
    correlations = np.asarray(metrics["correlation"], dtype=np.float64)[index]
    candidates = [
        (key, float(correlations[col]))
        for col, key in enumerate(keys)
        if key != "retention" and np.isfinite(correlations[col])
    ]
    if not candidates:
        raise ValueError("No varying parameter is available for retention correlation.")
    return max(candidates, key=lambda item: abs(item[1]))


def plot_retention_compensation(
    analyzed: dict[str, dict[str, tuple[list[ParameterFit], dict[str, object]]]],
    datasets: tuple[str, ...],
    output_path: str | Path,
) -> Path:
    fig, axes = plt.subplots(
        1, len(datasets), figsize=(5.7 * len(datasets), 5.0), squeeze=False
    )
    scatter = None
    all_delta_nll = []
    for dataset in datasets:
        fits, _ = analyzed["B-forgetting"][dataset]
        best_ll = max(fit.log_likelihood for fit in fits)
        all_delta_nll.extend(best_ll - fit.log_likelihood for fit in fits)
    max_delta = max(all_delta_nll, default=0.0)
    norm = SymLogNorm(linthresh=0.05, vmin=0.0, vmax=max(0.05, max_delta))
    for ax, dataset in zip(axes.ravel(), datasets, strict=True):
        fits, metrics = analyzed["B-forgetting"][dataset]
        related_key, rho = strongest_retention_relationship(metrics)
        lower, upper = EXPLORE_BOUNDS_BASE[related_key]
        retention = np.asarray([fit.params["retention"] for fit in fits], dtype=np.float64)
        related = np.asarray(
            [(fit.params[related_key] - lower) / (upper - lower) for fit in fits],
            dtype=np.float64,
        )
        best_ll = max(fit.log_likelihood for fit in fits)
        delta_nll = np.asarray(
            [best_ll - fit.log_likelihood for fit in fits], dtype=np.float64
        )
        scatter = ax.scatter(
            retention,
            related,
            c=delta_nll,
            cmap="viridis",
            norm=norm,
            s=27,
            alpha=0.78,
            edgecolors="white",
            linewidths=0.3,
        )
        ax.text(
            0.04,
            0.96,
            f"Spearman rho={rho:.3f}\nn={len(fits)}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
        )
        ax.set_title(dataset)
        ax.set_xlabel("Retention (focused scale)")
        ax.set_ylabel(f"Normalized {related_key} (focused scale)")
        x_span = float(np.ptp(retention))
        y_span = float(np.ptp(related))
        x_pad = max(0.15 * x_span, 1e-5)
        y_pad = max(0.15 * y_span, 1e-5)
        ax.set_xlim(float(np.min(retention) - x_pad), float(np.max(retention) + x_pad))
        ax.set_ylim(float(np.min(related) - y_pad), float(np.max(related) + y_pad))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, prune="both"))
        ax.grid(color="#D9DEE3", linewidth=0.7, alpha=0.75)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        print(
            f"{dataset} retention strongest relationship: {related_key} rho={rho:.6f}",
            flush=True,
        )
    if scatter is None:
        raise RuntimeError("No retention points were plotted.")
    fig.suptitle("Retention compensation within the leading likelihood basin", y=0.98)
    fig.subplots_adjust(left=0.06, right=0.88, bottom=0.14, top=0.84, wspace=0.28)
    colorbar = fig.colorbar(scatter, ax=axes.ravel().tolist(), fraction=0.025, pad=0.035)
    colorbar.set_label("Delta NLL from best fit in leading basin")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-forgetting-dir", type=Path, default=DEFAULT_NO_FORGETTING_DIR)
    parser.add_argument("--forgetting-dir", type=Path, default=DEFAULT_FORGETTING_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--datasets", default=",".join(multiseed.DEFAULT_DATASETS))
    parser.add_argument("--expected-count", type=int, default=200)
    parser.add_argument(
        "--first-fixation-mode",
        choices=("predict", "condition"),
        default="condition",
    )
    parser.add_argument(
        "--workers", type=int, default=min(64, max(1, os.cpu_count() or 1))
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.expected_count < 1 or args.workers < 1:
        raise ValueError("Counts and workers must be positive.")
    datasets = multiseed.parse_datasets(args.datasets)
    grouped = load_groups(
        {
            "B-fixed": args.no_forgetting_dir,
            "B-forgetting": args.forgetting_dir,
        },
        datasets,
        args.expected_count,
        args.workers,
    )
    validate_group_specs(grouped, first_fixation_mode=args.first_fixation_mode)
    analyzed = print_stability_summary(grouped, datasets)
    summary_output = plot_stability_summary(
        analyzed,
        datasets,
        args.output_dir / SUMMARY_FILENAME,
        first_fixation_mode=args.first_fixation_mode,
    )
    retention_output = plot_retention_compensation(
        analyzed,
        datasets,
        args.output_dir / RETENTION_FILENAME,
    )
    print(f"Wrote {summary_output}", flush=True)
    print(f"Wrote {retention_output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
