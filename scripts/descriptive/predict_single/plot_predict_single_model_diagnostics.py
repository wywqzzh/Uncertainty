#!/usr/bin/env python
"""Plot one exploration-only diagnostic figure per model and dataset."""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.descriptive.core import plot_exploration_multiseed_analysis as analysis  # noqa: E402
from scripts.descriptive.predict_single import plot_predict_single_all_model_comparison as registry  # noqa: E402
from uncertainty.outputs import (  # noqa: E402
    exploration_belief_payload,
    exploration_params_payload,
    load_fit_result,
)
from uncertainty.paths import processed_data_path  # noqa: E402
from uncertainty.plotting import belief_over_time as belief_plotting  # noqa: E402
from uncertainty.plotting import descriptive_summary as summary_plotting  # noqa: E402
from uncertainty.plotting import observation_noise as noise_plotting  # noqa: E402
from uncertainty.plotting.panels import (  # noqa: E402
    plot_fixation_accuracy_panel,
    plot_parameter_panel,
)


EXPERIMENT_ROOT = PROJECT_ROOT / "exploration" / "02_predict_single"
OUTPUT_ROOT = EXPERIMENT_ROOT / "figs"
DATASETS = analysis.DEFAULT_DATASETS
DATASET_LABELS = registry.DATASET_LABELS
MODEL_CATEGORIES = (
    "direct",
    "direct_forget",
    "lookahead",
    "lookahead_forget",
)


@dataclass(frozen=True)
class DiagnosticTask:
    model_key: str
    model_label: str
    dataset: str
    result_path: Path
    selected_count: int
    output_path: Path
    fixation_node: int
    trim_largest: int


def model_category(entry: registry.ModelEntry) -> str:
    if entry.group_id == "direct_forget_fixed_beta_u":
        return "direct_forget"
    if entry.group_id not in MODEL_CATEGORIES:
        raise ValueError(f"Unknown model group {entry.group_id!r}.")
    return entry.group_id


def model_folder_name(entry: registry.ModelEntry) -> str:
    """Return a unique model folder name within its four-way category."""

    if entry.group_id == "direct_forget":
        return f"free_{entry.model_id}"
    if entry.group_id == "direct_forget_fixed_beta_u":
        return f"fixed_beta_u_{entry.model_id}"
    return entry.model_id


def model_relative_dir(entry: registry.ModelEntry) -> Path:
    return Path(model_category(entry)) / model_folder_name(entry)


def parse_model_keys(
    value: str,
    entries: tuple[registry.ModelEntry, ...],
) -> tuple[registry.ModelEntry, ...]:
    text = str(value).strip()
    if text.lower() == "all":
        return entries
    requested = tuple(part.strip() for part in text.split(",") if part.strip())
    by_key = {entry.key: entry for entry in entries}
    invalid = [key for key in requested if key not in by_key]
    if not requested or invalid or len(set(requested)) != len(requested):
        raise ValueError(f"Invalid or repeated model keys: {invalid}.")
    return tuple(by_key[key] for key in requested)


def best_existing_score(scores: list[analysis.FitScore]) -> analysis.FitScore:
    """Return the highest-likelihood score whose full result still exists."""

    existing = [score for score in scores if score.path.is_file()]
    if not existing:
        raise FileNotFoundError("No cataloged full fit result remains available.")
    return max(existing, key=lambda score: (score.log_likelihood, -score.fit_seed))


def build_tasks(
    entries: tuple[registry.ModelEntry, ...],
    datasets: tuple[str, ...],
    *,
    output_root: str | Path = OUTPUT_ROOT,
    fixation_node: int = 3,
    trim_largest: int = 0,
) -> tuple[DiagnosticTask, ...]:
    tasks: list[DiagnosticTask] = []
    output_root = Path(output_root)
    for entry in entries:
        ranked = analysis.load_catalog_rank_scores(entry.data_dir, datasets)
        if ranked is None:
            paths = analysis.discover_result_paths(entry.data_dir, datasets, None)
            ranked = analysis.load_all_rank_scores(paths, workers=1)
        analysis.validate_score_update_mode(ranked, "single")
        selected_counts = analysis.resolve_top_count_mapping(
            "auto", ranked, datasets
        )
        for dataset in datasets:
            best = best_existing_score(ranked[dataset])
            tasks.append(
                DiagnosticTask(
                    model_key=entry.key,
                    model_label=entry.label,
                    dataset=dataset,
                    result_path=best.path,
                    selected_count=int(selected_counts[dataset]),
                    output_path=(
                        output_root
                        / model_relative_dir(entry)
                        / f"{dataset}.png"
                    ),
                    fixation_node=int(fixation_node),
                    trim_largest=int(trim_largest),
                )
            )
    outputs = [task.output_path.resolve() for task in tasks]
    if len(outputs) != len(set(outputs)):
        raise RuntimeError("Diagnostic registry produced duplicate output paths.")
    return tuple(tasks)


def chosen_paths_by_trial_id(df) -> dict[int, tuple[int, int, int]]:
    if "trial_uid" not in df.columns or "chosen_path" not in df.columns:
        raise KeyError("Dataset must contain trial_uid and chosen_path columns.")
    if df["trial_uid"].isna().any() or df["trial_uid"].duplicated().any():
        raise ValueError("trial_uid must contain unique non-missing values.")
    paths: dict[int, tuple[int, int, int]] = {}
    for row in df.itertuples(index=False):
        path = tuple(int(node) for node in row.chosen_path)
        if (
            len(path) != 3
            or len(set(path)) != 3
            or any(node < 1 or node > 14 for node in path)
        ):
            raise ValueError(
                f"Trial {row.trial_uid} has invalid chosen_path={path}."
            )
        paths[int(row.trial_uid)] = path
    return paths


def exploration_behavioral_params(
    params: dict[str, float],
    model_spec: dict[str, Any],
) -> dict[str, list[tuple[str, float]]]:
    """Extract only policy parameters that are active in this exploration fit."""

    names: list[str] = []
    if str(model_spec.get("exploration_policy", "direct")) == "lookahead_focal":
        if str(model_spec.get("lookahead_objective", "")) == "sigma_confidence":
            names.extend(("beta_v_path", "beta_u_path"))
        names.append("beta_q")
    else:
        names.extend(("beta_u", "beta_v"))
    biases = tuple(model_spec.get("enabled_biases", ()))
    if "class" in biases:
        names.extend(("beta_class1", "beta_class2", "beta_class3"))
    for bias, parameter in (
        ("side", "beta_side"),
        ("switch", "beta_switch"),
        ("tree", "beta_tree"),
    ):
        if bias in biases:
            names.append(parameter)
    if bool(model_spec.get("use_distance", True)):
        names.append("beta_d")
    if bool(model_spec.get("forgetting", False)):
        names.append("retention")
    missing = [name for name in names if name not in params]
    if missing:
        raise KeyError(f"Exploration result is missing policy parameters: {missing}.")
    return {
        "exploration": [(name, float(params[name])) for name in names],
        "choice": [],
    }


def load_diagnostics(task: DiagnosticTask) -> dict[str, Any]:
    result = load_fit_result(task.result_path, require_complete=False)
    belief_payload = exploration_belief_payload(result)
    params_payload = exploration_params_payload(result)
    model_spec = dict(params_payload["metadata"]["model_spec"])
    if str(model_spec["update_mode"]) != "single":
        raise ValueError(
            f"Expected single update mode for {task.model_key}, got "
            f"{model_spec['update_mode']}."
        )
    data_path = processed_data_path(task.dataset)
    df = summary_plotting.load_trial_dataframe(data_path)
    exploration_metrics = summary_plotting.compute_stepwise_top1_accuracy(
        belief_payload, df
    )
    belief_metrics = belief_plotting.compute_belief_over_time(
        belief_payload,
        params_payload=params_payload,
    )
    path_metrics = belief_plotting.compute_chosen_path_uncertainty_over_time(
        belief_payload,
        chosen_paths_by_trial_id(df),
        sigma_prior=float(params_payload["params"]["sigma_prior"]),
    )
    obs_profiles = [
        noise_plotting.compute_obs_sigma_profile(
            params_payload,
            fixation_node=task.fixation_node,
            stage=stage,
            l=float(params_payload["metadata"]["l"]),
        )
        for stage in noise_plotting._stages_for_update_mode(
            str(model_spec["update_mode"])
        )
    ]
    optimizer_keys = tuple(result["exploration"]["optimizer_param_keys"])
    n_predictions = int(exploration_metrics["overall_total"])
    nll = -float(result["exploration"]["ll"])
    bic = 2.0 * nll + len(optimizer_keys) * np.log(float(n_predictions))
    return {
        "exploration_metrics": exploration_metrics,
        "behavioral_params": exploration_behavioral_params(
            dict(params_payload["params"]),
            model_spec,
        ),
        "belief_metrics": belief_metrics,
        "path_metrics": path_metrics,
        "obs_profiles": obs_profiles,
        "fit_summary": {
            "fit_seed": int(result["run"]["seed"]),
            "nll": nll,
            "mean_nll": nll / float(n_predictions),
            "bic": float(bic),
            "n_free_params": len(optimizer_keys),
            "n_predictions": n_predictions,
            "selected_count": task.selected_count,
        },
    }


def _plot_fit_summary(ax: plt.Axes, metrics: dict[str, Any]) -> None:
    ax.axis("off")
    lines = (
        f"Best fit seed: {int(metrics['fit_seed'])}",
        f"NLL: {float(metrics['nll']):,.2f}",
        f"Mean NLL: {float(metrics['mean_nll']):.4f}",
        f"BIC: {float(metrics['bic']):,.2f}",
        f"Free parameters: {int(metrics['n_free_params'])}",
        f"Predictions: {int(metrics['n_predictions']):,}",
        f"Selected basin: {int(metrics['selected_count'])} seeds",
    )
    ax.set_title("Exploration Fit Summary", fontsize=11.5)
    ax.text(
        0.03,
        0.93,
        "\n".join(lines),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10.5,
        linespacing=1.45,
    )


def _plot_node_belief_panels(
    fig: plt.Figure,
    spec,
    metrics: dict[str, Any],
) -> None:
    subgrid = spec.subgridspec(2, 3, wspace=0.24, hspace=0.34)
    time_index = np.asarray(metrics["time_index"], dtype=np.int64)
    errorevery = max(1, int(np.ceil(len(time_index) / 10.0)))
    for column, ((layer_name, node_ids), colors) in enumerate(
        zip(
            belief_plotting._LAYER_GROUPS,
            belief_plotting._LAYER_COLORS,
            strict=True,
        )
    ):
        belief_plotting._plot_layer_panel(
            fig.add_subplot(subgrid[0, column]),
            time_index,
            np.asarray(metrics["mean_mu_diff"], dtype=np.float64),
            np.asarray(metrics["sem_mu_diff"], dtype=np.float64),
            node_ids,
            colors,
            ylabel=r"$\mu_t - \mu_{final}$",
            title=f"{layer_name}: value diff",
            errorevery=errorevery,
            show_xlabel=False,
        )
        belief_plotting._plot_layer_panel(
            fig.add_subplot(subgrid[1, column]),
            time_index,
            np.asarray(metrics["mean_sigma"], dtype=np.float64),
            np.asarray(metrics["sem_sigma"], dtype=np.float64),
            node_ids,
            colors,
            ylabel="Uncertainty (sigma)",
            title=f"{layer_name}: uncertainty",
            errorevery=errorevery,
            show_xlabel=True,
        )


def plot_diagnostics(
    diagnostics: dict[str, Any],
    output_path: str | Path,
    title: str,
    *,
    trim_largest: int = 0,
) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(22.0, 23.0), constrained_layout=False)
    grid = fig.add_gridspec(
        5,
        6,
        height_ratios=[1.15, 1.05, 1.25, 1.25, 1.15],
        hspace=0.60,
        wspace=0.58,
    )
    plot_fixation_accuracy_panel(
        fig.add_subplot(grid[0, 0:2]),
        diagnostics["exploration_metrics"],
    )
    _plot_fit_summary(fig.add_subplot(grid[0, 2]), diagnostics["fit_summary"])
    plot_parameter_panel(
        fig.add_subplot(grid[0, 3:6]),
        diagnostics["behavioral_params"],
    )

    profiles = diagnostics["obs_profiles"]
    profile_grid = grid[1, :].subgridspec(1, len(profiles), wspace=0.28)
    for index, profile in enumerate(profiles):
        noise_plotting._plot_obs_sigma_profile_on_axis(
            fig.add_subplot(profile_grid[0, index]),
            profile,
            "Observation Sigma",
            trim_largest,
        )

    _plot_node_belief_panels(fig, grid[2:4, :], diagnostics["belief_metrics"])
    belief_plotting.plot_chosen_path_uncertainty_panel(
        fig.add_subplot(grid[4, :]),
        diagnostics["path_metrics"],
    )
    fig.suptitle(title, fontsize=16, y=0.992)
    fig.savefig(output, dpi=180, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return output


def run_task(task: DiagnosticTask) -> Path:
    diagnostics = load_diagnostics(task)
    title = (
        f"{task.model_label} | {DATASET_LABELS.get(task.dataset, task.dataset)} "
        f"| best exploration fit"
    )
    return plot_diagnostics(
        diagnostics,
        task.output_path,
        title,
        trim_largest=task.trim_largest,
    )


def run_tasks(
    tasks: tuple[DiagnosticTask, ...],
    *,
    workers: int,
    skip_existing: bool,
) -> tuple[Path, ...]:
    pending = tuple(
        task
        for task in tasks
        if not (skip_existing and task.output_path.is_file())
    )
    print(
        f"Configured={len(tasks)} pending={len(pending)} workers={workers}",
        flush=True,
    )
    if not pending:
        return tuple(task.output_path for task in tasks)
    completed: list[Path] = []
    context = get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
        futures = {executor.submit(run_task, task): task for task in pending}
        for index, future in enumerate(as_completed(futures), start=1):
            task = futures[future]
            path = future.result()
            completed.append(path)
            print(
                f"[{index}/{len(pending)}] {task.model_key}/{task.dataset} -> {path}",
                flush=True,
            )
    missing = [task.output_path for task in tasks if not task.output_path.is_file()]
    if missing:
        raise RuntimeError(f"Diagnostic generation left {len(missing)} files missing.")
    return tuple(task.output_path for task in tasks)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="all")
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--fixation-node", type=int, default=3)
    parser.add_argument("--trim-largest", type=int, default=0)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--skip-existing", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.workers < 1:
        raise ValueError("--workers must be >= 1.")
    if args.fixation_node < 0 or args.fixation_node > 14:
        raise ValueError("--fixation-node must be in [0, 14].")
    if args.trim_largest < 0:
        raise ValueError("--trim-largest must be >= 0.")
    entries = parse_model_keys(args.models, registry.model_entries())
    datasets = analysis.parse_datasets(args.datasets)
    tasks = build_tasks(
        entries,
        datasets,
        output_root=args.output_root,
        fixation_node=args.fixation_node,
        trim_largest=args.trim_largest,
    )
    run_tasks(tasks, workers=args.workers, skip_existing=args.skip_existing)
    print(f"Wrote {len(tasks)} diagnostic figures under {args.output_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
