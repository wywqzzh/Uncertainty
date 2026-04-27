from __future__ import annotations

import argparse
import csv
import importlib.util
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any
import types

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if __name__ not in sys.modules:
    sys.modules[__name__] = types.ModuleType(__name__)
sys.modules[__name__].__dict__.update(globals())

from model.utils import expand_sigma_prior_model_specs, model_spec_suffix, normalize_model_spec


FIGS_DIR = PROJECT_ROOT / "scripts" / "figs"
SUBJECT_FIT_DIR = PROJECT_ROOT / "outputs" / "subject_fit"
BASELINE_COLOR = "#8a8f98"
EXPLORE_COLOR = "#1f77b4"
CHOICE_COLOR = "#ff7f0e"


@dataclass(frozen=True)
class CombinedTask:
    file_prefix: str
    optimizer: str
    output_dir: Path
    update_mode: str
    normalization: str
    biases: str
    sigma_prior_mode: str
    sigma_prior_value: float
    fixation_node: int
    title: str
    trim_largest: int
    output_path: Path


@dataclass(frozen=True)
class TaskResult:
    file_prefix: str
    update_mode: str
    normalization: str
    biases: str
    sigma_prior_mode: str
    sigma_prior_value: float
    output_path: Path
    elapsed_seconds: float
    status: str


def _print_task_start(prefix: str, **items: object) -> None:
    """并行合并诊断图时先打印上下文，避免多任务日志互相覆盖。"""
    details = " ".join(f"{key}={value}" for key, value in items.items())
    print(f"[{prefix}] start {details}", flush=True)


def _load_script_module(module_name: str, script_name: str):
    spec = importlib.util.spec_from_file_location(module_name, PROJECT_ROOT / "scripts" / script_name)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load script module {script_name}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


summary_script = _load_script_module("plot_model_summary_for_combined", "3.1.plot_model_summary.py")
obs_sigma_script = _load_script_module("plot_obs_sigma_for_combined", "3.2.plot_obs_sigma.py")
belief_script = _load_script_module("plot_belief_over_time_for_combined", "3.3.plot_belief_over_time.py")


def _normalize_pipeline_prefix(file_prefix: str) -> str:
    normalized = str(file_prefix).strip()
    for suffix in ("_clean", "_merged"):
        if normalized.endswith(suffix):
            normalized = normalized[: -len(suffix)]
    if not normalized:
        raise ValueError("file_prefix must not be empty.")
    return normalized


def _result_prefix(file_prefix: str, optimizer: str) -> str:
    return f"{_normalize_pipeline_prefix(file_prefix)}_{str(optimizer).lower()}"


def _parse_biases_text(biases_text: str) -> tuple[str, ...]:
    text = str(biases_text).strip().lower()
    if text in {"", "none"}:
        return ()
    tokens = [token.strip() for token in text.split(",") if token.strip()]
    dedup: list[str] = []
    for token in tokens:
        if token not in dedup:
            dedup.append(token)
    return tuple(dedup)


def _parse_csv_values(value: str, label: str) -> list[str]:
    values = [part.strip() for part in str(value).split(",") if part.strip()]
    if not values:
        raise ValueError(f"At least one {label} must be provided.")
    return values


def _parse_choice_values(value: str, valid_values: tuple[str, ...], label: str) -> list[str]:
    values = _parse_csv_values(value, label)
    invalid = [item for item in values if item not in valid_values]
    if invalid:
        raise ValueError(
            f"Invalid {label}: {','.join(invalid)}. Valid values are: {','.join(valid_values)}."
        )
    return values


def _parse_bias_specs(value: str) -> list[str]:
    specs = [part.strip() for part in str(value).split(";") if part.strip()]
    if not specs:
        raise ValueError("At least one bias specification must be provided.")
    return specs


def _result_dir(
    output_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
) -> Path:
    model_spec = normalize_model_spec(
        {
            "update_mode": update_mode,
            "normalization": normalization,
            "enabled_biases": _parse_biases_text(biases),
            "sigma_prior_mode": sigma_prior_mode,
            "sigma_prior_value": sigma_prior_value,
        }
    )
    return Path(output_dir) / model_spec_suffix(model_spec)


def _figure_dir(
    figs_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
) -> Path:
    return _result_dir(figs_dir, update_mode, normalization, biases, sigma_prior_mode, sigma_prior_value)


def default_max_workers(n_tasks: int) -> int:
    cpu_count = os.cpu_count() or 1
    return max(1, min(int(n_tasks), max(1, cpu_count // 2)))


def _data_path_from_prefix(file_prefix: str) -> Path:
    candidate = PROJECT_ROOT / "data" / f"{_normalize_pipeline_prefix(file_prefix)}_clean.joblib"
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find clean data file for prefix {file_prefix!r}: {candidate}")


def _belief_path_from_prefix(
    file_prefix: str,
    optimizer: str,
    output_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
) -> Path:
    candidate = _result_dir(output_dir, update_mode, normalization, biases, sigma_prior_mode, sigma_prior_value) / (
        f"{_result_prefix(file_prefix, optimizer)}_exploration_belief.joblib"
    )
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find exploration belief file: {candidate}")


def _exploration_params_path_from_prefix(
    file_prefix: str,
    optimizer: str,
    output_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
) -> Path:
    candidate = _result_dir(output_dir, update_mode, normalization, biases, sigma_prior_mode, sigma_prior_value) / (
        f"{_result_prefix(file_prefix, optimizer)}_exploration_params.joblib"
    )
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find exploration params file: {candidate}")


def _choice_params_path_from_prefix(
    file_prefix: str,
    optimizer: str,
    output_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
) -> Path:
    candidate = _result_dir(output_dir, update_mode, normalization, biases, sigma_prior_mode, sigma_prior_value) / (
        f"{_result_prefix(file_prefix, optimizer)}_choice_params.joblib"
    )
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find choice params file: {candidate}")


def load_combined_inputs(
    file_prefix: str,
    optimizer: str,
    output_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
    fixation_node: int = 3,
) -> dict[str, Any]:
    data_path = _data_path_from_prefix(file_prefix)
    belief_path = _belief_path_from_prefix(
        file_prefix,
        optimizer,
        output_dir,
        update_mode,
        normalization,
        biases,
        sigma_prior_mode,
        sigma_prior_value,
    )
    exploration_path = _exploration_params_path_from_prefix(
        file_prefix,
        optimizer,
        output_dir,
        update_mode,
        normalization,
        biases,
        sigma_prior_mode,
        sigma_prior_value,
    )
    choice_path = _choice_params_path_from_prefix(
        file_prefix,
        optimizer,
        output_dir,
        update_mode,
        normalization,
        biases,
        sigma_prior_mode,
        sigma_prior_value,
    )

    df = summary_script.load_trial_dataframe(data_path)
    belief_payload = summary_script.load_belief_payload(belief_path)
    exploration_payload = summary_script._load_params_payload(exploration_path, "exploration")
    choice_payload = summary_script._load_params_payload(choice_path, "choice")

    exploration_metrics = summary_script.compute_stepwise_top1_accuracy(belief_payload, df)
    choice_metrics = summary_script.compute_choice_accuracy_metrics(choice_payload, belief_payload, df)
    behavioral_params = summary_script.extract_behavioral_params(exploration_payload, choice_payload)
    belief_metrics = belief_script.compute_belief_over_time(
        belief_script.load_belief_payload(belief_path),
        params_payload=belief_script.load_params_payload(exploration_path),
    )
    obs_profiles = [
        obs_sigma_script.compute_obs_sigma_profile(
            payload=exploration_payload,
            fixation_node=fixation_node,
            stage=stage,
            l=1.0,
        )
        for stage in obs_sigma_script._stages_for_update_mode(update_mode)
    ]

    return {
        "data_path": data_path,
        "belief_path": belief_path,
        "exploration_path": exploration_path,
        "choice_path": choice_path,
        "exploration_metrics": exploration_metrics,
        "choice_metrics": choice_metrics,
        "behavioral_params": behavioral_params,
        "belief_metrics": belief_metrics,
        "obs_profiles": obs_profiles,
    }


def _plot_accuracy_panel(ax: plt.Axes, exploration_metrics: dict[str, Any]) -> None:
    step_index = np.asarray(exploration_metrics["step_index"], dtype=np.int64)
    accuracy = np.asarray(exploration_metrics["accuracy"], dtype=np.float64)
    counts = np.asarray(exploration_metrics.get("total_counts", []), dtype=np.int64)
    ax.plot(step_index, accuracy, color=EXPLORE_COLOR, marker="o", linewidth=2.0, label="Model")
    ax.axhline(
        float(exploration_metrics["random_accuracy"]),
        color=BASELINE_COLOR,
        linestyle="--",
        linewidth=1.2,
        label="Random",
    )
    if counts.shape == step_index.shape:
        ax_counts = ax.twinx()
        ax_counts.bar(step_index, counts, color=BASELINE_COLOR, alpha=0.18, width=0.55)
        ax_counts.set_ylabel("Trials", color=BASELINE_COLOR)
        ax_counts.tick_params(axis="y", colors=BASELINE_COLOR)
        ax_counts.spines["top"].set_visible(False)
    ax.set_title("Exploration Top-1 Accuracy")
    ax.set_xlabel("Fixation step")
    ax.set_ylabel("Accuracy")
    ax.text(
        0.03,
        0.88,
        f"Overall = {float(exploration_metrics['overall_accuracy']) * 100:.2f}%",
        transform=ax.transAxes,
        fontsize=9.5,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )
    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)


def _plot_choice_panel(ax: plt.Axes, choice_metrics: dict[str, Any]) -> None:
    random_choice = float(choice_metrics["random_accuracy"])
    choice_accuracy = float(choice_metrics["overall_accuracy"])
    bars = ax.bar(["Random", "Model"], [random_choice, choice_accuracy], color=[BASELINE_COLOR, CHOICE_COLOR], width=0.62)
    ax.set_title("Choice Accuracy")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, max(0.2, choice_accuracy * 1.25))
    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, value in zip(bars, [random_choice, choice_accuracy], strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.01,
            f"{value * 100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )


def _plot_params_panel(
    ax: plt.Axes,
    behavioral_params: dict[str, list[tuple[str, float]]],
    true_behavioral_params: dict[str, list[tuple[str, float]]] | None = None,
) -> None:
    ordered_params = summary_script._ordered_behavioral_params(behavioral_params)
    names = [summary_script._format_param_label(name) for name, _, _ in ordered_params]
    values = np.asarray([value for _, value, _ in ordered_params], dtype=np.float64)
    stages = [stage for _, _, stage in ordered_params]
    colors = [EXPLORE_COLOR if stage == "exploration" else CHOICE_COLOR for stage in stages]
    y_pos = np.arange(len(names), dtype=np.int64)
    true_lookup: dict[str, float] = {}
    if true_behavioral_params is not None:
        true_lookup = {
            name: value
            for name, value, _ in summary_script._ordered_behavioral_params(true_behavioral_params)
        }
    ax.axvline(0.0, color=BASELINE_COLOR, linestyle="--", linewidth=1.1)
    true_values: list[float] = []
    for y_value, (param_name, x_value, _stage), color in zip(y_pos, ordered_params, colors, strict=True):
        ax.hlines(y_value, 0.0, x_value, color=color, linewidth=2.0)
        ax.scatter(x_value, y_value, color=color, s=42, zorder=3)
        if param_name in true_lookup:
            true_value = float(true_lookup[param_name])
            true_values.append(true_value)
            ax.scatter(
                true_value,
                y_value,
                marker="*",
                s=135,
                color="#111111",
                edgecolor="white",
                linewidth=0.7,
                zorder=4,
            )
    x_min = float(np.min(values)) if values.size else 0.0
    x_max = float(np.max(values)) if values.size else 0.0
    if true_values:
        true_array = np.asarray(true_values, dtype=np.float64)
        x_min = min(x_min, float(np.min(true_array)))
        x_max = max(x_max, float(np.max(true_array)))
    x_span = max(x_max - x_min, 1.0)
    ax.set_xlim(x_min - 0.25 * x_span - 0.2, x_max + 0.18 * x_span + 0.2)
    ax.set_yticks(y_pos, labels=names)
    ax.invert_yaxis()
    ax.set_title("Policy Parameters")
    ax.set_xlabel("Value")
    ax.grid(axis="x", linestyle="--", linewidth=0.7, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.scatter([], [], color=EXPLORE_COLOR, label="Exploration")
    ax.scatter([], [], color=CHOICE_COLOR, label="Choice")
    if true_values:
        ax.scatter([], [], marker="*", s=100, color="#111111", label="True")
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)


def _plot_belief_panels(fig: plt.Figure, spec, metrics: dict[str, Any]) -> None:
    subgrid = spec.subgridspec(2, 3, wspace=0.24, hspace=0.34)
    time_index = np.asarray(metrics["time_index"], dtype=np.int64)
    mean_mu_diff = np.asarray(metrics["mean_mu_diff"], dtype=np.float64)
    sem_mu_diff = np.asarray(metrics["sem_mu_diff"], dtype=np.float64)
    mean_sigma = np.asarray(metrics["mean_sigma"], dtype=np.float64)
    sem_sigma = np.asarray(metrics["sem_sigma"], dtype=np.float64)
    errorevery = max(1, int(np.ceil(len(time_index) / 10.0)))
    for col_idx, ((layer_name, node_ids), colors) in enumerate(
        zip(belief_script._LAYER_GROUPS, belief_script._LAYER_COLORS, strict=True)
    ):
        ax_mu = fig.add_subplot(subgrid[0, col_idx])
        belief_script._plot_layer_panel(
            ax_mu,
            time_index,
            mean_mu_diff,
            sem_mu_diff,
            node_ids,
            colors,
            ylabel=r"$\mu_t - \mu_{final}$",
            title=f"{layer_name}: value diff",
            errorevery=errorevery,
            show_xlabel=False,
        )
        ax_sigma = fig.add_subplot(subgrid[1, col_idx])
        belief_script._plot_layer_panel(
            ax_sigma,
            time_index,
            mean_sigma,
            sem_sigma,
            node_ids,
            colors,
            ylabel="Uncertainty (sigma)",
            title=f"{layer_name}: uncertainty",
            errorevery=errorevery,
            show_xlabel=True,
        )


def plot_combined_diagnostics(
    diagnostics: dict[str, Any],
    output_path: str | Path,
    title: str,
    trim_largest: int = 9,
) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(22.0, 19.0), constrained_layout=False)
    gs = fig.add_gridspec(
        4,
        6,
        height_ratios=[1.15, 1.05, 1.25, 1.25],
        hspace=0.55,
        wspace=0.55,
    )

    _plot_accuracy_panel(fig.add_subplot(gs[0, 0:2]), diagnostics["exploration_metrics"])
    _plot_choice_panel(fig.add_subplot(gs[0, 2]), diagnostics["choice_metrics"])
    _plot_params_panel(
        fig.add_subplot(gs[0, 3:6]),
        diagnostics["behavioral_params"],
        diagnostics.get("true_behavioral_params"),
    )

    obs_profiles = diagnostics["obs_profiles"]
    obs_grid = gs[1, :].subgridspec(1, len(obs_profiles), wspace=0.28)
    for idx, profile in enumerate(obs_profiles):
        ax = fig.add_subplot(obs_grid[0, idx])
        obs_sigma_script._plot_obs_sigma_profile_on_axis(ax, profile, "Observation Sigma", trim_largest)

    _plot_belief_panels(fig, gs[2:4, :], diagnostics["belief_metrics"])

    fig.suptitle(title, fontsize=16, y=0.985)
    fig.savefig(output, dpi=180, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return output


def _output_path_for_task(
    figs_dir: str | Path,
    file_prefix: str,
    optimizer: str,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
) -> Path:
    return _figure_dir(figs_dir, update_mode, normalization, biases, sigma_prior_mode, sigma_prior_value) / (
        f"{file_prefix}_{str(optimizer).lower()}_combined_diagnostics.png"
    )


def run_single_combined_task(
    file_prefix: str,
    optimizer: str,
    output_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
    fixation_node: int,
    title: str,
    trim_largest: int,
    output_path: str | Path,
) -> Path:
    diagnostics = load_combined_inputs(
        file_prefix,
        optimizer,
        output_dir,
        update_mode,
        normalization,
        biases,
        sigma_prior_mode,
        sigma_prior_value,
        fixation_node=fixation_node,
    )
    return plot_combined_diagnostics(
        diagnostics,
        output_path,
        title,
        trim_largest=trim_largest,
    )


def expand_tasks(
    file_prefixes: list[str],
    optimizer: str,
    output_dir: str | Path,
    update_modes: list[str],
    normalizations: list[str],
    bias_specs: list[str],
    sigma_prior_mode: str,
    sigma_prior_value: float | None,
    fixation_node: int,
    title: str,
    trim_largest: int,
    figs_dir: str | Path = FIGS_DIR,
) -> list[CombinedTask]:
    # 组合图是三类面板的合成，因此任务划分跟基础图保持一致。
    tasks: list[CombinedTask] = []
    for file_prefix in file_prefixes:
        for update_mode in update_modes:
            for normalization in normalizations:
                for biases in bias_specs:
                    base_spec = {
                        "update_mode": update_mode,
                        "normalization": normalization,
                        "enabled_biases": _parse_biases_text(biases),
                    }
                    for sigma_spec in expand_sigma_prior_model_specs(
                        base_spec,
                        sigma_prior_mode=sigma_prior_mode,
                        sigma_prior_value=sigma_prior_value,
                    ):
                        sigma_mode = str(sigma_spec["sigma_prior_mode"])
                        sigma_value = float(sigma_spec["sigma_prior_value"])
                        tasks.append(
                            CombinedTask(
                                file_prefix=file_prefix,
                                optimizer=optimizer,
                                output_dir=Path(output_dir),
                                update_mode=update_mode,
                                normalization=normalization,
                                biases=biases,
                                sigma_prior_mode=sigma_mode,
                                sigma_prior_value=sigma_value,
                                fixation_node=int(fixation_node),
                                title=title,
                                trim_largest=int(trim_largest),
                                output_path=_output_path_for_task(
                                    figs_dir,
                                    file_prefix,
                                    optimizer,
                                    update_mode,
                                    normalization,
                                    biases,
                                    sigma_mode,
                                    sigma_value,
                                ),
                            )
                        )
    return tasks


def task_output_exists(task: CombinedTask) -> bool:
    return task.output_path.exists()


def run_task(task: CombinedTask) -> TaskResult:
    start = time.perf_counter()
    _print_task_start(
        "plot-combined",
        file_prefix=task.file_prefix,
        update_mode=task.update_mode,
        normalization=task.normalization,
        biases=task.biases,
        sigma_prior_mode=task.sigma_prior_mode,
        sigma_prior_value=task.sigma_prior_value,
        output=task.output_path,
    )
    run_single_combined_task(
        file_prefix=task.file_prefix,
        optimizer=task.optimizer,
        output_dir=task.output_dir,
        update_mode=task.update_mode,
        normalization=task.normalization,
        biases=task.biases,
        sigma_prior_mode=task.sigma_prior_mode,
        sigma_prior_value=task.sigma_prior_value,
        fixation_node=task.fixation_node,
        title=task.title,
        trim_largest=task.trim_largest,
        output_path=task.output_path,
    )
    return TaskResult(
        file_prefix=task.file_prefix,
        update_mode=task.update_mode,
        normalization=task.normalization,
        biases=task.biases,
        sigma_prior_mode=task.sigma_prior_mode,
        sigma_prior_value=task.sigma_prior_value,
        output_path=task.output_path,
        elapsed_seconds=float(time.perf_counter() - start),
        status="ok",
    )


def write_summary(results: list[TaskResult], summary_path: str | Path) -> Path:
    path = Path(summary_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "file_prefix",
                "update_mode",
                "normalization",
                "biases",
                "sigma_prior_mode",
                "sigma_prior_value",
                "status",
                "elapsed_seconds",
                "output_path",
            ],
        )
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "file_prefix": result.file_prefix,
                    "update_mode": result.update_mode,
                    "normalization": result.normalization,
                    "biases": result.biases,
                    "sigma_prior_mode": result.sigma_prior_mode,
                    "sigma_prior_value": f"{result.sigma_prior_value:.6f}",
                    "status": result.status,
                    "elapsed_seconds": f"{result.elapsed_seconds:.6f}",
                    "output_path": str(result.output_path),
                }
            )
    return path


def run_grid(
    tasks: list[CombinedTask],
    max_workers: int | None,
    dry_run: bool,
    skip_existing: bool,
    summary_path: str | Path,
) -> int:
    results: list[TaskResult] = []
    runnable: list[CombinedTask] = []
    for task in tasks:
        if skip_existing and task_output_exists(task):
            results.append(
                TaskResult(
                    task.file_prefix,
                    task.update_mode,
                    task.normalization,
                    task.biases,
                    task.sigma_prior_mode,
                    task.sigma_prior_value,
                    task.output_path,
                    0.0,
                    "skipped",
                )
            )
            continue
        if dry_run:
            print(task.output_path)
            results.append(
                TaskResult(
                    task.file_prefix,
                    task.update_mode,
                    task.normalization,
                    task.biases,
                    task.sigma_prior_mode,
                    task.sigma_prior_value,
                    task.output_path,
                    0.0,
                    "dry_run",
                )
            )
            continue
        runnable.append(task)
    if runnable:
        workers = int(max_workers) if max_workers is not None else default_max_workers(len(runnable))
        workers = max(1, min(workers, len(runnable)))
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(run_task, task): task for task in runnable}
            for future in as_completed(futures):
                results.append(future.result())
    results.sort(
        key=lambda item: (
            item.file_prefix,
            item.update_mode,
            item.normalization,
            item.biases,
            item.sigma_prior_mode,
            item.sigma_prior_value,
        )
    )
    write_summary(results, summary_path)
    return 0


def _build_parser() -> argparse.ArgumentParser:
    # 批量输入多个前缀和多个 model spec 时，组合图会按 task 独立输出。
    parser = argparse.ArgumentParser(
        description="Plot a combined model diagnostics figure from summary, obs-sigma, and belief-over-time panels."
    )
    parser.add_argument(
        "--file-prefix",
        "--file-prefixes",
        dest="file_prefixes",
        type=str,
        default="Yaya_mask,eyeMovement_Yaya_20sessions,Xixi",
        help="Comma-separated file prefixes.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Where to save the PNG figure. Only valid when exactly one plot is requested.",
    )
    parser.add_argument("--optimizer", type=str, default="de_lbfgsb")
    parser.add_argument(
        "--fixation-node",
        type=int,
        default=3,
        help="Current fixation node for obs-sigma panels. Use 0 for O, or 1..14 for task nodes.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SUBJECT_FIT_DIR,
        help="Root directory that contains per-model result subdirectories.",
    )
    parser.add_argument(
        "--update-mode",
        "--update-modes",
        dest="update_modes",
        default="single,init_sigma,separate",
        help="Comma-separated update modes.",
    )
    parser.add_argument(
        "--normalization",
        "--normalizations",
        dest="normalizations",
        default="raw,global_scaling,stepwise_zscore",
        help="Comma-separated normalization modes.",
    )
    parser.add_argument(
        "--biases",
        type=str,
        default="side,switch,class",
        help="Bias spec. Use ';' to run multiple specs, e.g. 'side,switch,class;side;none'.",
    )
    parser.add_argument(
        "--sigma-prior-mode",
        type=str,
        default="both",
        help="Exploration sigma_prior handling: learn, fixed, or both.",
    )
    parser.add_argument(
        "--sigma-prior",
        type=float,
        default=10,
        help="Fixed sigma_prior value used when --sigma-prior-mode includes fixed.",
    )
    parser.add_argument("--title", type=str, default="Combined Model Diagnostics")
    parser.add_argument(
        "--trim-largest",
        type=int,
        default=7,
        help="Hide the largest N unique distance values in obs-sigma panels.",
    )
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--summary-path", type=Path, default=None)
    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    try:
        file_prefixes = [_normalize_pipeline_prefix(item) for item in _parse_csv_values(args.file_prefixes, "file_prefix")]
        update_modes = _parse_choice_values(
            args.update_modes,
            ("single", "init_sigma", "separate"),
            "update_mode",
        )
        normalizations = _parse_choice_values(
            args.normalizations,
            ("raw", "global_scaling", "stepwise_zscore"),
            "normalization",
        )
        bias_specs = _parse_bias_specs(args.biases)
        sigma_prior_mode = str(args.sigma_prior_mode).lower()
        if sigma_prior_mode not in {"learn", "fixed", "both"}:
            raise ValueError(
                "sigma_prior_mode must be one of ['learn', 'fixed', 'both'], "
                f"got {sigma_prior_mode!r}."
            )
        sigma_prior_value = None if args.sigma_prior is None else float(args.sigma_prior)
        if sigma_prior_mode in {"fixed", "both"} and sigma_prior_value is None:
            raise ValueError("--sigma-prior is required when sigma_prior_mode is fixed or both.")
    except ValueError as exc:
        parser.error(str(exc))

    sigma_task_count = 2 if sigma_prior_mode == "both" else 1
    n_tasks = len(file_prefixes) * len(update_modes) * len(normalizations) * len(bias_specs) * sigma_task_count
    if args.output_path is not None and n_tasks != 1:
        parser.error("--output-path can only be used when exactly one plot is requested.")
    tasks = expand_tasks(
        file_prefixes=file_prefixes,
        optimizer=args.optimizer,
        output_dir=args.output_dir,
        update_modes=update_modes,
        normalizations=normalizations,
        bias_specs=bias_specs,
        sigma_prior_mode=sigma_prior_mode,
        sigma_prior_value=sigma_prior_value,
        fixation_node=args.fixation_node,
        title=args.title,
        trim_largest=args.trim_largest,
    )
    if n_tasks == 1 and not args.dry_run:
        task = tasks[0]
        output_path = args.output_path if args.output_path is not None else task.output_path
        saved_path = run_single_combined_task(
            file_prefix=task.file_prefix,
            optimizer=task.optimizer,
            output_dir=task.output_dir,
            update_mode=task.update_mode,
            normalization=task.normalization,
            biases=task.biases,
            sigma_prior_mode=task.sigma_prior_mode,
            sigma_prior_value=task.sigma_prior_value,
            fixation_node=task.fixation_node,
            title=f"{args.title}: {task.file_prefix} | {task.update_mode}, {task.normalization}, biases={task.biases}",
            trim_largest=task.trim_largest,
            output_path=output_path,
        )
        print(f"Saved figure: {saved_path}")
        return 0
    return run_grid(
        tasks=tasks,
        max_workers=args.max_workers,
        dry_run=bool(args.dry_run),
        skip_existing=bool(args.skip_existing),
        summary_path=args.summary_path or FIGS_DIR / "combined_diagnostics_parallel_summary.csv",
    )


if __name__ == "__main__":
    raise SystemExit(main())
