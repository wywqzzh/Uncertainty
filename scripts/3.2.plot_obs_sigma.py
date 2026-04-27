from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any
import types

import joblib
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if __name__ not in sys.modules:
    sys.modules[__name__] = types.ModuleType(__name__)
sys.modules[__name__].__dict__.update(globals())

from model.core import obs_noise_sq
from model.geometry import build_geometry
from model.utils import expand_sigma_prior_model_specs, model_spec_suffix, normalize_model_spec

FIGS_DIR = PROJECT_ROOT / "scripts" / "figs"
SUBJECT_FIT_DIR = PROJECT_ROOT / "outputs" / "subject_fit"
FIX_COLOR = "#d62728"


@dataclass(frozen=True)
class ObsSigmaTask:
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
    """并行任务开始时输出当前组合，方便追踪每张子图的生成进度。"""
    details = " ".join(f"{key}={value}" for key, value in items.items())
    print(f"[{prefix}] start {details}", flush=True)


def _normalize_pipeline_prefix(file_prefix: str) -> str:
    normalized = file_prefix
    for suffix in ("_clean", "_merged"):
        if normalized.endswith(suffix):
            normalized = normalized[: -len(suffix)]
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


def _params_path_from_prefix(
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
    raise FileNotFoundError(f"Could not find exploration result file: {candidate}")


def load_exploration_result(params_path: str | Path) -> dict[str, Any]:
    path = Path(params_path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find exploration result file: {path}")
    payload = joblib.load(path)
    if not isinstance(payload, dict):
        raise TypeError(
            f"Exploration result file must contain a dict, got {type(payload).__name__}."
        )
    if "params" not in payload:
        raise ValueError("Exploration result payload must contain 'params'.")
    params = payload["params"]
    if not isinstance(params, dict):
        raise TypeError("payload['params'] must be a dict.")
    return payload


def _model_spec_from_payload(payload: dict[str, Any]) -> dict[str, Any] | None:
    metadata = payload.get("metadata", {})
    if not isinstance(metadata, dict) or "model_spec" not in metadata:
        return None
    return normalize_model_spec(metadata["model_spec"])


def compute_obs_sigma_profile(
    payload: dict[str, Any],
    fixation_node: int,
    stage: str,
    l: float = 1.0,
) -> dict[str, Any]:
    if stage not in {"init", "explore"}:
        raise ValueError(f"stage must be 'init' or 'explore', got {stage!r}.")
    if fixation_node < 0 or fixation_node > 14:
        raise ValueError(f"fixation_node must be in [0, 14], got {fixation_node}.")

    params = payload["params"]
    if "sigma_min" in params and "alpha_obs" in params:
        sigma_min_key = "sigma_min"
        alpha_key = "alpha_obs"
    elif stage == "init" and "sigma_min_init" in params and "alpha_obs" in params:
        sigma_min_key = "sigma_min_init"
        alpha_key = "alpha_obs"
    elif stage == "explore" and "sigma_min_explore" in params and "alpha_obs" in params:
        sigma_min_key = "sigma_min_explore"
        alpha_key = "alpha_obs"
    else:
        sigma_min_key = f"sigma_min_{stage}"
        alpha_key = f"alpha_obs_{stage}"
    if sigma_min_key not in params or alpha_key not in params:
        raise KeyError(f"params must contain {sigma_min_key!r} and {alpha_key!r}.")

    sigma_min = float(params[sigma_min_key])
    alpha_obs = float(params[alpha_key])
    sigma_prior = float(params["sigma_prior"]) if "sigma_prior" in params else None
    geom = build_geometry(l=l)

    noise_sq = obs_noise_sq(
        fixation_node=fixation_node,
        dist_matrix=geom["dist_matrix"],
        sigma_min=sigma_min,
        alpha_obs=alpha_obs,
    )
    obs_sigma = np.sqrt(noise_sq, dtype=np.float64)
    distances = np.asarray(geom["dist_matrix"][fixation_node, 1:15], dtype=np.float64)
    node_ids = np.arange(1, 15, dtype=np.int64)
    coords = np.asarray(geom["node_coords"], dtype=np.float64)

    return {
        "params": params,
        "stage": stage,
        "fixation_node": int(fixation_node),
        "sigma_min": sigma_min,
        "alpha_obs": alpha_obs,
        "sigma_prior": sigma_prior,
        "node_ids": node_ids,
        "coords": coords,
        "distances": distances,
        "obs_sigma": obs_sigma,
        "all_coords": np.asarray(geom["all_coords"], dtype=np.float64),
    }


def plot_obs_sigma_profile(
    profile: dict[str, Any],
    output_path: str | Path,
    title: str,
    trim_largest: int = 3,
) -> Path:
    return plot_obs_sigma_profiles([profile], output_path, title, trim_largest=trim_largest)


def _plot_obs_sigma_profile_on_axis(
    ax: plt.Axes,
    profile: dict[str, Any],
    title: str,
    trim_largest: int,
) -> None:
    fixation_node = int(profile["fixation_node"])
    distances = np.asarray(profile["distances"], dtype=np.float64)
    sigma_min = float(profile["sigma_min"])
    alpha_obs = float(profile["alpha_obs"])
    sigma_prior = profile.get("sigma_prior")
    stage = str(profile["stage"])

    unique_distances = np.unique(np.round(distances, decimals=12))
    if trim_largest > 0 and unique_distances.size > trim_largest:
        unique_distances = unique_distances[: unique_distances.size - trim_largest]
    sigma_values = sigma_min * np.exp(
        0.5 * alpha_obs * np.square(unique_distances, dtype=np.float64)
    )
    true_profile = profile.get("true_profile")

    ax.plot(
        unique_distances,
        sigma_values,
        color="#1f77b4",
        linewidth=2.2,
        marker="o",
        markersize=5.5,
    )
    if true_profile is not None:
        true_sigma_min = float(true_profile["sigma_min"])
        true_alpha_obs = float(true_profile["alpha_obs"])
        ax.text(
            0.03,
            0.83 if stage == "init" else 0.97,
            rf"true: $\sigma_{{min}}={true_sigma_min:.3f}$, $\alpha={true_alpha_obs:.3f}$",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#999999", alpha=0.92),
        )

    ax.set_xlabel("Euclidean distance from current fixation")
    ax.set_ylabel(r"$\sigma_{obs}$")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="both", linestyle="--", linewidth=0.8, alpha=0.3)

    fixation_label = "O" if fixation_node == 0 else str(fixation_node)
    ax.set_title(
        f"{title} ({stage}, fix={fixation_label})\n"
        + rf"$\sigma_{{min}}={sigma_min:.3f}$, $\alpha={alpha_obs:.3f}$",
        fontsize=12.5,
    )
    ax.set_xticks(unique_distances)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.tick_params(axis="x", labelsize=8.5, pad=4)
    ax.set_xlim(left=max(0.0, float(unique_distances.min()) - 0.05), right=float(unique_distances.max()) + 0.05)

    if stage == "init":
        if sigma_prior is None:
            raise KeyError("init stage profile must contain 'sigma_prior'.")
        ax.text(
            0.03,
            0.97,
            rf"exploration parameter: $\sigma_{{prior}}={float(sigma_prior):.3f}$",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10.5,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#999999", alpha=0.92),
        )

def plot_obs_sigma_profiles(
    profiles: list[dict[str, Any]],
    output_path: str | Path,
    title: str,
    trim_largest: int = 3,
) -> Path:
    if not profiles:
        raise ValueError("profiles must be non-empty.")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    n_profiles = len(profiles)
    fig, axes = plt.subplots(
        1,
        n_profiles,
        figsize=(7.6 * n_profiles, 5.2),
        constrained_layout=True,
        squeeze=False,
    )
    for ax, profile in zip(axes[0], profiles, strict=True):
        _plot_obs_sigma_profile_on_axis(ax, profile, title, trim_largest)

    if n_profiles > 1:
        fig.suptitle(title, fontsize=14)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def _stages_for_update_mode(update_mode: str) -> tuple[str, ...]:
    if update_mode == "single":
        return ("explore",)
    if update_mode in {"init_sigma", "separate"}:
        return ("init", "explore")
    raise ValueError(f"Unknown update_mode {update_mode!r}.")


def _output_path_for_task(
    figs_dir: str | Path,
    file_prefix: str,
    optimizer: str,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
    fixation_node: int,
) -> Path:
    fixation_label = "O" if fixation_node == 0 else str(fixation_node)
    return _figure_dir(figs_dir, update_mode, normalization, biases, sigma_prior_mode, sigma_prior_value) / (
        f"{file_prefix}_{str(optimizer).lower()}_obs_sigma_fix{fixation_label}.png"
    )


def run_single_obs_sigma_task(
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
    params_path = _params_path_from_prefix(
        file_prefix,
        optimizer,
        output_dir,
        update_mode,
        normalization,
        biases,
        sigma_prior_mode,
        sigma_prior_value,
    )
    payload = load_exploration_result(params_path)
    payload_model_spec = _model_spec_from_payload(payload)
    effective_update_mode = update_mode
    if payload_model_spec is not None:
        effective_update_mode = str(payload_model_spec["update_mode"])
    profiles = [
        compute_obs_sigma_profile(
            payload=payload,
            fixation_node=fixation_node,
            stage=stage,
            l=1.0,
        )
        for stage in _stages_for_update_mode(effective_update_mode)
    ]
    return plot_obs_sigma_profiles(
        profiles,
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
) -> list[ObsSigmaTask]:
    # 每个 task 对应一张 obs_sigma 图，按数据前缀和 model spec 展开。
    tasks: list[ObsSigmaTask] = []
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
                            ObsSigmaTask(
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
                                    fixation_node,
                                ),
                            )
                        )
    return tasks


def task_output_exists(task: ObsSigmaTask) -> bool:
    return task.output_path.exists()


def run_task(task: ObsSigmaTask) -> TaskResult:
    start = time.perf_counter()
    _print_task_start(
        "plot-obs-sigma",
        file_prefix=task.file_prefix,
        update_mode=task.update_mode,
        normalization=task.normalization,
        biases=task.biases,
        sigma_prior_mode=task.sigma_prior_mode,
        sigma_prior_value=task.sigma_prior_value,
        fixation_node=task.fixation_node,
        output=task.output_path,
    )
    run_single_obs_sigma_task(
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
    tasks: list[ObsSigmaTask],
    max_workers: int | None,
    dry_run: bool,
    skip_existing: bool,
    summary_path: str | Path,
) -> int:
    results: list[TaskResult] = []
    runnable: list[ObsSigmaTask] = []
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
    # 允许一次输入多个前缀和多个 model spec，输出文件按 task 单独保存。
    parser = argparse.ArgumentParser(
        description="Plot observation sigma as a function of fixation position and distance."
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
        "--fixation-node",
        type=int,
        default=3,
        help="Current fixation node in geometry index space. Use 0 for the center point O, or 1..14 for task nodes.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Where to save the PNG figure. Defaults to scripts/figs/<model_spec>/<prefix>_obs_sigma_fix<node>.png.",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default="de_lbfgsb",
        help="Optimizer suffix used to resolve fitted result files.",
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
        default="learn",
        help="Exploration sigma_prior handling: learn, fixed, or both.",
    )
    parser.add_argument(
        "--sigma-prior",
        type=float,
        default=None,
        help="Fixed sigma_prior value used when --sigma-prior-mode includes fixed.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Observation Sigma Profile",
        help="Figure title.",
    )
    parser.add_argument(
        "--trim-largest",
        type=int,
        default=9,
        help="Hide the largest N unique distance values on the x-axis. Defaults to 3.",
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
        saved_path = run_single_obs_sigma_task(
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
            output_path=output_path,
        )
        print(f"Saved figure: {saved_path}")
        return 0
    return run_grid(
        tasks=tasks,
        max_workers=args.max_workers,
        dry_run=bool(args.dry_run),
        skip_existing=bool(args.skip_existing),
        summary_path=args.summary_path or FIGS_DIR / "obs_sigma_parallel_summary.csv",
    )


if __name__ == "__main__":
    raise SystemExit(main())
