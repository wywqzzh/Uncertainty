#!/usr/bin/env python
"""Plot lightweight diagnostics for simulation-recovery fits."""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.simulation import fit_recovery  # noqa: E402
from uncertainty.outputs import (  # noqa: E402
    exploration_belief_payload,
    exploration_params_payload,
    fit_result_path,
    load_fit_result,
)
from uncertainty.paths import (  # noqa: E402
    SIMULATION_FIGURES_DIR,
    SIMULATION_FIT_OUTPUT_DIR,
    SIMULATION_OUTPUT_DIR,
)
from uncertainty.plotting.descriptive_summary import compute_stepwise_top1_accuracy  # noqa: E402


DEFAULT_DATASETS = fit_recovery.DEFAULT_DATASETS


@dataclass(frozen=True)
class RecoveryPlotTask:
    dataset: str
    simulation_path: Path
    fit_output_dir: Path
    optimizer: str
    fit_model_spec: dict[str, Any]
    fit_seed: int
    output_path: Path


@dataclass(frozen=True)
class TaskResult:
    dataset: str
    output_path: Path
    status: str
    elapsed_seconds: float


def _load_simulation_metadata(simulation_path: str | Path) -> dict[str, Any]:
    return fit_recovery.load_simulation_metadata(simulation_path)


def _base_dataset_token(simulation_path: str | Path) -> str:
    name = Path(simulation_path).name
    if "__sim-" in name:
        return name.split("__sim-", 1)[0]
    return Path(simulation_path).stem


def discover_simulation_joblib_paths(datasets: list[str], simulation_data_dir: str | Path) -> list[Path]:
    return fit_recovery.discover_simulation_joblib_paths(datasets, simulation_data_dir)


def _fit_result_path(
    simulation_path: str | Path,
    fit_output_dir: str | Path,
    optimizer: str,
    fit_model_spec: dict[str, Any],
    fit_seed: int,
) -> Path:
    return fit_result_path(fit_output_dir, simulation_path, optimizer, fit_model_spec, fit_seed)


def load_recovery_inputs(task: RecoveryPlotTask) -> dict[str, Any]:
    metadata = _load_simulation_metadata(task.simulation_path)
    fit_path = _fit_result_path(
        task.simulation_path,
        task.fit_output_dir,
        task.optimizer,
        task.fit_model_spec,
        task.fit_seed,
    )
    result = load_fit_result(fit_path, require_complete=False)
    df = joblib.load(task.simulation_path)
    belief_payload = exploration_belief_payload(result)
    return {
        "metadata": metadata,
        "fit_path": fit_path,
        "fit_params": exploration_params_payload(result),
        "belief_payload": belief_payload,
        "accuracy": compute_stepwise_top1_accuracy(belief_payload, df),
    }


def _scalar_param_dict(params: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in params.items():
        if np.isscalar(value):
            numeric = float(value)
            if np.isfinite(numeric):
                out[key] = numeric
    return out


def plot_parameter_recovery(inputs: dict[str, Any], output_path: str | Path) -> Path:
    true_params = _scalar_param_dict(inputs["metadata"].get("explore_params", {}))
    fitted_params = _scalar_param_dict(inputs["fit_params"]["params"])
    common = [
        key
        for key in sorted(set(true_params).intersection(fitted_params))
        if key not in {"mu_prior", "sigma_prior"}
    ]
    if not common:
        raise ValueError("No common scalar exploration parameters found for recovery plot.")

    true_values = np.asarray([true_params[key] for key in common], dtype=np.float64)
    fit_values = np.asarray([fitted_params[key] for key in common], dtype=np.float64)
    errors = fit_values - true_values
    accuracy = inputs["accuracy"]

    fig, axes = plt.subplots(1, 2, figsize=(12, max(4, 0.35 * len(common))))
    ax = axes[0]
    ax.scatter(true_values, fit_values, s=35, color="#2f6f9f")
    low = float(min(true_values.min(), fit_values.min()))
    high = float(max(true_values.max(), fit_values.max()))
    pad = 0.05 * max(high - low, 1.0)
    ax.plot([low - pad, high + pad], [low - pad, high + pad], color="#666666", linewidth=1)
    ax.set_xlabel("true parameter")
    ax.set_ylabel("fitted parameter")
    ax.set_title(f"Parameter recovery, accuracy={accuracy['overall_accuracy']:.3f}")
    for x, y, label in zip(true_values, fit_values, common, strict=True):
        ax.annotate(label, (x, y), fontsize=8, xytext=(3, 3), textcoords="offset points")

    ax = axes[1]
    y = np.arange(len(common))
    ax.axvline(0.0, color="#666666", linewidth=1)
    ax.barh(y, errors, color="#b4574f")
    ax.set_yticks(y, common)
    ax.set_xlabel("fitted - true")
    ax.set_title(f"NLL={-float(inputs['fit_params']['ll']):.1f}")
    fig.tight_layout()

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def _output_path_for_task(figs_dir: str | Path, simulation_path: str | Path, optimizer: str, fit_seed: int) -> Path:
    dataset = _base_dataset_token(simulation_path)
    stem = Path(simulation_path).stem.removesuffix("__sim_clean")
    return Path(figs_dir) / f"{dataset}_{stem}_{optimizer}_seed-{int(fit_seed)}_recovery.png"


def expand_tasks(
    *,
    datasets: list[str],
    simulation_data_dir: str | Path,
    fit_output_dir: str | Path,
    figs_dir: str | Path,
    optimizer: str,
    fit_seed: int,
) -> list[RecoveryPlotTask]:
    tasks: list[RecoveryPlotTask] = []
    for simulation_path in discover_simulation_joblib_paths(datasets, simulation_data_dir):
        metadata = _load_simulation_metadata(simulation_path)
        fit_spec = metadata["model_spec"]
        tasks.append(
            RecoveryPlotTask(
                dataset=str(metadata.get("dataset", _base_dataset_token(simulation_path))),
                simulation_path=simulation_path,
                fit_output_dir=Path(fit_output_dir),
                optimizer=str(optimizer),
                fit_model_spec=fit_spec,
                fit_seed=int(fit_seed),
                output_path=_output_path_for_task(figs_dir, simulation_path, optimizer, fit_seed),
            )
        )
    return tasks


def run_task(task: RecoveryPlotTask, *, skip_existing: bool = False) -> TaskResult:
    start = time.perf_counter()
    if skip_existing and task.output_path.exists():
        return TaskResult(task.dataset, task.output_path, "skipped", 0.0)
    inputs = load_recovery_inputs(task)
    plot_parameter_recovery(inputs, task.output_path)
    return TaskResult(task.dataset, task.output_path, "ok", time.perf_counter() - start)


def run_grid(tasks: list[RecoveryPlotTask], *, max_workers: int | None, dry_run: bool, skip_existing: bool) -> list[TaskResult]:
    if dry_run:
        for task in tasks:
            print(task.output_path)
        return [TaskResult(task.dataset, task.output_path, "dry_run", 0.0) for task in tasks]
    if not tasks:
        return []
    workers = max(1, min(int(max_workers or (os.cpu_count() or 1)), len(tasks)))
    if workers == 1:
        return [run_task(task, skip_existing=skip_existing) for task in tasks]
    results: list[TaskResult] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        future_map = {
            pool.submit(run_task, task, skip_existing=skip_existing): task
            for task in tasks
        }
        for future in as_completed(future_map):
            results.append(future.result())
    return results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot simulation-recovery diagnostics.")
    parser.add_argument("--datasets", default=DEFAULT_DATASETS)
    parser.add_argument("--simulation-data-dir", type=Path, default=SIMULATION_OUTPUT_DIR)
    parser.add_argument("--fit-output-dir", type=Path, default=SIMULATION_FIT_OUTPUT_DIR)
    parser.add_argument("--figs-dir", type=Path, default=SIMULATION_FIGURES_DIR)
    parser.add_argument("--optimizer", default="de_lbfgsb")
    parser.add_argument("--fit-seed", type=int, default=0)
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    try:
        tasks = expand_tasks(
            datasets=fit_recovery.parse_datasets(args.datasets),
            simulation_data_dir=args.simulation_data_dir,
            fit_output_dir=args.fit_output_dir,
            figs_dir=args.figs_dir,
            optimizer=args.optimizer,
            fit_seed=args.fit_seed,
        )
    except (ValueError, FileNotFoundError, TypeError) as exc:
        parser.error(str(exc))
    results = run_grid(
        tasks,
        max_workers=args.max_workers,
        dry_run=args.dry_run,
        skip_existing=args.skip_existing,
    )
    for result in results:
        print(f"{result.dataset}\t{result.status}\t{result.output_path}\t{result.elapsed_seconds:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
