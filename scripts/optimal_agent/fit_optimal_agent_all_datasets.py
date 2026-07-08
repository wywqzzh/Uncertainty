# ============================================================================
# fit_optimal_agent_all_datasets.py - Batch fit optimal-agent policy models
# ============================================================================

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

for _env_name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_name, "1")

import joblib
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from uncertainty.data.trials import load_subject_trials  # noqa: E402
from uncertainty.task import build_geometry  # noqa: E402
from uncertainty.model.optimization import DEFAULT_PARALLEL_BACKEND, OPTIMIZER_CHOICES  # noqa: E402
from uncertainty.model.optimal_agent.fitting import (  # noqa: E402
    FIXED_PROB_BEST_TERMINAL_SCALE,
    OPTIMAL_FIT_LOSS_MODES,
    UTILITY_MODE_CODES,
    fit_optimal_policy,
    save_optimal_fit_payload,
)


DEFAULT_DATASETS = ("Yaya_mask", "eyeMovement_Yaya_20sessions", "Xixi")
DEFAULT_UTILITY_MODES = (
    "expected_value",
    "risk_adjusted",
    "soft_risk_adjusted",
    "prob_best",
)
NON_PROB_ORDER = ("expected_value", "risk_adjusted", "soft_risk_adjusted")
CSV_PARAM_COLUMNS = (
    "sigma_min_init",
    "alpha_obs_init",
    "sigma_min_explore",
    "alpha_obs_explore",
    "fixation_cost",
    "saccade_cost",
    "action_beta",
    "stop_bias",
    "risk_lambda",
    "soft_utility_tau",
    "prob_best_terminal_scale",
)
CSV_LOSS_COLUMNS = (
    "loss_mode",
    "fixation_loss_weight",
    "stop_loss_weight",
    "choice_loss_weight",
)


def _parse_csv_list(text: str, valid: set[str] | None = None, name: str = "items") -> list[str]:
    items = [item.strip() for item in str(text).split(",") if item.strip()]
    if not items:
        raise ValueError(f"{name} must not be empty.")
    if valid is not None:
        unknown = [item for item in items if item not in valid]
        if unknown:
            raise ValueError(f"unknown {name}: {unknown}; valid={tuple(sorted(valid))}")
    return items


def _format_value(value: Any) -> object:
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.12g}"
    return value


def _task_sort_key(row: dict[str, object]) -> tuple[int, int]:
    dataset_order = {name: idx for idx, name in enumerate(DEFAULT_DATASETS)}
    mode_order = {name: idx for idx, name in enumerate(DEFAULT_UTILITY_MODES)}
    return (
        dataset_order.get(str(row["dataset"]), 10_000),
        mode_order.get(str(row["utility_mode"]), 10_000),
    )


def _result_to_row(task: dict[str, Any], result: dict[str, Any], payload_path: Path, elapsed: float) -> dict[str, object]:
    params = dict(result["params"])
    fixed = dict(result["fixed"])
    row: dict[str, object] = {
        "dataset": task["dataset"],
        "joblib_path": task["joblib_path"],
        "utility_mode": result["utility_mode"],
        "nll": float(result["nll"]),
        "mean_nll": float(result["mean_nll"]),
        "n_actions": int(result["n_actions"]),
        "n_trials": int(result["n_trials"]),
        "trial_filter": task["trial_filter"],
        "optimizer": result["optimizer"],
        "n_restarts": int(result["n_restarts"]),
        "seed": int(result["seed"]),
        "observation_seed": int(fixed["observation_seed"]),
        "planning_seed": int(fixed["planning_seed"]),
        "fit_n_jobs": int(result["n_jobs"]),
        "elapsed_seconds": float(elapsed),
        "payload_path": str(payload_path),
    }
    for key in CSV_PARAM_COLUMNS:
        if key == "prob_best_terminal_scale":
            row[key] = fixed.get(key, FIXED_PROB_BEST_TERMINAL_SCALE)
        else:
            row[key] = params.get(key, "")
    for key in (
        "mu_prior",
        "sigma_prior",
        "observation_samples",
        "mc_samples",
        "pcs_samples",
        "planning_depth",
        "execution_observation_mode",
        *CSV_LOSS_COLUMNS,
    ):
        row[key] = fixed[key]
    return row


def _summary_fieldnames() -> list[str]:
    return [
        "dataset",
        "utility_mode",
        "nll",
        "mean_nll",
        "n_actions",
        "n_trials",
        "trial_filter",
        "optimizer",
        "n_restarts",
        "seed",
        "observation_seed",
        "planning_seed",
        "fit_n_jobs",
        "elapsed_seconds",
        *CSV_PARAM_COLUMNS,
        "mu_prior",
        "sigma_prior",
        "observation_samples",
        "mc_samples",
        "pcs_samples",
        "planning_depth",
        "execution_observation_mode",
        *CSV_LOSS_COLUMNS,
        "joblib_path",
        "payload_path",
    ]


def _write_summary(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = _summary_fieldnames()
    ordered = sorted(rows, key=_task_sort_key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in ordered:
            writer.writerow({key: _format_value(row.get(key, "")) for key in fieldnames})


def _fit_one_task(task: dict[str, Any]) -> dict[str, Any]:
    start = time.perf_counter()
    dataset = str(task["dataset"])
    utility_mode = str(task["utility_mode"])
    trials, metadata = load_subject_trials(task["joblib_path"], trial_filter=task["trial_filter"])
    if task.get("trial_limit") is not None:
        trials = trials[: int(task["trial_limit"])]
    geom = build_geometry(float(task["l"]))
    result = fit_optimal_policy(
        trials,
        geom,
        utility_mode=utility_mode,
        mu_prior=float(task["mu_prior"]),
        sigma_prior=float(task["sigma_prior"]),
        observation_samples=int(task["observation_samples"]),
        observation_seed=int(task["observation_seed"]),
        planning_seed=int(task["planning_seed"]),
        mc_samples=int(task["mc_samples"]),
        pcs_samples=int(task["pcs_samples"]),
        optimizer=str(task["optimizer"]),
        n_restarts=int(task["n_restarts"]),
        seed=int(task["seed"]),
        n_jobs=int(task["fit_n_jobs"]),
        parallel_backend=str(task["parallel_backend"]),
        loss_mode=str(task["loss_mode"]),
        fixation_loss_weight=float(task["fixation_loss_weight"]),
        stop_loss_weight=float(task["stop_loss_weight"]),
        choice_loss_weight=float(task["choice_loss_weight"]),
        verbose=bool(task["verbose"]),
    )
    payload_path = Path(task["payload_dir"]) / dataset / f"{dataset}_{utility_mode}_optimal_fit.joblib"
    save_optimal_fit_payload(result, payload_path)
    elapsed = float(time.perf_counter() - start)
    return {
        "task": task,
        "source_metadata": metadata,
        "result": result,
        "payload_path": str(payload_path),
        "elapsed_seconds": elapsed,
    }


def _build_tasks(args: argparse.Namespace) -> list[dict[str, Any]]:
    datasets = _parse_csv_list(args.datasets, name="datasets")
    modes = _parse_csv_list(args.utility_modes, set(UTILITY_MODE_CODES), "utility modes")
    mode_rank = {mode: idx for idx, mode in enumerate(NON_PROB_ORDER + ("prob_best",))}
    modes = sorted(modes, key=lambda mode: mode_rank.get(mode, 10_000))
    tasks: list[dict[str, Any]] = []
    for dataset_idx, dataset in enumerate(datasets):
        joblib_path = Path(args.data_dir) / f"{dataset}_clean.joblib"
        if not joblib_path.exists():
            raise FileNotFoundError(f"Could not find dataset joblib: {joblib_path}")
        for mode_idx, mode in enumerate(modes):
            tasks.append(
                {
                    "dataset": dataset,
                    "joblib_path": str(joblib_path),
                    "utility_mode": mode,
                    "trial_filter": args.trial_filter,
                    "trial_limit": args.trial_limit,
                    "payload_dir": str(Path(args.output_dir) / "payloads"),
                    "l": float(args.l),
                    "mu_prior": float(args.mu_prior),
                    "sigma_prior": float(args.sigma_prior),
                    "observation_samples": int(args.observation_samples),
                    "observation_seed": int(args.observation_seed) + dataset_idx,
                    "planning_seed": int(args.planning_seed) + mode_idx,
                    "mc_samples": int(args.mc_samples),
                    "pcs_samples": int(args.pcs_samples),
                    "optimizer": str(args.optimizer),
                    "n_restarts": int(args.n_restarts),
                    "seed": int(args.seed) + dataset_idx * 100 + mode_idx,
                    "fit_n_jobs": int(args.fit_n_jobs),
                    "parallel_backend": str(args.parallel_backend),
                    "loss_mode": str(args.loss_mode),
                    "fixation_loss_weight": float(args.fixation_loss_weight),
                    "stop_loss_weight": float(args.stop_loss_weight),
                    "choice_loss_weight": float(args.choice_loss_weight),
                    "verbose": bool(args.verbose),
                }
            )
    return tasks


def _run_task_group(
    tasks: list[dict[str, Any]],
    *,
    max_workers: int,
    summary_path: Path,
    rows: list[dict[str, object]],
) -> None:
    if not tasks:
        return
    workers = max(1, min(int(max_workers), len(tasks)))
    print(f"[optimal-fit-batch] starting {len(tasks)} tasks with workers={workers}")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        future_to_task = {pool.submit(_fit_one_task, task): task for task in tasks}
        for future in as_completed(future_to_task):
            task = future_to_task[future]
            finished = future.result()
            row = _result_to_row(
                task,
                finished["result"],
                Path(finished["payload_path"]),
                float(finished["elapsed_seconds"]),
            )
            rows.append(row)
            _write_summary(rows, summary_path)
            print(
                "[optimal-fit-batch] done "
                f"dataset={row['dataset']} mode={row['utility_mode']} "
                f"nll={float(row['nll']):.6f} elapsed={float(row['elapsed_seconds']):.1f}s"
            )
            print(f"[optimal-fit-batch] updated {summary_path}")


def run_batch(args: argparse.Namespace) -> dict[str, Path]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "optimal_agent_fit_3datasets_4models_summary.csv"
    metadata_path = output_dir / "optimal_agent_fit_3datasets_4models_metadata.joblib"
    metadata_json_path = output_dir / "optimal_agent_fit_3datasets_4models_metadata.json"
    tasks = _build_tasks(args)
    if args.dry_run:
        payload = {
            "summary_path": str(summary_path),
            "n_tasks": len(tasks),
            "tasks": tasks,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return {"summary_path": summary_path}

    non_prob_tasks = [task for task in tasks if task["utility_mode"] != "prob_best"]
    prob_best_tasks = [task for task in tasks if task["utility_mode"] == "prob_best"]
    rows: list[dict[str, object]] = []
    start = time.perf_counter()
    _run_task_group(
        non_prob_tasks,
        max_workers=int(args.max_workers),
        summary_path=summary_path,
        rows=rows,
    )
    _run_task_group(
        prob_best_tasks,
        max_workers=int(args.prob_best_workers),
        summary_path=summary_path,
        rows=rows,
    )
    metadata = {
        "summary_path": str(summary_path),
        "output_dir": str(output_dir),
        "n_tasks": len(tasks),
        "tasks": tasks,
        "elapsed_seconds": float(time.perf_counter() - start),
        "command": list(sys.argv),
    }
    joblib.dump(metadata, metadata_path, compress=3)
    with metadata_json_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"[optimal-fit-batch] wrote {summary_path}")
    print(f"[optimal-fit-batch] wrote {metadata_path}")
    print(f"[optimal-fit-batch] wrote {metadata_json_path}")
    return {
        "summary_path": summary_path,
        "metadata_path": metadata_path,
        "metadata_json_path": metadata_json_path,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Batch-fit optimal-agent policy models for multiple datasets.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--datasets", default=",".join(DEFAULT_DATASETS))
    parser.add_argument("--utility-modes", default=",".join(DEFAULT_UTILITY_MODES))
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "optimal_agent_fit" / "all_datasets")
    parser.add_argument("--trial-filter", choices=("all", "correct_only"), default="all")
    parser.add_argument("--trial-limit", type=int, default=None)
    parser.add_argument("--l", type=float, default=1.0)
    parser.add_argument("--mu-prior", type=float, default=3.5)
    parser.add_argument("--sigma-prior", type=float, default=10.0)
    parser.add_argument("--observation-samples", type=int, default=50)
    parser.add_argument("--observation-seed", type=int, default=1234)
    parser.add_argument("--planning-seed", type=int, default=0)
    parser.add_argument("--mc-samples", type=int, default=16)
    parser.add_argument("--pcs-samples", type=int, default=256)
    parser.add_argument("--optimizer", choices=OPTIMIZER_CHOICES, default="lbfgsb")
    parser.add_argument("--n-restarts", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--loss-mode", choices=tuple(OPTIMAL_FIT_LOSS_MODES), default="action_nll")
    parser.add_argument("--fixation-loss-weight", type=float, default=1.0)
    parser.add_argument("--stop-loss-weight", type=float, default=1.0)
    parser.add_argument("--choice-loss-weight", type=float, default=0.0)
    parser.add_argument("--fit-n-jobs", type=int, default=64)
    parser.add_argument("--max-workers", type=int, default=3)
    parser.add_argument("--prob-best-workers", type=int, default=1)
    parser.add_argument("--parallel-backend", default=DEFAULT_PARALLEL_BACKEND)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        run_batch(args)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
