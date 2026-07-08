# ============================================================================
# search_optimal_agent_grid.py — Parameter search for optimal-agent utilities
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

import joblib
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from uncertainty.analysis.optimal_agent_search import (  # noqa: E402
    SEARCH_FIELDNAMES,
    YAYA_AGENT_PARAMS,
    best_rows_by_model,
    make_task_id,
    pilot_specs,
    planning_config_from_spec,
    stage_a_specs,
    summarize_optimal_results,
)
from uncertainty.data.trials import load_subject_trials  # noqa: E402
from uncertainty.model.optimal_agent.generative import normalize_agent_params, run_optimal_batch, run_optimal_trial  # noqa: E402
from uncertainty.task import build_geometry  # noqa: E402


THREAD_LIMIT_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
}

_TRIALS: list[dict] | None = None
_GEOM: dict | None = None
_AGENT_PARAMS: dict[str, float] | None = None


def _set_thread_limits() -> None:
    for key, value in THREAD_LIMIT_ENV.items():
        os.environ.setdefault(key, value)


def _parse_csv_ints(text: str) -> list[int]:
    values = [int(part.strip()) for part in str(text).split(",") if part.strip()]
    if not values:
        raise ValueError("At least one seed must be provided.")
    return values


def _init_worker(
    joblib_path: str,
    trial_filter: str,
    l_value: float,
    agent_params: dict[str, float],
    trial_limit: int | None,
) -> None:
    global _TRIALS, _GEOM, _AGENT_PARAMS
    _set_thread_limits()
    trials, _metadata = load_subject_trials(Path(joblib_path), trial_filter=trial_filter)
    if trial_limit is not None:
        trials = trials[: int(trial_limit)]
    _TRIALS = trials
    _GEOM = build_geometry(l=float(l_value))
    _AGENT_PARAMS = dict(agent_params)


def _evaluate_task(task: dict[str, Any]) -> dict[str, Any]:
    if _TRIALS is None or _GEOM is None or _AGENT_PARAMS is None:
        raise RuntimeError("Worker is not initialized.")

    spec = task["spec"]
    seed = int(task["seed"])
    n_repeats = int(task["n_repeats"])
    stage = str(task["stage"])
    config = planning_config_from_spec(spec)
    config["execution_observation_mode"] = str(task.get("execution_observation_mode", "sampled_mean"))
    config["execution_observation_samples"] = int(task.get("execution_observation_samples", 1))

    start = time.perf_counter()
    results = run_optimal_batch(
        _TRIALS,
        _GEOM,
        _AGENT_PARAMS,
        config,
        seed=seed,
        n_repeats=n_repeats,
        max_steps_mode="fixed",
    )
    elapsed = float(time.perf_counter() - start)
    metrics = summarize_optimal_results(results, _GEOM)

    row: dict[str, Any] = {
        "stage": stage,
        "task_id": make_task_id(spec, seed),
        "utility_mode": spec["utility_mode"],
        "seed": seed,
        "n_repeats": n_repeats,
        "runtime_seconds": elapsed,
        "execution_observation_mode": config["execution_observation_mode"],
        "execution_observation_samples": int(config["execution_observation_samples"]),
    }
    row.update(metrics)
    for key in (
        "fixation_cost",
        "saccade_cost",
        "beta_utility_v",
        "beta_utility_u",
        "soft_utility_tau",
        "mc_samples",
        "pcs_samples",
        "prob_best_terminal_scale",
        "max_steps",
        "planning_depth",
    ):
        row[key] = spec[key]
    return row


def _trial_chunks(n_trials: int, n_chunks: int) -> list[tuple[int, int]]:
    """Return roughly balanced [start, stop) trial index chunks."""
    chunks = max(1, min(int(n_chunks), int(n_trials)))
    bounds: list[tuple[int, int]] = []
    for chunk_idx in range(chunks):
        start = (chunk_idx * n_trials) // chunks
        stop = ((chunk_idx + 1) * n_trials) // chunks
        if start < stop:
            bounds.append((start, stop))
    return bounds


def _evaluate_task_chunk(task: dict[str, Any]) -> dict[str, Any]:
    """Evaluate one config on a subset of trials.

    This keeps heavy low-cost prob_best configs parallelized after the cheaper
    configs finish. Randomness is deterministic per ``(seed, repeat, trial_id)``
    so chunk scheduling does not change results.
    """
    if _TRIALS is None or _GEOM is None or _AGENT_PARAMS is None:
        raise RuntimeError("Worker is not initialized.")

    spec = task["spec"]
    seed = int(task["seed"])
    n_repeats = int(task["n_repeats"])
    start_idx = int(task["start_idx"])
    stop_idx = int(task["stop_idx"])
    config = planning_config_from_spec(spec)
    config["execution_observation_mode"] = str(task.get("execution_observation_mode", "sampled_mean"))
    config["execution_observation_samples"] = int(task.get("execution_observation_samples", 1))

    results: list[dict[str, Any]] = []
    for repeat in range(n_repeats):
        for trial in _TRIALS[start_idx:stop_idx]:
            trial_id = int(trial["trial_id"])
            rng = np.random.default_rng(np.random.SeedSequence([seed, repeat, trial_id]))
            result = run_optimal_trial(
                trial["node_rewards"],
                _GEOM,
                _AGENT_PARAMS,
                config,
                rng,
                max_steps=int(config["max_steps"]),
            )
            result["trial_id"] = trial_id
            result["repeat"] = repeat
            result["max_steps_used"] = int(config["max_steps"])
            results.append(result)

    metrics = summarize_optimal_results(results, _GEOM)
    return {
        "task_id": make_task_id(spec, seed),
        "n_trials": int(metrics["n_trials"]),
        "metrics": metrics,
    }


def _base_row_for_task(task: dict[str, Any], runtime_seconds: float) -> dict[str, Any]:
    spec = task["spec"]
    return {
        "stage": str(task["stage"]),
        "task_id": make_task_id(spec, int(task["seed"])),
        "utility_mode": spec["utility_mode"],
        "seed": int(task["seed"]),
        "n_repeats": int(task["n_repeats"]),
        "runtime_seconds": float(runtime_seconds),
        "execution_observation_mode": str(task.get("execution_observation_mode", "sampled_mean")),
        "execution_observation_samples": int(task.get("execution_observation_samples", 1)),
        "fixation_cost": spec["fixation_cost"],
        "saccade_cost": spec["saccade_cost"],
        "beta_utility_v": spec["beta_utility_v"],
        "beta_utility_u": spec["beta_utility_u"],
        "soft_utility_tau": spec["soft_utility_tau"],
        "mc_samples": spec["mc_samples"],
        "pcs_samples": spec["pcs_samples"],
        "prob_best_terminal_scale": spec["prob_best_terminal_scale"],
        "max_steps": spec["max_steps"],
        "planning_depth": spec["planning_depth"],
    }


def _merge_chunk_metrics(chunks: list[dict[str, Any]]) -> dict[str, float | int]:
    if not chunks:
        raise ValueError("chunks must not be empty.")
    total = sum(int(chunk["n_trials"]) for chunk in chunks)
    if total <= 0:
        raise ValueError("chunk metrics contain no trials.")

    merged: dict[str, float | int] = {"n_trials": int(total)}
    metric_names = [
        "accuracy",
        "no_look_accuracy",
        "mean_reward",
        "mean_no_look_reward",
        "mean_utility",
        "mean_regret",
        "mean_n_fixations",
        "forced_stop_rate",
    ]
    for name in metric_names:
        weighted = 0.0
        for chunk in chunks:
            n = int(chunk["n_trials"])
            weighted += n * float(chunk["metrics"][name])
        merged[name] = float(weighted / total)
    return merged


def _load_completed_task_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return {str(row["task_id"]) for row in reader if row.get("task_id")}


def _read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _append_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SEARCH_FIELDNAMES)
        if not exists:
            writer.writeheader()
        writer.writerow({field: row.get(field, _default_search_field_value(field)) for field in SEARCH_FIELDNAMES})


def _write_best_rows(results_path: Path, top_n: int) -> Path:
    rows = _read_rows(results_path)
    best_rows = best_rows_by_model(rows, top_n=top_n)
    best_path = results_path.with_name("best_by_model.csv")
    with best_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SEARCH_FIELDNAMES)
        writer.writeheader()
        for row in best_rows:
            writer.writerow({field: row.get(field, _default_search_field_value(field)) for field in SEARCH_FIELDNAMES})
    return best_path


def _default_search_field_value(field: str) -> object:
    if field == "execution_observation_mode":
        return "sampled_mean"
    if field == "execution_observation_samples":
        return 1
    return ""


def _spec_from_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "utility_mode": str(row["utility_mode"]),
        "execution_observation_mode": str(row.get("execution_observation_mode") or "sampled_mean"),
        "execution_observation_samples": int(float(row.get("execution_observation_samples") or 1)),
        "fixation_cost": float(row["fixation_cost"]),
        "saccade_cost": float(row["saccade_cost"]),
        "beta_utility_v": float(row["beta_utility_v"]),
        "beta_utility_u": float(row["beta_utility_u"]),
        "soft_utility_tau": float(row["soft_utility_tau"]),
        "mc_samples": int(float(row["mc_samples"])),
        "pcs_samples": int(float(row["pcs_samples"])),
        "prob_best_terminal_scale": float(row.get("prob_best_terminal_scale") or 10.0),
        "max_steps": int(float(row["max_steps"])),
        "planning_depth": int(float(row["planning_depth"])),
    }


def _deduplicate_specs(specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple] = set()
    unique: list[dict[str, Any]] = []
    for spec in specs:
        key = tuple((name, spec[name]) for name in sorted(spec))
        if key in seen:
            continue
        seen.add(key)
        unique.append(spec)
    return unique


def _expand_max_steps(specs: list[dict[str, Any]], values: list[int] | None) -> list[dict[str, Any]]:
    if values is None:
        return specs
    expanded: list[dict[str, Any]] = []
    for spec in specs:
        for value in values:
            item = dict(spec)
            item["max_steps"] = int(value)
            expanded.append(item)
    return _deduplicate_specs(expanded)


def _specs_from_csv(path: Path, top_n: int) -> list[dict[str, Any]]:
    rows = _read_rows(path)
    if not rows:
        raise ValueError(f"No rows found in specs CSV: {path}")
    selected = best_rows_by_model(rows, top_n=top_n)
    return _deduplicate_specs([_spec_from_row(row) for row in selected])


def _specs_for_stage(stage: str, args: argparse.Namespace) -> tuple[str, list[dict[str, Any]]]:
    if stage == "pilot":
        return stage, pilot_specs()
    if stage == "stage_a":
        return stage, stage_a_specs()
    if stage == "from_csv":
        if args.specs_csv is None:
            raise ValueError("--specs-csv is required when --stage from_csv.")
        label = str(args.stage_label or f"full_top{int(args.select_top_n)}")
        return label, _specs_from_csv(Path(args.specs_csv), int(args.select_top_n))
    raise ValueError(f"Unknown stage {stage!r}.")


def _agent_params_from_args(args: argparse.Namespace) -> dict[str, float]:
    """Build explicit optimal-agent internal model params from CLI values."""
    return normalize_agent_params(
        {
            "mu_prior": args.mu_prior,
            "sigma_prior": args.sigma_prior,
            "sigma_min_init": args.sigma_min_init,
            "alpha_obs_init": args.alpha_obs_init,
            "sigma_min_explore": args.sigma_min_explore,
            "alpha_obs_explore": args.alpha_obs_explore,
        }
    )


def run_search(args: argparse.Namespace) -> dict[str, Path]:
    _set_thread_limits()
    stage_arg = str(args.stage)
    stage, specs = _specs_for_stage(stage_arg, args)
    max_steps_values = _parse_csv_ints(args.max_steps_values) if args.max_steps_values else None
    specs = _expand_max_steps(specs, max_steps_values)
    seeds = _parse_csv_ints(args.seeds)
    agent_params = _agent_params_from_args(args)
    output_dir = Path(args.output_dir)
    stage_dir = output_dir / stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    results_path = stage_dir / "optimal_agent_search_results.csv"
    metadata_path = stage_dir / "optimal_agent_search_metadata.joblib"
    json_metadata_path = stage_dir / "optimal_agent_search_metadata.json"

    completed = _load_completed_task_ids(results_path) if args.resume else set()
    tasks: list[dict[str, Any]] = []
    for spec in specs:
        execution_spec = dict(spec)
        execution_spec["execution_observation_mode"] = args.execution_observation_mode
        execution_spec["execution_observation_samples"] = int(args.execution_observation_samples)
        execution_spec["prob_best_terminal_scale"] = float(args.prob_best_terminal_scale)
        for seed in seeds:
            task_id = make_task_id(execution_spec, seed)
            if task_id in completed:
                continue
            tasks.append(
                {
                    "stage": stage,
                    "spec": execution_spec,
                    "seed": seed,
                    "n_repeats": int(args.n_repeats),
                    "execution_observation_mode": args.execution_observation_mode,
                    "execution_observation_samples": int(args.execution_observation_samples),
                }
            )

    metadata = {
        "stage": stage,
        "stage_arg": stage_arg,
        "joblib_path": str(Path(args.joblib_path)),
        "trial_filter": args.trial_filter,
        "trial_limit": args.trial_limit,
        "l": float(args.l),
        "agent_params": agent_params,
        "max_steps_values": max_steps_values,
        "n_specs": len(specs),
        "seeds": seeds,
        "n_repeats": int(args.n_repeats),
        "n_tasks_total": len(specs) * len(seeds),
        "n_tasks_pending": len(tasks),
        "max_workers": int(args.max_workers),
        "trial_chunks": int(args.trial_chunks),
        "execution_observation_mode": args.execution_observation_mode,
        "execution_observation_samples": int(args.execution_observation_samples),
        "prob_best_terminal_scale": float(args.prob_best_terminal_scale),
        "thread_limit_env": THREAD_LIMIT_ENV,
        "command": list(sys.argv),
    }
    joblib.dump(metadata, metadata_path, compress=3)
    json_metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.dry_run:
        print(json.dumps(metadata, indent=2, ensure_ascii=False))
        return {
            "results_path": results_path,
            "metadata_path": metadata_path,
            "json_metadata_path": json_metadata_path,
        }

    if not tasks:
        best_path = _write_best_rows(results_path, top_n=int(args.top_n))
        print(f"nothing to run; wrote {best_path}")
        return {
            "results_path": results_path,
            "metadata_path": metadata_path,
            "json_metadata_path": json_metadata_path,
            "best_path": best_path,
        }

    start = time.perf_counter()
    done = 0
    print(
        f"[search] stage={stage} specs={len(specs)} seeds={seeds} pending={len(tasks)} "
        f"workers={args.max_workers} trial_chunks={args.trial_chunks} output={results_path}",
        flush=True,
    )
    with ProcessPoolExecutor(
        max_workers=int(args.max_workers),
        initializer=_init_worker,
        initargs=(str(Path(args.joblib_path)), str(args.trial_filter), float(args.l), dict(agent_params), args.trial_limit),
    ) as executor:
        if int(args.trial_chunks) <= 1:
            futures = [executor.submit(_evaluate_task, task) for task in tasks]
            total_units = len(futures)
            for future in as_completed(futures):
                row = future.result()
                _append_row(results_path, row)
                done += 1
                if done == 1 or done % int(args.progress_every) == 0 or done == total_units:
                    elapsed = time.perf_counter() - start
                    rate = done / max(elapsed, 1e-9)
                    remaining = (total_units - done) / max(rate, 1e-9)
                    print(
                        f"[search] done={done}/{total_units} "
                        f"last={row['utility_mode']} acc={float(row['accuracy']):.4f} "
                        f"steps={int(row['max_steps'])} "
                        f"fix={float(row['fixation_cost']):g} sac={float(row['saccade_cost']):g} "
                        f"mc={int(row['mc_samples'])} pcs={int(row['pcs_samples'])} "
                        f"elapsed={elapsed/60:.1f}m eta={remaining/60:.1f}m",
                        flush=True,
                    )
        else:
            # Load trial count in the parent once so we can split config tasks into
            # balanced trial chunks before workers start.
            parent_trials, _metadata = load_subject_trials(Path(args.joblib_path), trial_filter=args.trial_filter)
            if args.trial_limit is not None:
                parent_trials = parent_trials[: int(args.trial_limit)]
            bounds = _trial_chunks(len(parent_trials), int(args.trial_chunks))
            del parent_trials

            task_by_id = {make_task_id(task["spec"], int(task["seed"])): task for task in tasks}
            task_start = {task_id: time.perf_counter() for task_id in task_by_id}
            chunks_by_id: dict[str, list[dict[str, Any]]] = {task_id: [] for task_id in task_by_id}
            expected_chunks = {task_id: len(bounds) for task_id in task_by_id}

            futures = []
            for task in tasks:
                for start_idx, stop_idx in bounds:
                    chunk_task = dict(task)
                    chunk_task["start_idx"] = int(start_idx)
                    chunk_task["stop_idx"] = int(stop_idx)
                    futures.append(executor.submit(_evaluate_task_chunk, chunk_task))

            total_units = len(futures)
            completed_chunks = 0
            for future in as_completed(futures):
                chunk = future.result()
                completed_chunks += 1
                task_id = str(chunk["task_id"])
                chunks_by_id[task_id].append(chunk)
                if len(chunks_by_id[task_id]) == expected_chunks[task_id]:
                    task = task_by_id[task_id]
                    row = _base_row_for_task(task, time.perf_counter() - task_start[task_id])
                    row.update(_merge_chunk_metrics(chunks_by_id[task_id]))
                    _append_row(results_path, row)
                    done += 1
                    if done == 1 or done % int(args.progress_every) == 0 or done == len(tasks):
                        elapsed = time.perf_counter() - start
                        rate = completed_chunks / max(elapsed, 1e-9)
                        remaining = (total_units - completed_chunks) / max(rate, 1e-9)
                        print(
                            f"[search] done={done}/{len(tasks)} chunks={completed_chunks}/{total_units} "
                            f"last={row['utility_mode']} acc={float(row['accuracy']):.4f} "
                            f"steps={int(row['max_steps'])} "
                            f"fix={float(row['fixation_cost']):g} sac={float(row['saccade_cost']):g} "
                            f"mc={int(row['mc_samples'])} pcs={int(row['pcs_samples'])} "
                            f"elapsed={elapsed/60:.1f}m eta={remaining/60:.1f}m",
                            flush=True,
                        )

    best_path = _write_best_rows(results_path, top_n=int(args.top_n))
    print(f"wrote {results_path}")
    print(f"wrote {best_path}")
    print(f"wrote {metadata_path}")
    return {
        "results_path": results_path,
        "metadata_path": metadata_path,
        "json_metadata_path": json_metadata_path,
        "best_path": best_path,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Search optimal-agent utility model parameters.")
    parser.add_argument("--joblib-path", type=Path, default=PROJECT_ROOT / "data" / "Yaya_mask_clean.joblib")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "optimal_agent_search")
    parser.add_argument("--stage", choices=("pilot", "stage_a", "from_csv"), default="stage_a")
    parser.add_argument("--specs-csv", type=Path, default=None, help="Source CSV for --stage from_csv.")
    parser.add_argument("--select-top-n", type=int, default=10, help="Top rows per utility_mode to evaluate from --specs-csv.")
    parser.add_argument("--stage-label", type=str, default=None, help="Output stage label for --stage from_csv.")
    parser.add_argument(
        "--max-steps-values",
        type=str,
        default=None,
        help="Optional comma-separated max_steps values used to expand selected specs, e.g. 8,9,10.",
    )
    parser.add_argument("--trial-filter", choices=("all", "correct_only"), default="all")
    parser.add_argument("--trial-limit", type=int, default=None, help="Optional prefix trial limit for smoke tests.")
    parser.add_argument("--l", type=float, default=1.0)
    parser.add_argument("--mu-prior", type=float, default=YAYA_AGENT_PARAMS["mu_prior"])
    parser.add_argument("--sigma-prior-agent", "--agent-sigma-prior", dest="sigma_prior", type=float, default=YAYA_AGENT_PARAMS["sigma_prior"])
    parser.add_argument("--sigma-min-init", type=float, default=YAYA_AGENT_PARAMS["sigma_min_init"])
    parser.add_argument("--alpha-obs-init", type=float, default=YAYA_AGENT_PARAMS["alpha_obs_init"])
    parser.add_argument("--sigma-min-explore", type=float, default=YAYA_AGENT_PARAMS["sigma_min_explore"])
    parser.add_argument("--alpha-obs-explore", type=float, default=YAYA_AGENT_PARAMS["alpha_obs_explore"])
    parser.add_argument("--seeds", type=str, default="0")
    parser.add_argument("--n-repeats", type=int, default=1)
    parser.add_argument(
        "--prob-best-terminal-scale",
        type=float,
        default=10.0,
        help="Multiplier applied to prob_best terminal utility.",
    )
    parser.add_argument(
        "--execution-observation-mode",
        choices=("sampled_mean", "oracle"),
        default="sampled_mean",
        help="sampled_mean averages M noisy observations before update; oracle uses obs=r.",
    )
    parser.add_argument(
        "--execution-observation-samples",
        type=int,
        default=1,
        help="Number of noisy observations averaged per fixation when execution-observation-mode=sampled_mean.",
    )
    parser.add_argument("--max-workers", type=int, default=min(96, os.cpu_count() or 1))
    parser.add_argument(
        "--trial-chunks",
        type=int,
        default=1,
        help="Split each config into this many trial chunks for finer-grained parallelism.",
    )
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    run_search(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
