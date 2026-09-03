#!/usr/bin/env python
"""Generate simulated data from the current descriptive model."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from uncertainty.data.trials import ensure_trial_uid_column  # noqa: E402
from uncertainty.model.descriptive.fitting import get_default_explore_params  # noqa: E402
from uncertainty.model.descriptive.generative import (  # noqa: E402
    _get_update_params,
    _observation_noise_sq,
    choice_prob,
    exploration_fixation_prob,
    init_belief,
)
from uncertainty.model.descriptive.params import (  # noqa: E402
    DESCRIPTIVE_SIGMA_MAX_CAP,
    normalize_model_spec,
)
from uncertainty.model.primitives import (  # noqa: E402
    bayesian_update_from_noise_sq,
    compute_path_stats,
    forget_unfixated_beliefs,
)
from uncertainty.outputs import simulation_data_path, simulation_metadata_path  # noqa: E402
from uncertainty.paths import PROCESSED_DATA_DIR, SIMULATION_OUTPUT_DIR  # noqa: E402
from uncertainty.task import LEGAL_PATHS, NODE_COUNT, build_geometry  # noqa: E402


DEFAULT_DATASETS = "Yaya_mask,eyeMovement_Yaya_20sessions,Xixi,Xixi_new"
DEFAULT_BIASES = "distance,side,switch,class,tree"
DEFAULT_CHOICE_PARAMS = {"beta_choice_v": 4.0, "beta_choice_u": -2.0}
THREAD_LIMIT_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
}


@dataclass(frozen=True)
class SimulationTask:
    dataset: str
    biases: str
    forgetting: bool
    exploration_policy: str
    lookahead_objective: str
    exploration_length: int
    seed: int
    fixed_beta_u: float | None
    fixed_gamma_obs: float | None
    sigma_max_cap: float
    command: tuple[str, ...]
    data_path: Path
    metadata_path: Path


@dataclass(frozen=True)
class TaskResult:
    dataset: str
    biases: str
    forgetting: bool
    exploration_policy: str
    lookahead_objective: str
    status: str
    returncode: int
    elapsed_seconds: float


def _normalize_dataset_name(dataset: str) -> str:
    name = str(dataset).strip()
    if not name:
        raise ValueError("Dataset names must not be empty.")
    for suffix in ("_clean.joblib", ".joblib", "_clean"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return name


def parse_csv_values(value: str, label: str) -> list[str]:
    values = [part.strip() for part in str(value).split(",") if part.strip()]
    if not values:
        raise ValueError(f"At least one {label} must be provided.")
    return values


def parse_datasets(datasets: str) -> list[str]:
    return [_normalize_dataset_name(item) for item in parse_csv_values(datasets, "dataset")]


def parse_biases(biases_text: str) -> tuple[str, ...]:
    text = str(biases_text).strip().lower()
    if text in {"", "none"}:
        return ()
    return tuple(part.strip() for part in text.split(",") if part.strip())


def parse_bias_specs(value: str) -> list[str]:
    specs = [part.strip() for part in str(value).split(";") if part.strip()]
    if not specs:
        raise ValueError("At least one bias specification must be provided.")
    return specs


def parse_exploration_lengths(value: str) -> list[int]:
    lengths = [int(item) for item in parse_csv_values(value, "exploration length")]
    invalid = [item for item in lengths if item < 0]
    if invalid:
        raise ValueError(f"exploration lengths must be nonnegative, got {invalid}.")
    return lengths


def resolve_source_path(dataset: str, data_dir: str | Path) -> Path:
    path = Path(dataset)
    if path.exists():
        return path
    return Path(data_dir) / f"{_normalize_dataset_name(dataset)}_clean.joblib"


def build_model_spec(
    *,
    biases: str | Iterable[str] = DEFAULT_BIASES,
    forgetting: bool = False,
    exploration_policy: str = "direct",
    lookahead_objective: str = "sigma_confidence",
    fixed_beta_u: float | None = None,
    fixed_gamma_obs: float | None = None,
    sigma_max_cap: float = DESCRIPTIVE_SIGMA_MAX_CAP,
) -> dict[str, Any]:
    enabled_biases = parse_biases(biases) if isinstance(biases, str) else tuple(biases)
    spec: dict[str, Any] = {
        "enabled_biases": enabled_biases,
        "forgetting": bool(forgetting),
        "exploration_policy": str(exploration_policy),
        "fixed_beta_u": fixed_beta_u,
        "fixed_gamma_obs": fixed_gamma_obs,
        "sigma_max_cap": float(sigma_max_cap),
    }
    if str(exploration_policy) == "lookahead_focal":
        spec["lookahead_objective"] = str(lookahead_objective)
    return normalize_model_spec(spec)


def default_simulation_explore_params(model_spec: dict[str, Any]) -> dict[str, float]:
    params = get_default_explore_params(model_spec)
    if normalize_model_spec(model_spec).get("forgetting", False):
        params["retention"] = 0.9
    return {key: float(value) for key, value in params.items()}


def _choice_index_to_path(index: int) -> tuple[int, int, int]:
    return tuple(int(node) for node in LEGAL_PATHS[int(index)])


def simulate_trial_fixed_length(
    node_rewards: np.ndarray,
    *,
    explore_params: dict[str, float],
    choice_params: dict[str, float],
    geom: dict[str, Any],
    model_spec: dict[str, Any],
    exploration_length: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    spec = normalize_model_spec(model_spec)
    rewards = np.asarray(node_rewards, dtype=np.float64)
    if rewards.shape != (NODE_COUNT,):
        raise ValueError(f"node_rewards must have shape ({NODE_COUNT},), got {rewards.shape}.")
    if exploration_length < 0:
        raise ValueError(f"exploration_length must be nonnegative, got {exploration_length}.")

    dist_matrix = np.asarray(geom["dist_matrix"], dtype=np.float64)
    path_indices = np.asarray(geom["path_indices"], dtype=np.int64)
    sigma_max_cap = float(spec.get("sigma_max_cap", DESCRIPTIVE_SIGMA_MAX_CAP))

    mu, sigma = init_belief(rewards, dist_matrix, explore_params, spec)
    update_params = _get_update_params(explore_params, "explore", spec)
    current_fixation = 0
    fixation_seq: list[int] = []
    fix_prob_seq: list[np.ndarray] = []

    for _ in range(int(exploration_length)):
        probs = exploration_fixation_prob(mu, sigma, current_fixation, geom, explore_params, spec)
        fixation_node = int(rng.choice(np.arange(1, NODE_COUNT + 1), p=probs))
        noise_sq = _observation_noise_sq(fixation_node, dist_matrix, update_params, sigma_max_cap)
        mu, sigma = bayesian_update_from_noise_sq(mu, sigma, rewards, noise_sq)
        if spec.get("forgetting", False):
            mu, sigma = forget_unfixated_beliefs(
                mu,
                sigma,
                fixation_node,
                float(explore_params["mu_prior"]),
                float(explore_params["sigma_prior"]),
                float(explore_params["retention"]),
            )
        fixation_seq.append(fixation_node)
        fix_prob_seq.append(probs)
        current_fixation = fixation_node

    mu_path, sigma_path = compute_path_stats(mu, sigma, path_indices)
    choice_probs = choice_prob(
        mu_path,
        sigma_path,
        float(choice_params["beta_choice_v"]),
        float(choice_params["beta_choice_u"]),
        model_spec=spec,
    )
    choice_index = int(rng.choice(np.arange(len(LEGAL_PATHS)), p=choice_probs))
    return {
        "fixation_seq": fixation_seq,
        "fix_prob_seq": fix_prob_seq,
        "chosen_path": _choice_index_to_path(choice_index),
        "choice_probs": choice_probs,
    }


def simulate_dataframe(
    source_df: pd.DataFrame,
    *,
    dataset: str,
    explore_params: dict[str, float],
    choice_params: dict[str, float],
    model_spec: dict[str, Any],
    exploration_length: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    df = ensure_trial_uid_column(source_df).copy()
    geom = build_geometry()
    rng = np.random.default_rng(int(seed))
    spec = normalize_model_spec(model_spec)
    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        simulated = simulate_trial_fixed_length(
            np.asarray(row["node_rewards"], dtype=np.float64),
            explore_params=explore_params,
            choice_params=choice_params,
            geom=geom,
            model_spec=spec,
            exploration_length=exploration_length,
            rng=rng,
        )
        out = dict(row)
        out["source_dataset"] = str(dataset)
        out["source_trial_uid"] = int(row["trial_uid"])
        out["fixation_seq"] = simulated["fixation_seq"]
        out["chosen_path"] = simulated["chosen_path"]
        out["trial_error"] = 0
        out["simulation_policy"] = spec.get("exploration_policy", "direct")
        out["simulation_lookahead_objective"] = spec.get("lookahead_objective", "")
        out["simulation_biases"] = ",".join(spec["enabled_biases"]) or "none"
        out["simulation_forgetting"] = bool(spec.get("forgetting", False))
        out["exploration_length"] = int(exploration_length)
        out["sim_fix_prob_seq"] = simulated["fix_prob_seq"]
        out["sim_choice_probs"] = simulated["choice_probs"]
        rows.append(out)

    simulated_df = pd.DataFrame(rows)
    metadata = {
        "dataset": str(dataset),
        "n_trials": int(len(simulated_df)),
        "seed": int(seed),
        "exploration_length": int(exploration_length),
        "model_spec": spec,
        "explore_params": dict(explore_params),
        "choice_params": dict(choice_params),
        "source_trial_ids": [int(value) for value in df["trial_uid"].tolist()],
    }
    return simulated_df, metadata


def output_paths(
    dataset: str,
    output_dir: str | Path,
    model_spec: dict[str, Any],
) -> tuple[Path, Path]:
    return (
        simulation_data_path(output_dir, dataset, model_spec),
        simulation_metadata_path(output_dir, dataset, model_spec),
    )


def run_single_simulation(
    *,
    dataset: str,
    data_dir: str | Path,
    output_dir: str | Path,
    biases: str,
    forgetting: bool,
    exploration_policy: str,
    lookahead_objective: str,
    exploration_length: int,
    seed: int,
    fixed_beta_u: float | None = None,
    fixed_gamma_obs: float | None = None,
    sigma_max_cap: float = DESCRIPTIVE_SIGMA_MAX_CAP,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    source_path = resolve_source_path(dataset, data_dir)
    if not source_path.exists():
        raise FileNotFoundError(f"Could not find source dataset: {source_path}")
    model_spec = build_model_spec(
        biases=biases,
        forgetting=forgetting,
        exploration_policy=exploration_policy,
        lookahead_objective=lookahead_objective,
        fixed_beta_u=fixed_beta_u,
        fixed_gamma_obs=fixed_gamma_obs,
        sigma_max_cap=sigma_max_cap,
    )
    data_path, metadata_path = output_paths(dataset, output_dir, model_spec)
    if data_path.exists() and metadata_path.exists() and not overwrite:
        return data_path, metadata_path

    source_df = joblib.load(source_path)
    explore_params = default_simulation_explore_params(model_spec)
    choice_params = dict(DEFAULT_CHOICE_PARAMS)
    simulated_df, metadata = simulate_dataframe(
        source_df,
        dataset=_normalize_dataset_name(dataset),
        explore_params=explore_params,
        choice_params=choice_params,
        model_spec=model_spec,
        exploration_length=exploration_length,
        seed=seed,
    )
    data_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_data = data_path.with_name(f".{data_path.name}.tmp")
    tmp_meta = metadata_path.with_name(f".{metadata_path.name}.tmp")
    try:
        joblib.dump(simulated_df, tmp_data, compress=3)
        joblib.dump(metadata, tmp_meta, compress=3)
        tmp_data.replace(data_path)
        tmp_meta.replace(metadata_path)
    finally:
        if tmp_data.exists():
            tmp_data.unlink()
        if tmp_meta.exists():
            tmp_meta.unlink()
    return data_path, metadata_path


def _limited_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(THREAD_LIMIT_ENV)
    return env


def build_simulation_command(
    script_path: str | Path,
    task: SimulationTask,
    data_dir: str | Path,
    output_dir: str | Path,
) -> tuple[str, ...]:
    command = [
        sys.executable,
        str(Path(script_path)),
        "--datasets",
        task.dataset,
        "--data-dir",
        str(Path(data_dir)),
        "--output-dir",
        str(Path(output_dir)),
        "--biases",
        task.biases,
        "--exploration-length",
        str(task.exploration_length),
        "--seed",
        str(task.seed),
        "--exploration-policy",
        task.exploration_policy,
    ]
    command.append("--forgetting" if task.forgetting else "--no-forgetting")
    if task.exploration_policy == "lookahead_focal":
        command.extend(["--lookahead-objective", task.lookahead_objective])
    if task.fixed_beta_u is not None:
        command.extend(["--fixed-beta-u", str(float(task.fixed_beta_u))])
    if task.fixed_gamma_obs is not None:
        command.extend(["--fixed-gamma-obs", str(float(task.fixed_gamma_obs))])
    if float(task.sigma_max_cap) != DESCRIPTIVE_SIGMA_MAX_CAP:
        command.extend(["--sigma-max-cap", str(float(task.sigma_max_cap))])
    return tuple(command)


def expand_tasks(
    *,
    datasets: list[str],
    bias_specs: list[str],
    exploration_lengths: list[int],
    data_dir: str | Path,
    output_dir: str | Path,
    seed: int,
    forgetting: bool,
    exploration_policy: str,
    lookahead_objective: str,
    fixed_beta_u: float | None,
    fixed_gamma_obs: float | None,
    sigma_max_cap: float,
    script_path: str | Path | None = None,
) -> list[SimulationTask]:
    script = Path(script_path) if script_path is not None else Path(__file__)
    tasks: list[SimulationTask] = []
    for dataset_index, dataset in enumerate(datasets):
        for biases in bias_specs:
            for exploration_length in exploration_lengths:
                task_seed = int(seed) + dataset_index
                model_spec = build_model_spec(
                    biases=biases,
                    forgetting=forgetting,
                    exploration_policy=exploration_policy,
                    lookahead_objective=lookahead_objective,
                    fixed_beta_u=fixed_beta_u,
                    fixed_gamma_obs=fixed_gamma_obs,
                    sigma_max_cap=sigma_max_cap,
                )
                data_path, metadata_path = output_paths(dataset, output_dir, model_spec)
                task = SimulationTask(
                    dataset=dataset,
                    biases=biases,
                    forgetting=bool(forgetting),
                    exploration_policy=str(exploration_policy),
                    lookahead_objective=str(lookahead_objective),
                    exploration_length=int(exploration_length),
                    seed=task_seed,
                    fixed_beta_u=fixed_beta_u,
                    fixed_gamma_obs=fixed_gamma_obs,
                    sigma_max_cap=float(sigma_max_cap),
                    command=(),
                    data_path=data_path,
                    metadata_path=metadata_path,
                )
                tasks.append(replace(task, command=build_simulation_command(script, task, data_dir, output_dir)))
    return tasks


def default_max_workers(n_tasks: int) -> int:
    cpu_count = os.cpu_count() or 1
    return max(1, min(int(n_tasks), max(1, cpu_count // 2)))


def run_task(
    task: SimulationTask,
    *,
    data_dir: str | Path,
    output_dir: str | Path,
    dry_run: bool = False,
    skip_existing: bool = False,
) -> TaskResult:
    start = time.perf_counter()
    if skip_existing and task.data_path.exists() and task.metadata_path.exists():
        return TaskResult(task.dataset, task.biases, task.forgetting, task.exploration_policy, task.lookahead_objective, "skipped", 0, 0.0)
    if dry_run:
        print(" ".join(shlex.quote(part) for part in task.command))
        return TaskResult(task.dataset, task.biases, task.forgetting, task.exploration_policy, task.lookahead_objective, "dry_run", 0, 0.0)
    completed = subprocess.run(task.command, env=_limited_env(), check=False)
    status = "ok" if completed.returncode == 0 else "failed"
    return TaskResult(
        task.dataset,
        task.biases,
        task.forgetting,
        task.exploration_policy,
        task.lookahead_objective,
        status,
        int(completed.returncode),
        time.perf_counter() - start,
    )


def run_grid(
    tasks: list[SimulationTask],
    *,
    data_dir: str | Path,
    output_dir: str | Path,
    max_workers: int | None,
    dry_run: bool,
    skip_existing: bool,
) -> list[TaskResult]:
    if not tasks:
        return []
    workers = default_max_workers(len(tasks)) if max_workers is None else int(max_workers)
    workers = max(1, min(workers, len(tasks)))
    if workers == 1 or dry_run:
        return [
            run_task(task, data_dir=data_dir, output_dir=output_dir, dry_run=dry_run, skip_existing=skip_existing)
            for task in tasks
        ]
    results: list[TaskResult] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {
            pool.submit(
                run_task,
                task,
                data_dir=data_dir,
                output_dir=output_dir,
                dry_run=False,
                skip_existing=skip_existing,
            ): task
            for task in tasks
        }
        for future in as_completed(future_map):
            results.append(future.result())
    return results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate simulated datasets from the current descriptive model.")
    parser.add_argument("--datasets", default=DEFAULT_DATASETS)
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=SIMULATION_OUTPUT_DIR)
    parser.add_argument("--biases", default=DEFAULT_BIASES, help="Use semicolons to run several bias sets.")
    parser.add_argument("--exploration-length", "--exploration-lengths", dest="exploration_lengths", default="5")
    parser.add_argument("--seed", type=int, default=20260717)
    parser.add_argument("--exploration-policy", choices=("direct", "lookahead_focal"), default="direct")
    parser.add_argument("--lookahead-objective", choices=("expected_reward", "sigma_confidence"), default="sigma_confidence")
    parser.add_argument("--forgetting", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--fixed-beta-u", type=float, default=None)
    parser.add_argument("--fixed-gamma-obs", type=float, default=None)
    parser.add_argument("--sigma-max-cap", type=float, default=DESCRIPTIVE_SIGMA_MAX_CAP)
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    try:
        datasets = parse_datasets(args.datasets)
        bias_specs = parse_bias_specs(args.biases)
        exploration_lengths = parse_exploration_lengths(args.exploration_lengths)
        tasks = expand_tasks(
            datasets=datasets,
            bias_specs=bias_specs,
            exploration_lengths=exploration_lengths,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            seed=args.seed,
            forgetting=args.forgetting,
            exploration_policy=args.exploration_policy,
            lookahead_objective=args.lookahead_objective,
            fixed_beta_u=args.fixed_beta_u,
            fixed_gamma_obs=args.fixed_gamma_obs,
            sigma_max_cap=args.sigma_max_cap,
        )
    except ValueError as exc:
        parser.error(str(exc))

    if len(tasks) == 1 and not args.dry_run:
        task = tasks[0]
        if args.skip_existing and task.data_path.exists() and task.metadata_path.exists():
            print(f"[skip] {task.data_path}")
            return 0
        run_single_simulation(
            dataset=task.dataset,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            biases=task.biases,
            forgetting=task.forgetting,
            exploration_policy=task.exploration_policy,
            lookahead_objective=task.lookahead_objective,
            exploration_length=task.exploration_length,
            seed=task.seed,
            fixed_beta_u=task.fixed_beta_u,
            fixed_gamma_obs=task.fixed_gamma_obs,
            sigma_max_cap=task.sigma_max_cap,
            overwrite=args.overwrite,
        )
        print(f"[ok] wrote {task.data_path}")
        return 0

    results = run_grid(
        tasks,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        max_workers=args.max_workers,
        dry_run=args.dry_run,
        skip_existing=args.skip_existing,
    )
    failures = [result for result in results if result.status == "failed"]
    for result in results:
        print(
            f"{result.dataset}\t{result.biases}\t{result.exploration_policy}\t"
            f"{result.status}\t{result.returncode}\t{result.elapsed_seconds:.2f}s"
        )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
