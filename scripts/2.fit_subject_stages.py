from __future__ import annotations

import argparse
import csv
import shlex
import subprocess
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import types

import joblib
import numpy as np
import pandas as pd

# 让 scripts/ 下的脚本可以直接导入同级工作区中的 model/ 包。
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if __name__ not in sys.modules:
    sys.modules[__name__] = types.ModuleType(__name__)
sys.modules[__name__].__dict__.update(globals())

from model.fit import (  # noqa: E402
    CHOICE_KEYS,
    OPTIMIZER_CHOICES,
    STOP_KEYS,
    compute_belief_trajectories,
    fit_choice,
    fit_exploration,
    fit_stopping,
    get_default_explore_params,
    get_explore_keys,
)
from model.geometry import build_geometry  # noqa: E402
from model.utils import (  # noqa: E402
    DEFAULT_MODEL_SPEC,
    expand_sigma_prior_model_specs,
    model_spec_suffix,
    normalize_model_spec,
)

DEFAULT_EXPLORE_PARAMS = get_default_explore_params(DEFAULT_MODEL_SPEC)
DEFAULT_STOP_PARAMS = {
    "theta_stop": 1.5,
    "beta_s": 3.0,
}
DEFAULT_CHOICE_PARAMS = {
    "beta_choice_v": 1.0,
    "beta_choice_u": -0.5,
}
THREAD_LIMIT_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
}


@dataclass(frozen=True)
class FitTask:
    joblib_path: Path
    update_mode: str
    normalization: str
    biases: str
    sigma_prior_mode: str
    sigma_prior_value: float
    command: tuple[str, ...]
    log_path: Path
    expected_exploration_path: Path
    expected_choice_path: Path


@dataclass(frozen=True)
class TaskResult:
    joblib_path: Path
    update_mode: str
    normalization: str
    biases: str
    sigma_prior_mode: str
    sigma_prior_value: float
    returncode: int
    elapsed_seconds: float
    log_path: Path
    status: str


def _print_task_start(prefix: str, **items: object) -> None:
    """并行任务启动时先输出上下文，避免日志里只看到子进程结果。"""
    details = " ".join(f"{key}={value}" for key, value in items.items())
    print(f"[{prefix}] start {details}", flush=True)


def _default_parallel_jobs() -> int:
    """Return a conservative default worker count for batch-parallel objectives."""
    cpu_total = os.cpu_count() or 1
    if cpu_total <= 1:
        return 1
    return 1


def _ensure_output_dir(output_dir: str | Path) -> Path:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _derive_pipeline_prefix(path: str | Path) -> str:
    stem = Path(path).stem
    for suffix in ("_clean", "_merged"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _result_prefix(path: str | Path, optimizer: str) -> str:
    return f"{_derive_pipeline_prefix(path)}_{str(optimizer).lower()}"


def _result_dir(base_output_dir: str | Path, model_spec: dict) -> Path:
    return _ensure_output_dir(base_output_dir) / model_spec_suffix(model_spec)


def _counts_to_dict(series: pd.Series) -> dict[int, int]:
    return {int(key): int(value) for key, value in series.value_counts().sort_index().items()}


def _filter_dataframe(df: pd.DataFrame, trial_filter: str) -> pd.DataFrame:
    if trial_filter == "all":
        filtered = df.copy()
    elif trial_filter == "correct_only":
        filtered = df.loc[df["trial_error"] == 0].copy()
    else:
        raise ValueError(
            f"trial_filter must be 'all' or 'correct_only', got {trial_filter!r}."
        )

    if filtered.empty:
        raise ValueError(f"trial_filter={trial_filter!r} produced an empty trial set.")
    return filtered.reset_index(drop=True)


def _ensure_trial_uid_column(df: pd.DataFrame) -> pd.DataFrame:
    if "trial_uid" in df.columns:
        if df["trial_uid"].isna().any():
            raise ValueError("Column 'trial_uid' contains missing values.")
        if df["trial_uid"].duplicated().any():
            raise ValueError("Column 'trial_uid' must be unique.")
        return df.copy()

    df_with_uid = df.copy().reset_index(drop=True)
    df_with_uid.insert(0, "trial_uid", np.arange(1, len(df_with_uid) + 1, dtype=np.int64))
    return df_with_uid


def _build_metadata(
    df: pd.DataFrame,
    joblib_path: str | Path,
    trial_filter: str,
    seed: int,
    n_restarts: int,
    l: float,
    model_spec: dict,
) -> dict[str, Any]:
    return {
        "source_path": str(Path(joblib_path).resolve()),
        "n_trials": int(len(df)),
        "trial_filter": trial_filter,
        "seed": int(seed),
        "n_restarts": int(n_restarts),
        "l": float(l),
        "n_fixations": int(df["fixation_seq"].map(len).sum()),
        "trial_id_column": "trial_uid",
        "trial_error_counts": _counts_to_dict(df["trial_error"]),
        "condition_counts": _counts_to_dict(df["condition"]),
        "model_spec": normalize_model_spec(model_spec),
    }


def _extract_final_beliefs(trials: list[dict], belief_trajs: list[dict]) -> list[dict]:
    final_beliefs: list[dict] = []
    for trial, traj in zip(trials, belief_trajs, strict=True):
        final_beliefs.append(
            {
                "trial_id": int(trial["trial_id"]),
                "mu": np.asarray(traj["mu_traj"][-1], dtype=np.float64),
                "sigma": np.asarray(traj["sigma_traj"][-1], dtype=np.float64),
                "mu_path": np.asarray(traj["mu_path_traj"][-1], dtype=np.float64),
                "sigma_path": np.asarray(traj["sigma_path_traj"][-1], dtype=np.float64),
            }
        )
    return final_beliefs


def _mean_ll_per_fixation(stage_result: dict[str, Any]) -> float:
    """Return average log-likelihood per exploration fixation."""
    n_fixations = int(stage_result["metadata"]["n_fixations"])
    if n_fixations <= 0:
        raise ValueError(f"n_fixations must be positive, got {n_fixations}.")
    return float(stage_result["ll"]) / float(n_fixations)


def _compute_choice_scaler(
    belief_trajs: list[dict],
    model_spec: dict,
) -> dict[str, np.ndarray] | None:
    spec = normalize_model_spec(model_spec)
    if spec["normalization"] != "global_scaling" or not belief_trajs:
        return None
    mu_stack = np.concatenate(
        [np.asarray(traj["mu_path_traj"][-1], dtype=np.float64) for traj in belief_trajs]
    )
    sigma_stack = np.concatenate(
        [np.asarray(traj["sigma_path_traj"][-1], dtype=np.float64) for traj in belief_trajs]
    )
    return {
        "mean": np.array([mu_stack.mean(), sigma_stack.mean()], dtype=np.float64),
        "std": np.array([mu_stack.std(), sigma_stack.std()], dtype=np.float64),
    }


def load_subject_trials(
    joblib_path: str | Path,
    trial_filter: str = "all",
) -> tuple[list[dict], dict[str, Any]]:
    """读取单个 subject 的 joblib 数据并转换为模型拟合接口所需格式。"""
    path = Path(joblib_path)
    if not path.exists():
        raise FileNotFoundError(f"找不到数据文件: {path}")

    df = joblib.load(path)
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"joblib 文件必须包含 DataFrame，当前得到 {type(df).__name__}")
    df = _ensure_trial_uid_column(df)

    filtered = _filter_dataframe(df, trial_filter)
    trials: list[dict] = []
    for row in filtered.itertuples(index=False):
        node_rewards = np.asarray(row.node_rewards, dtype=np.float64)
        fixation_seq = [int(node) for node in row.fixation_seq]
        chosen_path = tuple(int(node) for node in row.chosen_path)
        trials.append(
            {
                "trial_id": int(row.trial_uid),
                "node_rewards": node_rewards,
                "fixation_seq": fixation_seq,
                "chosen_path": chosen_path,
            }
        )

    metadata = {
        "source_path": str(path.resolve()),
        "n_trials": int(len(filtered)),
        "trial_filter": trial_filter,
        "trial_id_column": "trial_uid",
        "trial_error_counts": _counts_to_dict(filtered["trial_error"]),
        "condition_counts": _counts_to_dict(filtered["condition"]),
    }
    return trials, metadata


def parse_biases(biases_text: str) -> tuple[str, ...]:
    """Parse comma-separated side/switch/class specification."""
    text = str(biases_text).strip().lower()
    if text in {"", "none"}:
        return ()
    tokens = [token.strip() for token in text.split(",") if token.strip()]
    dedup: list[str] = []
    for token in tokens:
        if token not in dedup:
            dedup.append(token)
    return tuple(dedup)


def parse_csv_values(value: str, label: str) -> list[str]:
    values = [part.strip() for part in str(value).split(",") if part.strip()]
    if not values:
        raise ValueError(f"At least one {label} must be provided.")
    return values


def parse_choice_values(value: str, valid_values: tuple[str, ...], label: str) -> list[str]:
    values = parse_csv_values(value, label)
    invalid = [item for item in values if item not in valid_values]
    if invalid:
        raise ValueError(
            f"Invalid {label}: {','.join(invalid)}. Valid values are: {','.join(valid_values)}."
        )
    return values


def parse_bias_specs(value: str) -> list[str]:
    specs = [part.strip() for part in str(value).split(";") if part.strip()]
    if not specs:
        raise ValueError("At least one bias specification must be provided.")
    return specs


def parse_joblib_paths(value: str | Path) -> list[Path]:
    raw = str(value)
    return [Path(item).expanduser() for item in parse_csv_values(raw, "joblib_path")]


def _safe_joblib_stem(path: str | Path) -> str:
    return Path(path).stem.replace("/", "_").replace("\\", "_")


def expected_output_paths(
    joblib_path: str | Path,
    output_dir: str | Path,
    optimizer: str,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
) -> tuple[Path, Path]:
    spec = normalize_model_spec(
        {
            "update_mode": update_mode,
            "normalization": normalization,
            "enabled_biases": parse_biases(biases),
            "sigma_prior_mode": sigma_prior_mode,
            "sigma_prior_value": sigma_prior_value,
        }
    )
    result_dir = Path(output_dir) / model_spec_suffix(spec)
    prefix = _result_prefix(joblib_path, optimizer)
    return (
        result_dir / f"{prefix}_exploration_params.joblib",
        result_dir / f"{prefix}_choice_params.joblib",
    )


def build_fit_command(
    script_path: str | Path,
    joblib_path: str | Path,
    output_dir: str | Path,
    trial_filter: str,
    n_restarts: int,
    seed: int,
    l: float,
    backend: str,
    optimizer: str,
    biases: str,
    update_mode: str,
    normalization: str,
    sigma_prior_mode: str,
    sigma_prior_value: float | None,
    verbose: bool,
) -> tuple[str, ...]:
    command = [
        sys.executable,
        str(Path(script_path)),
        "--joblib-path",
        str(Path(joblib_path)),
        "--output-dir",
        str(Path(output_dir)),
        "--trial-filter",
        str(trial_filter),
        "--n-restarts",
        str(int(n_restarts)),
        "--seed",
        str(int(seed)),
        "--l",
        str(float(l)),
        "--backend",
        str(backend),
        "--optimizer",
        str(optimizer),
        "--n-jobs",
        "1",
        "--update-mode",
        str(update_mode),
        "--normalization",
        str(normalization),
        "--biases",
        str(biases),
        "--sigma-prior-mode",
        str(sigma_prior_mode),
    ]
    if sigma_prior_value is not None:
        command.extend(["--sigma-prior", str(float(sigma_prior_value))])
    if verbose:
        command.append("--verbose")
    return tuple(command)


def _limited_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(THREAD_LIMIT_ENV)
    return env


def default_max_workers(n_tasks: int) -> int:
    cpu_count = os.cpu_count() or 1
    return max(1, min(int(n_tasks), max(1, cpu_count // 2)))


def _safe_log_stem(
    joblib_path: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
) -> str:
    sigma_label = (
        f"spf-{float(sigma_prior_value)}" if sigma_prior_mode == "fixed" else str(sigma_prior_mode)
    )
    return (
        f"{_safe_joblib_stem(joblib_path)}__{update_mode}__{normalization}__"
        f"{str(biases).replace(',', '-').replace(';', '-')}__{sigma_label}"
    )


def expand_tasks(
    joblib_paths: list[Path],
    output_dir: str | Path,
    trial_filter: str,
    n_restarts: int,
    seed: int,
    l: float,
    backend: str,
    optimizer: str,
    update_modes: list[str],
    normalizations: list[str],
    bias_specs: list[str],
    sigma_prior_modes: list[str],
    sigma_prior_value: float | None,
    verbose: bool,
    script_path: str | Path | None = None,
) -> list[FitTask]:
    script = Path(script_path) if script_path is not None else Path(__file__)
    logs_dir = Path(output_dir) / "logs"
    tasks: list[FitTask] = []
    for path in joblib_paths:
        for update_mode in update_modes:
            for normalization in normalizations:
                for biases in bias_specs:
                    base_spec = {
                        "update_mode": update_mode,
                        "normalization": normalization,
                        "enabled_biases": parse_biases(biases),
                    }
                    for sigma_spec in [
                        spec
                        for sigma_mode in sigma_prior_modes
                        for spec in expand_sigma_prior_model_specs(
                            base_spec,
                            sigma_prior_mode=sigma_mode,
                            sigma_prior_value=sigma_prior_value,
                        )
                    ]:
                        sigma_mode = str(sigma_spec["sigma_prior_mode"])
                        sigma_value = float(sigma_spec["sigma_prior_value"])
                        exploration_path, choice_path = expected_output_paths(
                            path,
                            output_dir,
                            optimizer,
                            update_mode,
                            normalization,
                            biases,
                            sigma_mode,
                            sigma_value,
                        )
                        log_path = logs_dir / (
                            _safe_log_stem(
                                path,
                                update_mode,
                                normalization,
                                biases,
                                sigma_mode,
                                sigma_value,
                            )
                            + ".log"
                        )
                        tasks.append(
                            FitTask(
                                joblib_path=Path(path),
                                update_mode=update_mode,
                                normalization=normalization,
                                biases=biases,
                                sigma_prior_mode=sigma_mode,
                                sigma_prior_value=sigma_value,
                                command=build_fit_command(
                                    script,
                                    path,
                                    output_dir,
                                    trial_filter,
                                    n_restarts,
                                    seed,
                                    l,
                                    backend,
                                    optimizer,
                                    biases,
                                    update_mode,
                                    normalization,
                                    sigma_mode,
                                    sigma_value,
                                    verbose,
                                ),
                                log_path=log_path,
                                expected_exploration_path=exploration_path,
                                expected_choice_path=choice_path,
                            )
                        )
    return tasks


def task_outputs_exist(task: FitTask) -> bool:
    return task.expected_exploration_path.exists() and task.expected_choice_path.exists()


def run_task(task: FitTask) -> TaskResult:
    task.log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    _print_task_start(
        "fit-grid",
        joblib_path=task.joblib_path,
        update_mode=task.update_mode,
        normalization=task.normalization,
        biases=task.biases,
        sigma_prior_mode=task.sigma_prior_mode,
        sigma_prior_value=task.sigma_prior_value,
    )
    with task.log_path.open("w", encoding="utf-8") as log_file:
        log_file.write("$ " + " ".join(shlex.quote(part) for part in task.command) + "\n\n")
        log_file.flush()
        completed = subprocess.run(
            task.command,
            cwd=PROJECT_ROOT,
            env=_limited_env(),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return TaskResult(
        joblib_path=task.joblib_path,
        update_mode=task.update_mode,
        normalization=task.normalization,
        biases=task.biases,
        sigma_prior_mode=task.sigma_prior_mode,
        sigma_prior_value=task.sigma_prior_value,
        returncode=int(completed.returncode),
        elapsed_seconds=float(time.perf_counter() - start),
        log_path=task.log_path,
        status="ok" if completed.returncode == 0 else "failed",
    )


def write_summary(results: list[TaskResult], summary_path: str | Path) -> Path:
    path = Path(summary_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "joblib_path",
                "update_mode",
                "normalization",
                "biases",
                "sigma_prior_mode",
                "sigma_prior_value",
                "status",
                "returncode",
                "elapsed_seconds",
                "log_path",
            ],
        )
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "joblib_path": str(result.joblib_path),
                    "update_mode": result.update_mode,
                    "normalization": result.normalization,
                    "biases": result.biases,
                    "sigma_prior_mode": result.sigma_prior_mode,
                    "sigma_prior_value": f"{result.sigma_prior_value:.6f}",
                    "status": result.status,
                    "returncode": result.returncode,
                    "elapsed_seconds": f"{result.elapsed_seconds:.6f}",
                    "log_path": str(result.log_path),
                }
            )
    return path


def run_grid(
    tasks: list[FitTask],
    max_workers: int | None,
    dry_run: bool,
    skip_existing: bool,
    summary_path: str | Path,
) -> int:
    results: list[TaskResult] = []
    runnable: list[FitTask] = []
    for task in tasks:
        if skip_existing and task_outputs_exist(task):
            results.append(
                TaskResult(
                    joblib_path=task.joblib_path,
                    update_mode=task.update_mode,
                    normalization=task.normalization,
                    biases=task.biases,
                    sigma_prior_mode=task.sigma_prior_mode,
                    sigma_prior_value=task.sigma_prior_value,
                    returncode=0,
                    elapsed_seconds=0.0,
                    log_path=task.log_path,
                    status="skipped",
                )
            )
            continue
        if dry_run:
            print(" ".join(shlex.quote(part) for part in task.command))
            results.append(
                TaskResult(
                    joblib_path=task.joblib_path,
                    update_mode=task.update_mode,
                    normalization=task.normalization,
                    biases=task.biases,
                    sigma_prior_mode=task.sigma_prior_mode,
                    sigma_prior_value=task.sigma_prior_value,
                    returncode=0,
                    elapsed_seconds=0.0,
                    log_path=task.log_path,
                    status="dry_run",
                )
            )
            continue
        runnable.append(task)

    if runnable:
        workers = int(max_workers) if max_workers is not None else default_max_workers(len(runnable))
        workers = max(1, min(workers, len(runnable)))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(run_task, task): task for task in runnable}
            for future in as_completed(futures):
                results.append(future.result())

    results.sort(
        key=lambda item: (
            str(item.joblib_path),
            item.update_mode,
            item.normalization,
            item.biases,
            item.sigma_prior_mode,
            item.sigma_prior_value,
        )
    )
    write_summary(results, summary_path)
    print(
        "joblib_path\tupdate_mode\tnormalization\tbiases\t"
        "sigma_prior_mode\tsigma_prior_value\tstatus\treturncode\telapsed_seconds\tlog_path"
    )
    for result in results:
        print(
            f"{result.joblib_path}\t{result.update_mode}\t{result.normalization}\t{result.biases}\t"
            f"{result.sigma_prior_mode}\t{result.sigma_prior_value:.6f}\t{result.status}\t"
            f"{result.returncode}\t{result.elapsed_seconds:.3f}\t{result.log_path}"
        )
    failed = [result for result in results if result.returncode != 0]
    if failed:
        print("\nFailed tasks:")
        for result in failed:
            print(
                f"{result.joblib_path} {result.update_mode} {result.normalization} "
                f"biases={result.biases} sigma_prior={result.sigma_prior_mode}:{result.sigma_prior_value} "
                f"log={result.log_path}"
            )
        return 1
    return 0


def fit_exploration_stage(
    joblib_path: str | Path,
    output_dir: str | Path,
    init_explore_params: dict[str, float],
    n_restarts: int = 10,
    seed: int = 0,
    trial_filter: str = "all",
    l: float = 1.0,
    verbose: bool = False,
    optimizer: str = "lbfgsb",
    backend: str = "numba",
    n_jobs: int = 1,
    model_spec: dict | None = None,
) -> dict[str, Any]:
    """拟合 exploration 阶段，并保存参数与完整/最终 belief。"""
    if float(l) != 1.0:
        raise ValueError(f"Exploration geometry scale is fixed at l=1.0, got {l}.")
    spec = normalize_model_spec(model_spec)
    stage_start = time.perf_counter()
    trials, _ = load_subject_trials(joblib_path, trial_filter=trial_filter)
    df = _filter_dataframe(_ensure_trial_uid_column(joblib.load(Path(joblib_path))), trial_filter)
    metadata = _build_metadata(df, joblib_path, trial_filter, seed, n_restarts, l, spec)
    geom = build_geometry(l=l)
    explore_keys = get_explore_keys(spec)
    params = {key: float(init_explore_params[key]) for key in explore_keys}
    metadata["backend"] = backend
    metadata["n_jobs"] = int(n_jobs)
    metadata["optimizer"] = str(optimizer)

    print(
        f"[exploration] start optimizer={optimizer} backend={backend} n_jobs={n_jobs} "
        f"n_trials={metadata['n_trials']} n_restarts={n_restarts} model_spec={spec}"
    )

    best_params, best_ll = fit_exploration(
        trials=trials,
        geom=geom,
        init_explore_params=params,
        model_spec=spec,
        n_restarts=n_restarts,
        seed=seed,
        verbose=verbose,
        optimizer=optimizer,
        backend=backend,
        n_jobs=n_jobs,
    )
    belief_trajs, exploration_scaler = compute_belief_trajectories(
        best_params,
        trials,
        geom,
        model_spec=spec,
    )
    final_beliefs = _extract_final_beliefs(trials, belief_trajs)
    elapsed_seconds = float(time.perf_counter() - stage_start)

    output_path = _result_dir(output_dir, spec)
    output_prefix = _result_prefix(joblib_path, optimizer)
    param_payload = {
        "stage": "exploration",
        "params": best_params,
        "ll": float(best_ll),
        "elapsed_seconds": elapsed_seconds,
        "metadata": metadata,
        "exploration_scaler": exploration_scaler,
    }
    belief_payload = {
        "belief_trajs": belief_trajs,
        "final_beliefs": final_beliefs,
        "trial_ids": [int(trial["trial_id"]) for trial in trials],
        "elapsed_seconds": elapsed_seconds,
        "metadata": metadata,
        "exploration_scaler": exploration_scaler,
    }

    output_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(param_payload, output_path / f"{output_prefix}_exploration_params.joblib", compress=3)
    joblib.dump(belief_payload, output_path / f"{output_prefix}_exploration_belief.joblib", compress=3)
    print(f"[exploration] done ll={best_ll:.6f} elapsed_seconds={elapsed_seconds:.3f}")
    return param_payload


def fit_stopping_stage(
    joblib_path: str | Path,
    output_dir: str | Path,
    init_stop_params: dict[str, float],
    n_restarts: int = 10,
    seed: int = 0,
    trial_filter: str = "all",
    belief_path: str | Path | None = None,
    verbose: bool = False,
    optimizer: str = "lbfgsb",
    backend: str = "numba",
    n_jobs: int = 1,
    model_spec: dict | None = None,
) -> dict[str, Any]:
    """在 exploration 保存的 belief 上拟合 stopping 阶段。"""
    spec = normalize_model_spec(model_spec)
    stage_start = time.perf_counter()
    df = _filter_dataframe(_ensure_trial_uid_column(joblib.load(Path(joblib_path))), trial_filter)

    output_path = _result_dir(output_dir, spec)
    output_prefix = _result_prefix(joblib_path, optimizer)
    belief_file = (
        Path(belief_path)
        if belief_path is not None
        else output_path / f"{output_prefix}_exploration_belief.joblib"
    )
    if not belief_file.exists():
        raise FileNotFoundError(f"找不到 exploration belief 文件: {belief_file}")

    belief_payload = joblib.load(belief_file)
    belief_trajs = belief_payload.get("belief_trajs")
    if not isinstance(belief_trajs, list):
        raise ValueError("exploration_belief.joblib 中缺少合法的 belief_trajs 列表。")

    metadata = _build_metadata(df, joblib_path, trial_filter, seed, n_restarts, l=1.0, model_spec=spec)
    metadata["backend"] = backend
    metadata["n_jobs"] = int(n_jobs)
    metadata["optimizer"] = str(optimizer)

    print(
        f"[stopping] start optimizer={optimizer} backend={backend} n_jobs={n_jobs} "
        f"n_trials={metadata['n_trials']} n_restarts={n_restarts} model_spec={spec}"
    )

    params = {key: float(init_stop_params[key]) for key in STOP_KEYS}
    best_params, best_ll = fit_stopping(
        belief_trajs=belief_trajs,
        init_stop_params=params,
        n_restarts=n_restarts,
        seed=seed,
        verbose=verbose,
        optimizer=optimizer,
        backend=backend,
        n_jobs=n_jobs,
    )
    elapsed_seconds = float(time.perf_counter() - stage_start)

    payload = {
        "stage": "stopping",
        "params": best_params,
        "ll": float(best_ll),
        "elapsed_seconds": elapsed_seconds,
        "metadata": metadata,
    }
    output_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, output_path / f"{output_prefix}_stopping_params.joblib", compress=3)
    print(f"[stopping] done ll={best_ll:.6f} elapsed_seconds={elapsed_seconds:.3f}")
    return payload


def fit_choice_stage(
    joblib_path: str | Path,
    output_dir: str | Path,
    init_choice_params: dict[str, float],
    n_restarts: int = 10,
    seed: int = 0,
    trial_filter: str = "all",
    belief_path: str | Path | None = None,
    l: float = 1.0,
    verbose: bool = False,
    optimizer: str = "lbfgsb",
    backend: str = "numba",
    n_jobs: int = 1,
    model_spec: dict | None = None,
) -> dict[str, Any]:
    """在 exploration 保存的终止 belief 上拟合 choice 阶段。"""
    if float(l) != 1.0:
        raise ValueError(f"Geometry scale is fixed at l=1.0, got {l}.")
    spec = normalize_model_spec(model_spec)
    stage_start = time.perf_counter()
    trials, _ = load_subject_trials(joblib_path, trial_filter=trial_filter)
    df = _filter_dataframe(_ensure_trial_uid_column(joblib.load(Path(joblib_path))), trial_filter)
    metadata = _build_metadata(df, joblib_path, trial_filter, seed, n_restarts, l, spec)
    geom = build_geometry(l=l)
    metadata["backend"] = backend
    metadata["n_jobs"] = int(n_jobs)
    metadata["optimizer"] = str(optimizer)

    print(
        f"[choice] start optimizer={optimizer} backend={backend} n_jobs={n_jobs} "
        f"n_trials={metadata['n_trials']} n_restarts={n_restarts} model_spec={spec}"
    )

    output_path = _result_dir(output_dir, spec)
    output_prefix = _result_prefix(joblib_path, optimizer)
    belief_file = (
        Path(belief_path)
        if belief_path is not None
        else output_path / f"{output_prefix}_exploration_belief.joblib"
    )
    if not belief_file.exists():
        raise FileNotFoundError(f"找不到 exploration belief 文件: {belief_file}")

    belief_payload = joblib.load(belief_file)
    belief_trajs = belief_payload.get("belief_trajs")
    if not isinstance(belief_trajs, list):
        raise ValueError("exploration_belief.joblib 中缺少合法的 belief_trajs 列表。")

    params = {key: float(init_choice_params[key]) for key in CHOICE_KEYS}
    best_params, best_ll = fit_choice(
        trials=trials,
        belief_trajs=belief_trajs,
        geom=geom,
        init_choice_params=params,
        model_spec=spec,
        n_restarts=n_restarts,
        seed=seed,
        verbose=verbose,
        optimizer=optimizer,
        backend=backend,
        n_jobs=n_jobs,
    )
    elapsed_seconds = float(time.perf_counter() - stage_start)
    choice_scaler = _compute_choice_scaler(belief_trajs, spec)

    payload = {
        "stage": "choice",
        "params": best_params,
        "ll": float(best_ll),
        "elapsed_seconds": elapsed_seconds,
        "metadata": metadata,
        "choice_scaler": choice_scaler,
    }
    output_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, output_path / f"{output_prefix}_choice_params.joblib", compress=3)
    print(f"[choice] done ll={best_ll:.6f} elapsed_seconds={elapsed_seconds:.3f}")
    return payload


def _build_parser() -> argparse.ArgumentParser:
    default_n_jobs = _default_parallel_jobs()
    # 这里同时兼容单 subject 直跑和多 joblib 网格批处理。
    parser = argparse.ArgumentParser(description="Single-subject staged fitting entry point.")
    parser.add_argument(
        "--joblib-path",
        "--joblib-paths",
        dest="joblib_paths",
        type=str,
        default=str(PROJECT_ROOT / "data" / "Xixi_clean.joblib"),
        help=(
            "One joblib path, or comma-separated joblib paths for grid execution."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "subject_fit",
        help="Directory for fitted parameter and belief outputs.",
    )
    parser.add_argument(
        "--trial-filter",
        choices=("all", "correct_only"),
        default="all",
        help="Which trials to include during fitting.",
    )
    parser.add_argument(
        "--n-restarts",
        type=int,
        default=3,
        help="Number of random restarts for optimizer='lbfgsb'.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--l",
        type=float,
        default=1.0,
        help="Geometry scale; fixed to 1.0 in the current model.",
    )
    parser.add_argument(
        "--backend",
        choices=("numba",),
        default="numba",
        help="Objective backend.",
    )
    parser.add_argument(
        "--optimizer",
        choices=OPTIMIZER_CHOICES,
        default="de_lbfgsb",
        help="Optimizer used by the fitting stages.(lbfgsb, de, de_lbfgsb, cmaes)",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=default_n_jobs,
        help=f"Parallel worker count for batched objectives; default {default_n_jobs}.",
    )
    parser.add_argument(
        "--update-mode",
        type=str,
        default="single",
        help="Exploration update parameterization.",
    )
    parser.add_argument(
        "--normalization",
        type=str,
        default="raw",
        help="Normalization used for continuous regressors.",
    )
    parser.add_argument(
        "--biases",
        type=str,
        default="side,switch,class",
        help="Comma-separated subset of side,switch,class, or 'none'.",
    )
    parser.add_argument(
        "--sigma-prior-mode",
        choices=("learn", "fixed", "both"),
        default="learn",
        help="Whether to learn sigma_prior, fix it, or run both settings.",
    )
    parser.add_argument(
        "--sigma-prior",
        type=float,
        default=None,
        help="Fixed sigma_prior value used when sigma_prior_mode includes 'fixed'.",
    )
    parser.add_argument(
        "--verbose",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether to print optimizer progress.",
    )
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--summary-path", type=Path, default=None)
    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    try:
        joblib_paths = parse_joblib_paths(args.joblib_paths)
        update_modes = parse_choice_values(
            args.update_mode,
            ("single", "init_sigma", "separate"),
            "update_mode",
        )
        normalizations = parse_choice_values(
            args.normalization,
            ("raw", "global_scaling", "stepwise_zscore"),
            "normalization",
        )
        bias_specs = parse_bias_specs(args.biases)
        sigma_prior_modes = parse_choice_values(
            args.sigma_prior_mode,
            ("learn", "fixed", "both"),
            "sigma_prior_mode",
        )
        sigma_prior_value = args.sigma_prior
        if sigma_prior_value is None and any(mode in {"fixed", "both"} for mode in sigma_prior_modes):
            parser.error("--sigma-prior is required when sigma_prior_mode includes fixed or both.")
    except ValueError as exc:
        parser.error(str(exc))
    tasks = expand_tasks(
        joblib_paths=joblib_paths,
        output_dir=args.output_dir,
        trial_filter=args.trial_filter,
        n_restarts=args.n_restarts,
        seed=args.seed,
        l=args.l,
        backend=args.backend,
        optimizer=args.optimizer,
        update_modes=update_modes,
        normalizations=normalizations,
        bias_specs=bias_specs,
        sigma_prior_modes=sigma_prior_modes,
        sigma_prior_value=sigma_prior_value,
        verbose=bool(args.verbose),
    )
    summary_path = args.summary_path or Path(args.output_dir) / "fit_subject_stages_summary.csv"
    if len(tasks) != 1 or args.dry_run:
        return run_grid(
            tasks=tasks,
            max_workers=args.max_workers,
            dry_run=bool(args.dry_run),
            skip_existing=False,
            summary_path=summary_path,
        )

    task = tasks[0]
    total_start = time.perf_counter()

    model_spec = normalize_model_spec(
        {
            "update_mode": task.update_mode,
            "normalization": task.normalization,
            "enabled_biases": parse_biases(task.biases),
            "sigma_prior_mode": task.sigma_prior_mode,
            "sigma_prior_value": task.sigma_prior_value,
        }
    )

    print(
        f"[config] optimizer={args.optimizer} backend={args.backend} "
        f"n_jobs={args.n_jobs} verbose={args.verbose} "
        f"trial_filter={args.trial_filter} n_restarts={args.n_restarts} "
        f"seed={args.seed} l={args.l} model_spec={model_spec}"
    )

    default_explore_params = get_default_explore_params(model_spec)
    exploration_result = fit_exploration_stage(
        joblib_path=task.joblib_path,
        output_dir=args.output_dir,
        init_explore_params=default_explore_params,
        n_restarts=args.n_restarts,
        seed=args.seed,
        trial_filter=args.trial_filter,
        l=args.l,
        verbose=args.verbose,
        optimizer=args.optimizer,
        backend=args.backend,
        n_jobs=args.n_jobs,
        model_spec=model_spec,
    )
    print("Exploration total LL:", exploration_result["ll"])
    print("Exploration mean LL per fixation:", _mean_ll_per_fixation(exploration_result))
    print("Exploration elapsed_seconds:", exploration_result["elapsed_seconds"])

    choice_result = fit_choice_stage(
        joblib_path=task.joblib_path,
        output_dir=args.output_dir,
        init_choice_params=DEFAULT_CHOICE_PARAMS,
        n_restarts=args.n_restarts,
        seed=args.seed,
        trial_filter=args.trial_filter,
        belief_path=None,
        l=args.l,
        verbose=args.verbose,
        optimizer=args.optimizer,
        backend=args.backend,
        n_jobs=args.n_jobs,
        model_spec=model_spec,
    )
    print("Choice total LL:", choice_result["ll"])
    total_elapsed = float(time.perf_counter() - total_start)
    print("Total elapsed_seconds:", total_elapsed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
