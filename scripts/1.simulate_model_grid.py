from __future__ import annotations

import argparse
import csv
import os
import shlex
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
import sys
import types
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if __name__ not in sys.modules:
    sys.modules[__name__] = types.ModuleType(__name__)
sys.modules[__name__].__dict__.update(globals())

from model.core import (  # noqa: E402
    bayesian_update,
    build_choice_continuous_regressors,
    build_exploration_continuous_regressors,
    choice_prob,
    compute_path_stats,
    fixation_prob,
)
from model.forward import _get_update_params, init_belief  # noqa: E402
from model.geometry import build_geometry  # noqa: E402
from model.utils import (  # noqa: E402
    model_spec_suffix,
    normalize_model_spec,
    zscore_matrix_columns,
)


DATA_DIR = PROJECT_ROOT / "data"
SIMULATION_DIR = PROJECT_ROOT / "data" / "simulation"
DEFAULT_CHOICE_PARAMS = {"beta_choice_v": 4.0, "beta_choice_u": -2}
THREAD_LIMIT_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
}


def default_simulation_explore_params(model_spec: dict) -> dict[str, float]:
    """仿真专用 exploration 参数；用户需要改生成模型时只改这里。

    这些数值不再从 `model.fit` 读取，避免“拟合默认初值”和“仿真真实参数”
    被隐式绑定。返回键必须覆盖当前 model_spec 下前向计算会用到的参数。
    """
    spec = normalize_model_spec(model_spec)
    params: dict[str, float] = {
        "mu_prior": 3.5,    # matches model.batch.EXPLORE_FIXED_MU_PRIOR
        "sigma_prior": 10.0,
        "beta_v": 2.0,
        "beta_u": 4,
        "beta_d": 0.5,
    }

    if spec["update_mode"] == "single":
        params.update(
            {
                "sigma_min": 2,
                "alpha_obs": 2,
            }
        )
    elif spec["update_mode"] == "init_sigma":
        params.update(
            {
                "sigma_min_init": 1,
                "sigma_min_explore": 2,
                "alpha_obs": 2.0,
            }
        )
    else:
        params.update(
            {
                "sigma_min_init": 1,
                "alpha_obs_init": 2,
                "sigma_min_explore": 2,
                "alpha_obs_explore": 2.5,
            }
        )

    enabled_biases = set(spec["enabled_biases"])
    if "side" in enabled_biases:
        params["beta_side"] = 0.3
    if "switch" in enabled_biases:
        params["beta_switch"] = -0.8
    if "class" in enabled_biases:
        params["beta_class1"] = 2.1
        params["beta_class2"] = 1.4
        params["beta_class3"] = 1.0
    return params


@dataclass(frozen=True)
class SimulationTask:
    dataset: str
    update_mode: str
    normalization: str
    biases: str
    exploration_length: int
    seed: int
    command: tuple[str, ...]
    log_path: Path
    data_path: Path
    metadata_path: Path


@dataclass(frozen=True)
class TaskResult:
    dataset: str
    update_mode: str
    normalization: str
    biases: str
    returncode: int
    elapsed_seconds: float
    log_path: Path
    status: str


def _print_task_start(prefix: str, **items: object) -> None:
    """并行任务启动时打印上下文，便于排查卡住的是哪一组参数。"""
    details = " ".join(f"{key}={value}" for key, value in items.items())
    print(f"[{prefix}] start {details}", flush=True)


def _normalize_dataset_name(dataset: str) -> str:
    name = str(dataset).strip()
    if not name:
        raise ValueError("Dataset names must not be empty.")
    if name.endswith("_clean.joblib"):
        name = name[: -len("_clean.joblib")]
    elif name.endswith(".joblib"):
        name = name[: -len(".joblib")]
    if name.endswith("_clean"):
        name = name[: -len("_clean")]
    return name


def parse_csv_values(value: str, label: str) -> list[str]:
    values = [part.strip() for part in str(value).split(",") if part.strip()]
    if not values:
        raise ValueError(f"At least one {label} must be provided.")
    return values


def parse_datasets(datasets: str) -> list[str]:
    return [_normalize_dataset_name(item) for item in parse_csv_values(datasets, "dataset")]


def parse_choice_list(value: str, valid_values: tuple[str, ...], label: str) -> list[str]:
    choices = parse_csv_values(value, label)
    invalid = [choice for choice in choices if choice not in valid_values]
    if invalid:
        raise ValueError(
            f"Invalid {label}: {','.join(invalid)}. Valid values are: {','.join(valid_values)}."
        )
    return choices


def parse_bias_specs(value: str) -> list[str]:
    specs = [part.strip() for part in str(value).split(";") if part.strip()]
    if not specs:
        raise ValueError("At least one bias specification must be provided.")
    return specs


def parse_exploration_lengths(lengths: str, datasets: list[str]) -> dict[str, int]:
    raw_values = [int(item) for item in parse_csv_values(lengths, "exploration_length")]
    if any(value < 0 for value in raw_values):
        raise ValueError("exploration lengths must be non-negative.")
    if len(raw_values) == 1:
        return {dataset: int(raw_values[0]) for dataset in datasets}
    if len(raw_values) != len(datasets):
        raise ValueError(
            "--exploration-lengths must contain either one value or one value per dataset."
        )
    return {dataset: int(value) for dataset, value in zip(datasets, raw_values, strict=True)}


def parse_biases(biases_text: str) -> tuple[str, ...]:
    text = str(biases_text).strip().lower()
    if text in {"", "none"}:
        return ()
    tokens = [token.strip() for token in text.split(",") if token.strip()]
    dedup: list[str] = []
    for token in tokens:
        if token not in dedup:
            dedup.append(token)
    return tuple(dedup)


def resolve_source_path(dataset: str, data_dir: str | Path) -> Path:
    path = Path(data_dir) / f"{_normalize_dataset_name(dataset)}_clean.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Could not find source clean joblib: {path}")
    return path


def _ensure_trial_uid_column(df: pd.DataFrame) -> pd.DataFrame:
    if "trial_uid" in df.columns:
        return df.copy()
    out = df.copy().reset_index(drop=True)
    out.insert(0, "trial_uid", np.arange(1, len(out) + 1, dtype=np.int64))
    return out


def get_simulation_params(dataset: str, model_spec: dict) -> tuple[dict[str, float], dict[str, float]]:
    """Edit this function to set simulation parameters for each dataset/model."""
    spec = normalize_model_spec(model_spec)
    explore_params = default_simulation_explore_params(spec)

    # Manual tuning examples:
    # if dataset == "Yaya_mask" and spec["update_mode"] == "separate":
    #     explore_params["beta_u"] = 2.0
    #     explore_params["beta_v"] = 0.5
    choice_params = dict(DEFAULT_CHOICE_PARAMS)
    return explore_params, choice_params


def _choice_index_to_path(chosen_idx: int, legal_paths: Iterable[tuple[int, int, int]]) -> tuple[int, int, int]:
    return tuple(int(node) for node in list(legal_paths)[int(chosen_idx)])


def simulate_trial_fixed_length(
    node_rewards: np.ndarray,
    explore_params: dict[str, float],
    choice_params: dict[str, float],
    geom: dict,
    model_spec: dict,
    exploration_length: int,
    rng: np.random.Generator,
    normalization_stats: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    spec = normalize_model_spec(model_spec)
    if spec["normalization"] == "global_scaling" and normalization_stats is None:
        raise ValueError("global_scaling simulation requires normalization_stats.")
    if exploration_length < 0:
        raise ValueError("exploration_length must be non-negative.")

    dist_matrix = np.asarray(geom["dist_matrix"], dtype=np.float64)
    path_indices = np.asarray(geom["path_indices"], dtype=np.int64)
    side_left_mask = np.asarray(geom["side_left_mask"], dtype=np.float64)
    position_class_index = np.asarray(geom["position_class_index"], dtype=np.int64)

    mu, sigma = init_belief(node_rewards, dist_matrix, explore_params, spec)
    sigma_min_explore, alpha_obs_explore = _get_update_params(explore_params, "explore", spec)
    current_fixation = 0
    fixation_seq: list[int] = []
    fix_prob_seq: list[np.ndarray] = []
    raw_exploration_features: list[np.ndarray] = []

    for _ in range(int(exploration_length)):
        raw_features = build_exploration_continuous_regressors(
            mu,
            sigma,
            current_fixation,
            dist_matrix,
        )
        raw_exploration_features.append(raw_features)
        prob = fixation_prob(
            mu,
            sigma,
            current_fixation,
            dist_matrix,
            side_left_mask,
            position_class_index,
            float(explore_params["beta_v"]),
            float(explore_params["beta_u"]),
            float(explore_params["beta_d"]),
            float(explore_params.get("beta_side", 0.0)),
            float(explore_params.get("beta_switch", 0.0)),
            float(explore_params.get("beta_class1", 0.0)),
            float(explore_params.get("beta_class2", 0.0)),
            float(explore_params.get("beta_class3", 0.0)),
            model_spec=spec,
            global_mean=None if normalization_stats is None else normalization_stats.get("exploration_mean"),
            global_std=None if normalization_stats is None else normalization_stats.get("exploration_std"),
        )
        fixation_node = int(rng.choice(14, p=prob)) + 1
        fixation_seq.append(fixation_node)
        fix_prob_seq.append(prob)
        mu, sigma = bayesian_update(
            mu,
            sigma,
            fixation_node,
            node_rewards,
            dist_matrix,
            sigma_min_explore,
            alpha_obs_explore,
        )
        current_fixation = fixation_node

    mu_path, sigma_path = compute_path_stats(mu, sigma, path_indices)
    raw_choice_features = build_choice_continuous_regressors(mu_path, sigma_path)
    choice_probs = choice_prob(
        mu_path,
        sigma_path,
        float(choice_params["beta_choice_v"]),
        float(choice_params["beta_choice_u"]),
        model_spec=spec,
        global_mean=None if normalization_stats is None else normalization_stats.get("choice_mean"),
        global_std=None if normalization_stats is None else normalization_stats.get("choice_std"),
    )
    chosen_idx = int(rng.choice(8, p=choice_probs))
    return {
        "fixation_seq": fixation_seq,
        "chosen_path": _choice_index_to_path(chosen_idx, geom["legal_paths"]),
        "choice_index": chosen_idx,
        "fix_prob_seq": fix_prob_seq,
        "choice_probs": choice_probs,
        "raw_exploration_features": raw_exploration_features,
        "raw_choice_features": raw_choice_features,
        "final_mu_path": mu_path,
        "final_sigma_path": sigma_path,
    }


def _compute_normalization_stats(pilot_results: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    exploration_rows = [
        features.reshape(-1, 3)
        for result in pilot_results
        for features in result["raw_exploration_features"]
    ]
    if exploration_rows:
        _, exploration_mean, exploration_std = zscore_matrix_columns(np.vstack(exploration_rows))
    else:
        exploration_mean = np.zeros(3, dtype=np.float64)
        exploration_std = np.ones(3, dtype=np.float64)
    choice_rows = [np.asarray(result["raw_choice_features"], dtype=np.float64) for result in pilot_results]
    _, choice_mean, choice_std = zscore_matrix_columns(np.vstack(choice_rows))
    return {
        "exploration_mean": exploration_mean,
        "exploration_std": exploration_std,
        "choice_mean": choice_mean,
        "choice_std": choice_std,
    }


def simulate_dataframe(
    df: pd.DataFrame,
    dataset: str,
    explore_params: dict[str, float],
    choice_params: dict[str, float],
    model_spec: dict,
    exploration_length: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    source = _ensure_trial_uid_column(df)
    spec = normalize_model_spec(model_spec)
    geom = build_geometry(l=1.0)
    rng = np.random.default_rng(seed)

    normalization_stats = None
    if spec["normalization"] == "global_scaling":
        # 先用 raw 轨迹跑一遍，收集全局归一化所需的均值/方差。
        # 真实仿真再使用这组统计量，避免“先归一化再决定探索位置”的循环依赖。
        pilot_rng = np.random.default_rng(seed)
        pilot_spec = dict(spec)
        pilot_spec["normalization"] = "raw"
        pilot_results = [
            simulate_trial_fixed_length(
                node_rewards=np.asarray(row.node_rewards, dtype=np.float64),
                explore_params=explore_params,
                choice_params=choice_params,
                geom=geom,
                model_spec=pilot_spec,
                exploration_length=exploration_length,
                rng=pilot_rng,
            )
            for row in source.itertuples(index=False)
        ]
        normalization_stats = _compute_normalization_stats(pilot_results)

    rows = []
    for row in source.itertuples(index=False):
        result = simulate_trial_fixed_length(
            node_rewards=np.asarray(row.node_rewards, dtype=np.float64),
            explore_params=explore_params,
            choice_params=choice_params,
            geom=geom,
            model_spec=spec,
            exploration_length=exploration_length,
            rng=rng,
            normalization_stats=normalization_stats,
        )
        out_row = row._asdict()
        out_row["source_dataset"] = dataset
        out_row["source_trial_uid"] = int(row.trial_uid)
        out_row["fixation_seq"] = list(result["fixation_seq"])
        out_row["chosen_path"] = tuple(result["chosen_path"])
        out_row["trial_error"] = 0
        out_row["simulation_update_mode"] = spec["update_mode"]
        out_row["simulation_normalization"] = spec["normalization"]
        out_row["simulation_biases"] = ",".join(spec["enabled_biases"]) if spec["enabled_biases"] else "none"
        out_row["exploration_length"] = int(exploration_length)
        out_row["sim_fix_prob_seq"] = result["fix_prob_seq"]
        out_row["sim_choice_probs"] = result["choice_probs"]
        rows.append(out_row)

    metadata = {
        "dataset": dataset,
        "n_trials": int(len(rows)),
        "seed": int(seed),
        "exploration_length": int(exploration_length),
        "model_spec": spec,
        "explore_params": dict(explore_params),
        "choice_params": dict(choice_params),
        "normalization_stats": normalization_stats,
    }
    return pd.DataFrame(rows), metadata


def output_paths(dataset: str, output_dir: str | Path, model_spec: dict) -> tuple[Path, Path]:
    result_dir = Path(output_dir) / model_spec_suffix(model_spec)
    return (
        result_dir / f"{_normalize_dataset_name(dataset)}_sim_clean.joblib",
        result_dir / f"{_normalize_dataset_name(dataset)}_sim_metadata.joblib",
    )


def run_single_simulation(
    dataset: str,
    data_dir: str | Path,
    output_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
    exploration_length: int,
    seed: int,
) -> tuple[Path, Path]:
    source_path = resolve_source_path(dataset, data_dir)
    df = joblib.load(source_path)
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Source joblib must contain a DataFrame, got {type(df).__name__}.")
    spec = normalize_model_spec(
        {
            "update_mode": update_mode,
            "normalization": normalization,
            "enabled_biases": parse_biases(biases),
        }
    )
    explore_params, choice_params = get_simulation_params(dataset, spec)
    _print_task_start(
        "simulate",
        dataset=_normalize_dataset_name(dataset),
        update_mode=spec["update_mode"],
        normalization=spec["normalization"],
        biases=",".join(spec["enabled_biases"]) if spec["enabled_biases"] else "none",
        exploration_length=int(exploration_length),
        seed=int(seed),
    )
    sim_df, metadata = simulate_dataframe(
        df=df,
        dataset=dataset,
        explore_params=explore_params,
        choice_params=choice_params,
        model_spec=spec,
        exploration_length=int(exploration_length),
        seed=int(seed),
    )
    data_path, metadata_path = output_paths(dataset, output_dir, spec)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(sim_df, data_path, compress=3)
    joblib.dump(metadata, metadata_path, compress=3)
    print(f"Saved simulation data: {data_path}")
    print(f"Saved simulation metadata: {metadata_path}")
    return data_path, metadata_path


def _safe_log_stem(
    dataset: str,
    update_mode: str,
    normalization: str,
    biases: str,
) -> str:
    safe_dataset = _normalize_dataset_name(dataset).replace("/", "_").replace("\\", "_")
    safe_biases = str(biases).replace(",", "-").replace(";", "-")
    return f"{safe_dataset}__{update_mode}__{normalization}__{safe_biases}"


def _limited_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(THREAD_LIMIT_ENV)
    return env


def default_max_workers(n_tasks: int) -> int:
    cpu_count = os.cpu_count() or 1
    return max(1, min(int(n_tasks), max(1, cpu_count // 2)))


def build_simulation_command(
    script_path: str | Path,
    dataset: str,
    data_dir: str | Path,
    output_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
    exploration_length: int,
    seed: int,
) -> tuple[str, ...]:
    command = (
        sys.executable,
        str(Path(script_path)),
        "--datasets",
        str(dataset),
        "--data-dir",
        str(Path(data_dir)),
        "--output-dir",
        str(Path(output_dir)),
        "--update-mode",
        str(update_mode),
        "--normalization",
        str(normalization),
        "--biases",
        str(biases),
        "--exploration-lengths",
        str(int(exploration_length)),
        "--seed",
        str(int(seed)),
    )
    return command


def expand_tasks(
    datasets: list[str],
    data_dir: str | Path,
    output_dir: str | Path,
    update_modes: list[str],
    normalizations: list[str],
    bias_specs: list[str],
    exploration_lengths: dict[str, int],
    seed: int,
    script_path: str | Path | None = None,
) -> list[SimulationTask]:
    script = Path(script_path) if script_path is not None else Path(__file__)
    logs_dir = Path(output_dir) / "logs"
    tasks: list[SimulationTask] = []
    for dataset_idx, dataset in enumerate(datasets):
        for update_mode in update_modes:
            for normalization in normalizations:
                for biases in bias_specs:
                    base_spec = {
                        "update_mode": update_mode,
                        "normalization": normalization,
                        "enabled_biases": parse_biases(biases),
                    }
                    spec = normalize_model_spec(base_spec)
                    data_path, metadata_path = output_paths(dataset, output_dir, spec)
                    task_seed = int(seed) + dataset_idx
                    tasks.append(
                        SimulationTask(
                            dataset=_normalize_dataset_name(dataset),
                            update_mode=update_mode,
                            normalization=normalization,
                            biases=biases,
                            exploration_length=int(exploration_lengths[dataset]),
                            seed=task_seed,
                            command=build_simulation_command(
                                script,
                                dataset,
                                data_dir,
                                output_dir,
                                update_mode,
                                normalization,
                                biases,
                                int(exploration_lengths[dataset]),
                                task_seed,
                            ),
                            log_path=logs_dir
                            / f"{_safe_log_stem(dataset, update_mode, normalization, biases)}.log",
                            data_path=data_path,
                            metadata_path=metadata_path,
                        )
                    )
    return tasks


def task_outputs_exist(task: SimulationTask) -> bool:
    return task.data_path.exists() and task.metadata_path.exists()


def run_task(task: SimulationTask) -> TaskResult:
    task.log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    _print_task_start(
        "simulate-grid",
        dataset=task.dataset,
        update_mode=task.update_mode,
        normalization=task.normalization,
        biases=task.biases,
        exploration_length=task.exploration_length,
        seed=task.seed,
        output=task.data_path,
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
        dataset=task.dataset,
        update_mode=task.update_mode,
        normalization=task.normalization,
        biases=task.biases,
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
                "dataset",
                "update_mode",
                "normalization",
                "biases",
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
                    "dataset": result.dataset,
                    "update_mode": result.update_mode,
                    "normalization": result.normalization,
                    "biases": result.biases,
                    "status": result.status,
                    "returncode": result.returncode,
                    "elapsed_seconds": f"{result.elapsed_seconds:.6f}",
                    "log_path": str(result.log_path),
                }
            )
    return path


def run_grid(
    tasks: list[SimulationTask],
    max_workers: int | None,
    dry_run: bool,
    skip_existing: bool,
    summary_path: str | Path,
) -> int:
    results: list[TaskResult] = []
    runnable: list[SimulationTask] = []
    for task in tasks:
        if skip_existing and task_outputs_exist(task):
            results.append(
                TaskResult(
                    dataset=task.dataset,
                    update_mode=task.update_mode,
                    normalization=task.normalization,
                    biases=task.biases,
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
                    dataset=task.dataset,
                    update_mode=task.update_mode,
                    normalization=task.normalization,
                    biases=task.biases,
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
            item.dataset,
            item.update_mode,
            item.normalization,
            item.biases,
        )
    )
    write_summary(results, summary_path)
    print("dataset\tupdate_mode\tnormalization\tbiases\tstatus\treturncode\telapsed_seconds\tlog_path")
    for result in results:
        print(
            f"{result.dataset}\t{result.update_mode}\t{result.normalization}\t{result.biases}\t"
            f"{result.status}\t{result.returncode}\t{result.elapsed_seconds:.3f}\t{result.log_path}"
        )
    failed = [result for result in results if result.returncode != 0]
    if failed:
        print("\nFailed tasks:")
        for result in failed:
            print(
                f"{result.dataset} {result.update_mode} {result.normalization} "
                f"biases={result.biases} log={result.log_path}"
            )
        return 1
    return 0


def _build_parser() -> argparse.ArgumentParser:
    # 仍然保留单脚本入口，但默认会展开成完整网格任务。
    parser = argparse.ArgumentParser(description="Generate fixed-length simulated exploration/choice datasets.")
    parser.add_argument("--datasets", type=str, default="Yaya_mask,eyeMovement_Yaya_20sessions,Xixi")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=SIMULATION_DIR)
    parser.add_argument(
        "--update-mode",
        "--update-modes",
        dest="update_modes",
        type=str,
        default="single,init_sigma,separate",
    )
    parser.add_argument(
        "--normalization",
        "--normalizations",
        dest="normalizations",
        type=str,
        default="raw,global_scaling,stepwise_zscore",
    )
    parser.add_argument("--biases", type=str, default="side,switch,class")
    parser.add_argument(
        "--exploration-lengths",
        type=str,
        default="20,20,20",
        help="One length for all datasets, or comma-separated lengths matching --datasets.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--summary-path", type=Path, default=None)
    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    try:
        datasets = parse_datasets(args.datasets)
        update_modes = parse_choice_list(
            args.update_modes,
            ("single", "init_sigma", "separate"),
            "update_mode",
        )
        normalizations = parse_choice_list(
            args.normalizations,
            ("raw", "global_scaling", "stepwise_zscore"),
            "normalization",
        )
        bias_specs = parse_bias_specs(args.biases)
        exploration_lengths = parse_exploration_lengths(args.exploration_lengths, datasets)
    except ValueError as exc:
        parser.error(str(exc))
    tasks = expand_tasks(
        datasets=datasets,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        update_modes=update_modes,
        normalizations=normalizations,
        bias_specs=bias_specs,
        exploration_lengths=exploration_lengths,
        seed=args.seed,
    )
    summary_path = args.summary_path or Path(args.output_dir) / "simulation_summary.csv"
    if len(tasks) == 1 and not args.dry_run:
        task = tasks[0]
        run_single_simulation(
            dataset=task.dataset,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            update_mode=task.update_mode,
            normalization=task.normalization,
            biases=task.biases,
            exploration_length=task.exploration_length,
            seed=task.seed,
        )
        return 0
    return run_grid(
        tasks=tasks,
        max_workers=args.max_workers,
        dry_run=bool(args.dry_run),
        skip_existing=bool(args.skip_existing),
        summary_path=summary_path,
    )


if __name__ == "__main__":
    raise SystemExit(main())
