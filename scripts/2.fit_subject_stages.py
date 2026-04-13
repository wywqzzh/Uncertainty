from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

# 让 scripts/ 下的脚本可以直接导入同级工作区中的 model/ 包。
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.fit import (  # noqa: E402
    CHOICE_KEYS,
    EXPLORE_KEYS,
    OPTIMIZER_CHOICES,
    STOP_KEYS,
    compute_belief_trajectories,
    fit_choice,
    fit_exploration,
    fit_stopping,
)
from model.geometry import build_geometry  # noqa: E402

DEFAULT_EXPLORE_PARAMS = {
    "sigma_prior": 10.0,
    "sigma_min_init": 0.2,
    "alpha_obs_init": 0.15,
    "sigma_min_explore": 0.2,
    "alpha_obs_explore": 0.15,
    "beta_v": 0.33,
    "beta_u": 3.0,
    "beta_d": 0.0,
    "beta_side": 0.0,
    "beta_switch": 0.0,
    "beta_class1": 0.0,
    "beta_class2": 0.0,
    "beta_class3": 0.0,
}

DEFAULT_STOP_PARAMS = {
    "theta_stop": 1.5,
    "beta_s": 3.0,
}

DEFAULT_CHOICE_PARAMS = {
    "beta_choice_v": 1.0,
    "beta_choice_u": -0.5,
}


def _default_parallel_jobs() -> int:
    """Return a conservative default worker count for batch-parallel objectives."""
    cpu_total = os.cpu_count() or 1
    if cpu_total <= 1:
        return 1
    # 留一点余量，避免把桌面环境完全占满。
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
) -> dict[str, Any]:
    """拟合 exploration 阶段，并保存参数与完整/最终 belief。"""
    if float(l) != 1.0:
        raise ValueError(f"Exploration geometry scale is fixed at l=1.0, got {l}.")
    stage_start = time.perf_counter()
    trials, _ = load_subject_trials(joblib_path, trial_filter=trial_filter)
    df = _filter_dataframe(_ensure_trial_uid_column(joblib.load(Path(joblib_path))), trial_filter)
    metadata = _build_metadata(df, joblib_path, trial_filter, seed, n_restarts, l)
    geom = build_geometry(l=l)
    params = {key: float(init_explore_params[key]) for key in EXPLORE_KEYS}
    metadata["backend"] = backend
    metadata["n_jobs"] = int(n_jobs)
    metadata["optimizer"] = str(optimizer)

    print(
        f"[exploration] start optimizer={optimizer} backend={backend} n_jobs={n_jobs} "
        f"n_trials={metadata['n_trials']} n_restarts={n_restarts}"
    )

    best_params, best_ll = fit_exploration(
        trials=trials,
        geom=geom,
        init_explore_params=params,
        n_restarts=n_restarts,
        seed=seed,
        verbose=verbose,
        optimizer=optimizer,
        backend=backend,
        n_jobs=n_jobs,
    )
    belief_trajs = compute_belief_trajectories(best_params, trials, geom)
    final_beliefs = _extract_final_beliefs(trials, belief_trajs)
    elapsed_seconds = float(time.perf_counter() - stage_start)

    output_path = _ensure_output_dir(output_dir)
    output_prefix = _result_prefix(joblib_path, optimizer)
    param_payload = {
        "stage": "exploration",
        "params": best_params,
        "ll": float(best_ll),
        "elapsed_seconds": elapsed_seconds,
        "metadata": metadata,
    }
    belief_payload = {
        "belief_trajs": belief_trajs,
        "final_beliefs": final_beliefs,
        "trial_ids": [int(trial["trial_id"]) for trial in trials],
        "elapsed_seconds": elapsed_seconds,
        "metadata": metadata,
    }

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
) -> dict[str, Any]:
    """在 exploration 保存的 belief 上拟合 stopping 阶段。"""
    stage_start = time.perf_counter()
    df = _filter_dataframe(_ensure_trial_uid_column(joblib.load(Path(joblib_path))), trial_filter)

    output_path = _ensure_output_dir(output_dir)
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
    belief_metadata = belief_payload.get("metadata", {})
    geometry_l = float(belief_metadata.get("l", 1.0))
    metadata = _build_metadata(df, joblib_path, trial_filter, seed, n_restarts, l=geometry_l)
    metadata["backend"] = backend
    metadata["n_jobs"] = int(n_jobs)
    metadata["optimizer"] = str(optimizer)

    print(
        f"[stopping] start optimizer={optimizer} backend={backend} n_jobs={n_jobs} "
        f"n_trials={metadata['n_trials']} n_restarts={n_restarts}"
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
) -> dict[str, Any]:
    """在 exploration 保存的终止 belief 上拟合 choice 阶段。"""
    if float(l) != 1.0:
        raise ValueError(f"Geometry scale is fixed at l=1.0, got {l}.")
    stage_start = time.perf_counter()
    trials, _ = load_subject_trials(joblib_path, trial_filter=trial_filter)
    df = _filter_dataframe(_ensure_trial_uid_column(joblib.load(Path(joblib_path))), trial_filter)
    metadata = _build_metadata(df, joblib_path, trial_filter, seed, n_restarts, l)
    geom = build_geometry(l=l)
    metadata["backend"] = backend
    metadata["n_jobs"] = int(n_jobs)
    metadata["optimizer"] = str(optimizer)

    print(
        f"[choice] start optimizer={optimizer} backend={backend} n_jobs={n_jobs} "
        f"n_trials={metadata['n_trials']} n_restarts={n_restarts}"
    )

    output_path = _ensure_output_dir(output_dir)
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
        n_restarts=n_restarts,
        seed=seed,
        verbose=verbose,
        optimizer=optimizer,
        backend=backend,
        n_jobs=n_jobs,
    )
    elapsed_seconds = float(time.perf_counter() - stage_start)

    payload = {
        "stage": "choice",
        "params": best_params,
        "ll": float(best_ll),
        "elapsed_seconds": elapsed_seconds,
        "metadata": metadata,
    }
    joblib.dump(payload, output_path / f"{output_prefix}_choice_params.joblib", compress=3)
    print(f"[choice] done ll={best_ll:.6f} elapsed_seconds={elapsed_seconds:.3f}")
    return payload


def _build_parser() -> argparse.ArgumentParser:
    default_n_jobs = _default_parallel_jobs()
    parser = argparse.ArgumentParser(description="Single-subject staged fitting entry point.")
    parser.add_argument(
        "--joblib-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "eyeMovement_Yaya_20sessions_clean.joblib",
        help=(
            "Preprocessed subject joblib path, e.g. "
            "eyeMovement_Xixi_5sessions, eyeMovement_Yaya_20sessions, "
            "or explorationEyeTrackDemo_yy250402."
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
        choices=("numba", "numpy"),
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
        "--verbose",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether to print optimizer progress.",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    total_start = time.perf_counter()

    print(
        f"[config] optimizer={args.optimizer} backend={args.backend} "
        f"n_jobs={args.n_jobs} verbose={args.verbose} "
        f"trial_filter={args.trial_filter} n_restarts={args.n_restarts} seed={args.seed} l={args.l}"
    )

    exploration_result = fit_exploration_stage(
        joblib_path=args.joblib_path,
        output_dir=args.output_dir,
        init_explore_params=DEFAULT_EXPLORE_PARAMS,
        n_restarts=args.n_restarts,
        seed=args.seed,
        trial_filter=args.trial_filter,
        l=args.l,
        verbose=args.verbose,
        optimizer=args.optimizer,
        backend=args.backend,
        n_jobs=args.n_jobs,
    )
    print("Exploration total LL:", exploration_result["ll"])
    print("Exploration mean LL per fixation:", _mean_ll_per_fixation(exploration_result))
    print("Exploration elapsed_seconds:", exploration_result["elapsed_seconds"])

    # stopping_result = fit_stopping_stage(
    #     joblib_path=args.joblib_path,
    #     output_dir=args.output_dir,
    #     init_stop_params=DEFAULT_STOP_PARAMS,
    #     n_restarts=args.n_restarts,
    #     seed=args.seed,
    #     trial_filter=args.trial_filter,
    #     belief_path=Path(args.output_dir) / "exploration_belief.joblib",
    #     verbose=args.verbose,
    #     optimizer=args.optimizer,
    #     backend=args.backend,
    #     n_jobs=args.n_jobs,
    # )
    # print("Stopping total LL:", stopping_result["ll"])

    choice_result = fit_choice_stage(
        joblib_path=args.joblib_path,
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
    )
    print("Choice total LL:", choice_result["ll"])
    total_elapsed = float(time.perf_counter() - total_start)
    print("Total elapsed_seconds:", total_elapsed)


if __name__ == "__main__":
    main()
