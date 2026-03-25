from __future__ import annotations

import argparse
import sys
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
    STOP_KEYS,
    compute_belief_trajectories,
    fit_choice,
    fit_exploration,
    fit_stopping,
)
from model.geometry import build_geometry  # noqa: E402

DEFAULT_EXPLORE_PARAMS = {
    "mu_prior": 3.5,
    "sigma_prior": 2.0,
    "sigma_min": 0.5,
    "alpha_obs": 0.3,
    "beta_v": 1.2,
    "beta_u": 0.8,
    "beta_d": 0.5,
    "beta_t1": 2.0,
}

DEFAULT_STOP_PARAMS = {
    "theta_stop": 1.5,
    "beta_s": 3.0,
}

DEFAULT_CHOICE_PARAMS = {
    "beta_choice_v": 1.0,
    "beta_choice_u": 0.5,
    "beta_t2": 2.5,
}


def _ensure_output_dir(output_dir: str | Path) -> Path:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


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

    filtered = _filter_dataframe(df, trial_filter)
    trials: list[dict] = []
    for row in filtered.itertuples(index=False):
        node_rewards = np.asarray(row.node_rewards, dtype=np.float64)
        fixation_seq = [int(node) for node in row.fixation_seq]
        chosen_path = tuple(int(node) for node in row.chosen_path)
        trials.append(
            {
                "trial_id": int(row.trial_num),
                "node_rewards": node_rewards,
                "fixation_seq": fixation_seq,
                "chosen_path": chosen_path,
            }
        )

    metadata = {
        "source_path": str(path.resolve()),
        "n_trials": int(len(filtered)),
        "trial_filter": trial_filter,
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
    backend: str = "numba",
    n_jobs: int = 1,
) -> dict[str, Any]:
    """拟合 exploration 阶段，并保存参数与完整/最终 belief。"""
    trials, _ = load_subject_trials(joblib_path, trial_filter=trial_filter)
    df = _filter_dataframe(joblib.load(Path(joblib_path)), trial_filter)
    metadata = _build_metadata(df, joblib_path, trial_filter, seed, n_restarts, l)
    geom = build_geometry(l=l)
    params = {key: float(init_explore_params[key]) for key in EXPLORE_KEYS}
    

    best_params, best_ll = fit_exploration(
        trials=trials,
        geom=geom,
        init_explore_params=params,
        n_restarts=n_restarts,
        seed=seed,
        verbose=verbose,
        backend=backend,
        n_jobs=n_jobs,
    )
    belief_trajs = compute_belief_trajectories(best_params, trials, geom)
    final_beliefs = _extract_final_beliefs(trials, belief_trajs)

    output_path = _ensure_output_dir(output_dir)
    param_payload = {
        "stage": "exploration",
        "params": best_params,
        "ll": float(best_ll),
        "metadata": metadata,
    }
    belief_payload = {
        "belief_trajs": belief_trajs,
        "final_beliefs": final_beliefs,
        "trial_ids": [int(trial["trial_id"]) for trial in trials],
        "metadata": metadata,
    }

    joblib.dump(param_payload, output_path / "exploration_params.joblib", compress=3)
    joblib.dump(belief_payload, output_path / "exploration_belief.joblib", compress=3)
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
    backend: str = "numba",
    n_jobs: int = 1,
) -> dict[str, Any]:
    """在 exploration 保存的 belief 上拟合 stopping 阶段。"""
    df = _filter_dataframe(joblib.load(Path(joblib_path)), trial_filter)

    output_path = _ensure_output_dir(output_dir)
    belief_file = Path(belief_path) if belief_path is not None else output_path / "exploration_belief.joblib"
    if not belief_file.exists():
        raise FileNotFoundError(f"找不到 exploration belief 文件: {belief_file}")

    belief_payload = joblib.load(belief_file)
    belief_trajs = belief_payload.get("belief_trajs")
    if not isinstance(belief_trajs, list):
        raise ValueError("exploration_belief.joblib 中缺少合法的 belief_trajs 列表。")
    belief_metadata = belief_payload.get("metadata", {})
    geometry_l = float(belief_metadata.get("l", 1.0))
    metadata = _build_metadata(df, joblib_path, trial_filter, seed, n_restarts, l=geometry_l)

    params = {key: float(init_stop_params[key]) for key in STOP_KEYS}
    best_params, best_ll = fit_stopping(
        belief_trajs=belief_trajs,
        init_stop_params=params,
        n_restarts=n_restarts,
        seed=seed,
        verbose=verbose,
        backend=backend,
        n_jobs=n_jobs,
    )

    payload = {
        "stage": "stopping",
        "params": best_params,
        "ll": float(best_ll),
        "metadata": metadata,
    }
    joblib.dump(payload, output_path / "stopping_params.joblib", compress=3)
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
    backend: str = "numba",
    n_jobs: int = 1,
) -> dict[str, Any]:
    """在 exploration 保存的终止 belief 上拟合 choice 阶段。"""
    trials, _ = load_subject_trials(joblib_path, trial_filter=trial_filter)
    df = _filter_dataframe(joblib.load(Path(joblib_path)), trial_filter)
    metadata = _build_metadata(df, joblib_path, trial_filter, seed, n_restarts, l)
    geom = build_geometry(l=l)

    output_path = _ensure_output_dir(output_dir)
    belief_file = Path(belief_path) if belief_path is not None else output_path / "exploration_belief.joblib"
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
        backend=backend,
        n_jobs=n_jobs,
    )

    payload = {
        "stage": "choice",
        "params": best_params,
        "ll": float(best_ll),
        "metadata": metadata,
    }
    joblib.dump(payload, output_path / "choice_params.joblib", compress=3)
    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="单 subject 三阶段拟合脚本。")
    parser.add_argument(
        "--joblib-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "explorationEyeTrackDemo_clean.joblib",
        help="单个 subject 的预处理 joblib 数据路径。",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "subject_fit",
        help="拟合结果输出目录。",
    )
    parser.add_argument(
        "--trial-filter",
        choices=("all", "correct_only"),
        default="all",
        help="trial 过滤方式。",
    )
    parser.add_argument("--n-restarts", type=int, default=50, help="每个阶段的随机重启次数。")
    parser.add_argument("--seed", type=int, default=0, help="随机种子。")
    parser.add_argument("--l", type=float, default=10.0, help="任务几何中单条边的长度。")
    parser.add_argument(
        "--backend",
        choices=("numba", "numpy"),
        default="numba",
        help="三阶段 objective 的数值后端。",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="三阶段 objective 的块级并行 worker 数；1 表示不并行。",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="输出优化过程信息，例如每次 restart 和迭代的负对数似然。",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    exploration_result = fit_exploration_stage(
        joblib_path=args.joblib_path,
        output_dir=args.output_dir,
        init_explore_params=DEFAULT_EXPLORE_PARAMS,
        n_restarts=args.n_restarts,
        seed=args.seed,
        trial_filter=args.trial_filter,
        l=args.l,
        verbose=args.verbose,
        backend=args.backend,
        n_jobs=args.n_jobs,
    )
    print("Exploration LL:", exploration_result["ll"])

    # stopping_result = fit_stopping_stage(
    #     joblib_path=args.joblib_path,
    #     output_dir=args.output_dir,
    #     init_stop_params=DEFAULT_STOP_PARAMS,
    #     n_restarts=args.n_restarts,
    #     seed=args.seed,
    #     trial_filter=args.trial_filter,
    #     belief_path=Path(args.output_dir) / "exploration_belief.joblib",
    #     verbose=args.verbose,
    #     backend=args.backend,
    #     n_jobs=args.n_jobs,
    # )
    # print("Stopping LL:", stopping_result["ll"])

    # choice_result = fit_choice_stage(
    #     joblib_path=args.joblib_path,
    #     output_dir=args.output_dir,
    #     init_choice_params=DEFAULT_CHOICE_PARAMS,
    #     n_restarts=args.n_restarts,
    #     seed=args.seed,
    #     trial_filter=args.trial_filter,
    #     belief_path=Path(args.output_dir) / "exploration_belief.joblib",
    #     l=args.l,
    #     verbose=args.verbose,
    #     backend=args.backend,
    #     n_jobs=args.n_jobs,
    # )
    # print("Choice LL:", choice_result["ll"])


if __name__ == "__main__":
    main()
