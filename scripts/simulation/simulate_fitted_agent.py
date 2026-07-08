# -*- coding: utf-8 -*-
"""用 fitted descriptive 参数生成轻量模拟行为数据。

这个脚本只做一个实验入口层的事情：读取某个数据集已经拟合好的
exploration / choice 参数，然后在真实 trial 的 reward 上重新模拟一个
descriptive agent。

与 ``simulate_model_grid.py`` 不同，这里不生成成套仿真数据集、不保存
metadata，也不使用 stopping 参数。每个 trial 的探索长度固定为真实
``fixation_seq`` 的长度，目的是保留“拟合策略如何产生注视和选择”的核心
行为，同时让输出足够轻，便于后续直接分析 belief 轨迹。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from uncertainty.data.trials import ensure_trial_uid_column, filter_dataframe  # noqa: E402
from uncertainty.model.primitives import bayesian_update, compute_path_stats  # noqa: E402
from uncertainty.model.descriptive.generative import choice_prob, fixation_prob  # noqa: E402
from uncertainty.model.primitives import sampled_mean_observation  # noqa: E402
from uncertainty.model.descriptive.params import get_update_params  # noqa: E402
from uncertainty.task import (  # noqa: E402
    LEGAL_PATHS,
    NODE_COUNT,
    PATH_COUNT,
    as_fixation_list,
    build_geometry,
    normalize_path,
)
from uncertainty.model.primitives import as_float64_vector  # noqa: E402
from uncertainty.model.descriptive.params import normalize_model_spec  # noqa: E402


DEFAULT_DATASETS = "Yaya_mask,eyeMovement_Yaya_20sessions,Xixi"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_FIT_DIR = PROJECT_ROOT / "outputs" / "subject_fit_three_stage_default"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "fitted_agent_simulation"

OUTPUT_COLUMNS = [
    "trial_uid",
    "condition",
    "node_rewards",
    "source_fixation_seq",
    "source_chosen_path",
    "fixation_seq",
    "chosen_path",
    "choice_probs",
    "reward",
    "mu_traj",
    "sigma_traj",
    "mu_path_traj",
    "sigma_path_traj",
]


def parse_datasets(text: str) -> list[str]:
    """解析逗号分隔数据集列表，并去掉可选的 ``_clean`` 后缀。"""
    datasets: list[str] = []
    for token in str(text).split(","):
        name = token.strip()
        if not name:
            continue
        if name.endswith("_clean"):
            name = name[: -len("_clean")]
        datasets.append(name)
    if not datasets:
        raise ValueError("At least one dataset must be provided.")
    return datasets


def source_path_for_dataset(dataset: str, data_dir: str | Path) -> Path:
    """返回真实 trial DataFrame 的 joblib 路径。"""
    return Path(data_dir) / f"{dataset}_clean.joblib"


def _result_prefix(dataset: str, optimizer: str) -> str:
    return f"{dataset}_{optimizer}"


def _find_stage_payload(
    fit_dir: str | Path,
    dataset: str,
    optimizer: str,
    stage: str,
    model_spec_suffix: str | None = None,
) -> Path:
    """在 fitted 输出目录中定位某个 stage 的参数文件。

    ``fit_dir`` 可以直接指向 model-spec 子目录，也可以指向包含多个
    model-spec 子目录的父目录。若递归找到多个候选文件，要求调用方通过
    ``--model-spec-suffix`` 消除歧义。
    """
    root = Path(fit_dir)
    prefix = _result_prefix(dataset, optimizer)
    filename = f"{prefix}_{stage}_params.joblib"

    if model_spec_suffix:
        direct = root / model_spec_suffix / filename
        if direct.exists():
            return direct
        raise FileNotFoundError(f"Cannot find fitted {stage} payload: {direct}")

    direct = root / filename
    if direct.exists():
        return direct

    candidates = sorted(root.rglob(filename))
    if not candidates:
        raise FileNotFoundError(
            f"Cannot find {filename} under {root}. "
            "Pass --fit-dir or --model-spec-suffix to the fitted result directory."
        )
    if len(candidates) > 1:
        parent_list = "\n".join(f"  - {path.parent}" for path in candidates[:12])
        raise ValueError(
            f"Found multiple fitted {stage} payloads for {dataset}. "
            f"Please pass --model-spec-suffix.\n{parent_list}"
        )
    return candidates[0]


def _load_fitted_payloads(
    fit_dir: str | Path,
    dataset: str,
    optimizer: str,
    model_spec_suffix: str | None = None,
) -> dict[str, Any]:
    """读取 fitted exploration / choice payload，并校验两者 model_spec 一致。"""
    exploration_path = _find_stage_payload(
        fit_dir, dataset, optimizer, "exploration", model_spec_suffix,
    )
    choice_path = _find_stage_payload(
        fit_dir, dataset, optimizer, "choice", model_spec_suffix,
    )

    exploration_payload = joblib.load(exploration_path)
    choice_payload = joblib.load(choice_path)
    if not isinstance(exploration_payload, dict) or "params" not in exploration_payload:
        raise ValueError(f"Invalid exploration payload: {exploration_path}")
    if not isinstance(choice_payload, dict) or "params" not in choice_payload:
        raise ValueError(f"Invalid choice payload: {choice_path}")

    exploration_metadata = exploration_payload.get("metadata", {})
    choice_metadata = choice_payload.get("metadata", {})
    if "model_spec" not in exploration_metadata:
        raise ValueError(f"Exploration payload is missing metadata['model_spec']: {exploration_path}")
    if "model_spec" not in choice_metadata:
        raise ValueError(f"Choice payload is missing metadata['model_spec']: {choice_path}")

    exploration_spec = normalize_model_spec(exploration_metadata["model_spec"])
    choice_spec = normalize_model_spec(choice_metadata["model_spec"])
    if exploration_spec != choice_spec:
        raise ValueError(
            "Exploration and choice payloads use different model_spec values: "
            f"{exploration_path} vs {choice_path}"
        )

    return {
        "exploration_path": exploration_path,
        "choice_path": choice_path,
        "explore_params": dict(exploration_payload["params"]),
        "choice_params": dict(choice_payload["params"]),
        "model_spec": exploration_spec,
        "exploration_scaler": exploration_payload.get("exploration_scaler"),
        "choice_scaler": choice_payload.get("choice_scaler"),
    }


def _scaler_arrays(
    scaler: dict[str, Any] | None,
    model_spec: dict,
    name: str,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """返回 global_scaling 所需的 mean/std；非 global 模式返回 None。"""
    if model_spec["normalization"] != "global_scaling":
        return None, None
    if scaler is None:
        raise ValueError(f"{name} is required for global_scaling fitted simulation.")
    return (
        np.asarray(scaler["mean"], dtype=np.float64),
        np.asarray(scaler["std"], dtype=np.float64),
    )


def _trial_rng(seed: int, trial_uid: int) -> np.random.Generator:
    """为单个 trial 建立可复现 RNG，避免 trial 顺序变化影响模拟结果。"""
    base_seed = int(seed)
    uid = int(trial_uid)
    if base_seed < 0:
        raise ValueError(f"seed must be non-negative, got {base_seed}.")
    if uid < 0:
        raise ValueError(f"trial_uid must be non-negative, got {uid}.")
    return np.random.default_rng(np.random.SeedSequence([base_seed, uid]))


def _observation_for_update(
    rewards: np.ndarray,
    fixation_node: int,
    dist_matrix: np.ndarray,
    sigma_min: float,
    alpha_obs: float,
    model_spec: dict,
    rng: np.random.Generator,
) -> np.ndarray:
    """按 fitted model_spec 生成本次贝叶斯更新使用的观测向量。"""
    if model_spec.get("observation_mode", "expected") == "expected":
        return rewards
    return sampled_mean_observation(
        rewards,
        fixation_node=fixation_node,
        dist_matrix=dist_matrix,
        sigma_min=sigma_min,
        alpha_obs=alpha_obs,
        n_samples=model_spec.get("observation_samples", 1),
        rng=rng,
    )


def _initial_belief(
    node_rewards: np.ndarray,
    dist_matrix: np.ndarray,
    explore_params: dict[str, float],
    model_spec: dict,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """构造中央 O 注视后的初始 belief。"""
    rewards = as_float64_vector(node_rewards, NODE_COUNT, "node_rewards")
    mu_prior = float(explore_params["mu_prior"])
    sigma_prior = float(explore_params["sigma_prior"])
    if sigma_prior <= 0.0:
        raise ValueError(f"sigma_prior must be positive, got {sigma_prior}.")

    mu = np.full(NODE_COUNT, mu_prior, dtype=np.float64)
    sigma = np.full(NODE_COUNT, sigma_prior, dtype=np.float64)
    sigma_min_init, alpha_obs_init = get_update_params(explore_params, "init", model_spec)
    observation = _observation_for_update(
        rewards,
        fixation_node=0,
        dist_matrix=dist_matrix,
        sigma_min=sigma_min_init,
        alpha_obs=alpha_obs_init,
        model_spec=model_spec,
        rng=rng,
    )
    return bayesian_update(
        mu,
        sigma,
        fixation_node=0,
        node_rewards=observation,
        dist_matrix=dist_matrix,
        sigma_min=sigma_min_init,
        alpha_obs=alpha_obs_init,
    )


def _path_reward(node_rewards: np.ndarray, path: tuple[int, int, int]) -> float:
    rewards = as_float64_vector(node_rewards, NODE_COUNT, "node_rewards")
    return float(sum(rewards[node - 1] for node in path))


def _oracle_path(node_rewards: np.ndarray) -> tuple[int, int, int]:
    rewards = as_float64_vector(node_rewards, NODE_COUNT, "node_rewards")
    path_rewards = np.asarray(
        [_path_reward(rewards, tuple(path)) for path in LEGAL_PATHS],
        dtype=np.float64,
    )
    return tuple(int(node) for node in LEGAL_PATHS[int(np.argmax(path_rewards))])


def simulate_fitted_trial(
    *,
    trial_uid: int,
    condition: Any,
    node_rewards: np.ndarray,
    source_fixation_seq: list[int],
    source_chosen_path: tuple[int, int, int],
    explore_params: dict[str, float],
    choice_params: dict[str, float],
    geom: dict[str, Any],
    model_spec: dict,
    rng: np.random.Generator,
    exploration_scaler: dict[str, Any] | None = None,
    choice_scaler: dict[str, Any] | None = None,
    choice_policy: str = "argmax",
) -> dict[str, Any]:
    """模拟单个 fitted descriptive agent trial。"""
    spec = normalize_model_spec(model_spec)
    rewards = as_float64_vector(node_rewards, NODE_COUNT, "node_rewards")
    source_fixations = as_fixation_list(source_fixation_seq)
    source_path = normalize_path(source_chosen_path)

    dist_matrix = np.asarray(geom["dist_matrix"], dtype=np.float64)
    path_indices = np.asarray(geom["path_indices"], dtype=np.int64)
    side_left_mask = np.asarray(geom["side_left_mask"], dtype=np.float64)
    position_class_index = np.asarray(geom["position_class_index"], dtype=np.int64)

    exploration_mean, exploration_std = _scaler_arrays(
        exploration_scaler, spec, "exploration_scaler",
    )
    choice_mean, choice_std = _scaler_arrays(choice_scaler, spec, "choice_scaler")

    mu, sigma = _initial_belief(rewards, dist_matrix, explore_params, spec, rng)
    mu_path, sigma_path = compute_path_stats(mu, sigma, path_indices)

    mu_traj = [mu.copy()]
    sigma_traj = [sigma.copy()]
    mu_path_traj = [mu_path.copy()]
    sigma_path_traj = [sigma_path.copy()]

    beta_v = float(explore_params["beta_v"])
    beta_u = float(explore_params["beta_u"])
    beta_d = float(explore_params["beta_d"])
    beta_side = float(explore_params.get("beta_side", 0.0))
    beta_switch = float(explore_params.get("beta_switch", 0.0))
    beta_class1 = float(explore_params.get("beta_class1", 0.0))
    beta_class2 = float(explore_params.get("beta_class2", 0.0))
    beta_class3 = float(explore_params.get("beta_class3", 0.0))
    sigma_min_explore, alpha_obs_explore = get_update_params(
        explore_params, "explore", spec,
    )

    current_fixation = 0
    fixation_seq: list[int] = []
    for _ in source_fixations:
        fixation_probs = fixation_prob(
            mu,
            sigma,
            current_fixation,
            dist_matrix,
            side_left_mask,
            position_class_index,
            beta_v,
            beta_u,
            beta_d,
            beta_side,
            beta_switch,
            beta_class1,
            beta_class2,
            beta_class3,
            model_spec=spec,
            global_mean=exploration_mean,
            global_std=exploration_std,
        )
        fixation_node = int(rng.choice(np.arange(1, NODE_COUNT + 1), p=fixation_probs))
        fixation_seq.append(fixation_node)

        observation = _observation_for_update(
            rewards,
            fixation_node=fixation_node,
            dist_matrix=dist_matrix,
            sigma_min=sigma_min_explore,
            alpha_obs=alpha_obs_explore,
            model_spec=spec,
            rng=rng,
        )
        mu, sigma = bayesian_update(
            mu,
            sigma,
            fixation_node=fixation_node,
            node_rewards=observation,
            dist_matrix=dist_matrix,
            sigma_min=sigma_min_explore,
            alpha_obs=alpha_obs_explore,
        )
        mu_path, sigma_path = compute_path_stats(mu, sigma, path_indices)
        mu_traj.append(mu.copy())
        sigma_traj.append(sigma.copy())
        mu_path_traj.append(mu_path.copy())
        sigma_path_traj.append(sigma_path.copy())
        current_fixation = fixation_node

    choice_probs = choice_prob(
        mu_path,
        sigma_path,
        beta_choice_v=float(choice_params["beta_choice_v"]),
        beta_choice_u=float(choice_params["beta_choice_u"]),
        model_spec=spec,
        global_mean=choice_mean,
        global_std=choice_std,
    )
    if choice_policy == "argmax":
        chosen_idx = int(np.argmax(choice_probs))
    elif choice_policy == "sample":
        chosen_idx = int(rng.choice(np.arange(PATH_COUNT), p=choice_probs))
    else:
        raise ValueError(f"choice_policy must be 'argmax' or 'sample', got {choice_policy!r}.")

    chosen_path = tuple(int(node) for node in LEGAL_PATHS[chosen_idx])
    return {
        "trial_uid": int(trial_uid),
        "condition": condition,
        "node_rewards": rewards.copy(),
        "source_fixation_seq": list(source_fixations),
        "source_chosen_path": source_path,
        "fixation_seq": fixation_seq,
        "chosen_path": chosen_path,
        "choice_probs": np.asarray(choice_probs, dtype=np.float64),
        "reward": _path_reward(rewards, chosen_path),
        "mu_traj": np.asarray(mu_traj, dtype=np.float64),
        "sigma_traj": np.asarray(sigma_traj, dtype=np.float64),
        "mu_path_traj": np.asarray(mu_path_traj, dtype=np.float64),
        "sigma_path_traj": np.asarray(sigma_path_traj, dtype=np.float64),
    }


def simulate_dataframe(
    *,
    df: pd.DataFrame,
    explore_params: dict[str, float],
    choice_params: dict[str, float],
    geom: dict[str, Any],
    model_spec: dict,
    seed: int = 0,
    trial_filter: str = "all",
    exploration_scaler: dict[str, Any] | None = None,
    choice_scaler: dict[str, Any] | None = None,
    choice_policy: str = "argmax",
) -> pd.DataFrame:
    """对一个真实数据 DataFrame 执行 fitted agent 模拟。"""
    with_uid = ensure_trial_uid_column(df)
    filtered = filter_dataframe(with_uid, trial_filter)

    rows: list[dict[str, Any]] = []
    for _, trial in filtered.iterrows():
        trial_uid = int(trial["trial_uid"])
        rows.append(
            simulate_fitted_trial(
                trial_uid=trial_uid,
                condition=trial.get("condition", None),
                node_rewards=np.asarray(trial["node_rewards"], dtype=np.float64),
                source_fixation_seq=[int(node) for node in trial["fixation_seq"]],
                source_chosen_path=normalize_path(trial["chosen_path"]),
                explore_params=explore_params,
                choice_params=choice_params,
                geom=geom,
                model_spec=model_spec,
                rng=_trial_rng(seed, trial_uid),
                exploration_scaler=exploration_scaler,
                choice_scaler=choice_scaler,
                choice_policy=choice_policy,
            )
        )
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


def summarize_simulation(sim_df: pd.DataFrame) -> dict[str, float]:
    """计算终端打印用的最小 summary。"""
    if sim_df.empty:
        raise ValueError("sim_df must not be empty.")
    n_fixations = np.asarray([len(seq) for seq in sim_df["fixation_seq"]], dtype=np.float64)
    choice_matches = [
        tuple(row.chosen_path) == tuple(row.source_chosen_path)
        for row in sim_df.itertuples(index=False)
    ]
    oracle_matches = [
        tuple(row.chosen_path) == _oracle_path(np.asarray(row.node_rewards, dtype=np.float64))
        for row in sim_df.itertuples(index=False)
    ]
    rewards = np.asarray(sim_df["reward"], dtype=np.float64)
    return {
        "n_trials": float(len(sim_df)),
        "mean_n_fixations": float(np.mean(n_fixations)),
        "choice_match_monkey_rate": float(np.mean(choice_matches)),
        "oracle_choice_rate": float(np.mean(oracle_matches)),
        "mean_reward": float(np.mean(rewards)),
    }


def simulate_dataset(
    *,
    dataset: str,
    data_dir: str | Path,
    fit_dir: str | Path,
    output_dir: str | Path,
    optimizer: str = "de_lbfgsb",
    model_spec_suffix: str | None = None,
    seed: int = 0,
    trial_filter: str = "all",
    choice_policy: str = "argmax",
    l: float = 1.0,
) -> tuple[pd.DataFrame, Path, dict[str, float]]:
    """读取一个数据集及其 fitted payload，保存一个轻量模拟 DataFrame。"""
    source_path = source_path_for_dataset(dataset, data_dir)
    if not source_path.exists():
        raise FileNotFoundError(f"Cannot find source dataset: {source_path}")
    source_df = joblib.load(source_path)
    if not isinstance(source_df, pd.DataFrame):
        raise TypeError(f"Source joblib must contain a DataFrame, got {type(source_df).__name__}.")

    fitted = _load_fitted_payloads(fit_dir, dataset, optimizer, model_spec_suffix)
    geom = build_geometry(l=float(l))
    sim_df = simulate_dataframe(
        df=source_df,
        explore_params=fitted["explore_params"],
        choice_params=fitted["choice_params"],
        geom=geom,
        model_spec=fitted["model_spec"],
        seed=seed,
        trial_filter=trial_filter,
        exploration_scaler=fitted["exploration_scaler"],
        choice_scaler=fitted["choice_scaler"],
        choice_policy=choice_policy,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{dataset}_fitted_agent_sim.joblib"
    joblib.dump(sim_df, out_path, compress=3)
    return sim_df, out_path, summarize_simulation(sim_df)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Simulate fitted descriptive agent behavior with real trial fixation lengths."
    )
    parser.add_argument(
        "--datasets",
        default=DEFAULT_DATASETS,
        help=f"Comma-separated dataset names. Default: {DEFAULT_DATASETS}",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing <dataset>_clean.joblib files.",
    )
    parser.add_argument(
        "--fit-dir",
        type=Path,
        default=DEFAULT_FIT_DIR,
        help="Directory containing fitted exploration/choice params, or their model-spec parent.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for <dataset>_fitted_agent_sim.joblib files.",
    )
    parser.add_argument("--optimizer", default="de_lbfgsb", help="Optimizer token used in fitted filenames.")
    parser.add_argument(
        "--model-spec-suffix",
        default=None,
        help="Optional fitted model-spec subdirectory under --fit-dir.",
    )
    parser.add_argument(
        "--trial-filter",
        choices=("all", "correct_only"),
        default="all",
        help="Trial subset to simulate.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Base seed for simulated fixations/observations.")
    parser.add_argument(
        "--choice-policy",
        choices=("argmax", "sample"),
        default="argmax",
        help="Final choice policy. Default uses argmax(choice_probs).",
    )
    parser.add_argument("--l", type=float, default=1.0, help="Geometry scale passed to build_geometry().")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    datasets = parse_datasets(args.datasets)
    for dataset in datasets:
        sim_df, out_path, summary = simulate_dataset(
            dataset=dataset,
            data_dir=args.data_dir,
            fit_dir=args.fit_dir,
            output_dir=args.output_dir,
            optimizer=args.optimizer,
            model_spec_suffix=args.model_spec_suffix,
            seed=args.seed,
            trial_filter=args.trial_filter,
            choice_policy=args.choice_policy,
            l=args.l,
        )
        print(
            f"[{dataset}] wrote {out_path} | "
            f"n_trials={int(summary['n_trials'])}, "
            f"mean_n_fixations={summary['mean_n_fixations']:.3f}, "
            f"choice_match_monkey_rate={summary['choice_match_monkey_rate']:.3f}, "
            f"oracle_choice_rate={summary['oracle_choice_rate']:.3f}, "
            f"mean_reward={summary['mean_reward']:.3f}"
        )
        if sim_df.empty:
            raise RuntimeError(f"{dataset} simulation produced no rows.")
    print("stopping stage is not simulated; each trial uses the source fixation length.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
