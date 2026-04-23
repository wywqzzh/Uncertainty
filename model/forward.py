from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from .core import (
    bayesian_update,
    compute_path_stats,
    decision_certainty,
    fixation_prob,
)
from .utils import as_fixation_list, as_float64_vector


def _get_update_params(
    explore_params: dict,
    stage: str,
) -> tuple[float, float]:
    """Return the observation-noise parameters used for a given update stage."""
    if stage == "init":
        sigma_key = "sigma_min_init"
        alpha_key = "alpha_obs_init"
    elif stage == "explore":
        sigma_key = "sigma_min_explore"
        alpha_key = "alpha_obs_explore"
    else:
        raise ValueError(f"Unknown update stage {stage!r}.")

    if sigma_key in explore_params:
        sigma_min = float(explore_params[sigma_key])
    else:
        sigma_min = float(explore_params["sigma_min"])

    if alpha_key in explore_params:
        alpha_obs = float(explore_params[alpha_key])
    else:
        alpha_obs = float(explore_params["alpha_obs"])
    return sigma_min, alpha_obs
def init_belief(
    node_rewards: np.ndarray,
    dist_matrix: np.ndarray,
    explore_params: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """构造强制中央注视之后的节点层初始 belief。

    这对应模型中的 t=0 状态：
    1. 从共享先验 N(mu_prior, sigma_prior^2) 出发；
    2. 使用 fixation_node=0 做一次贝叶斯更新，其中 0 表示 15x15 几何矩阵中的 O。
    """
    rewards = as_float64_vector(node_rewards, 14, "node_rewards")
    mu_prior = float(explore_params["mu_prior"])
    sigma_prior = float(explore_params["sigma_prior"])
    if sigma_prior <= 0.0:
        raise ValueError(f"sigma_prior must be positive, got {sigma_prior}.")

    mu0 = np.full(14, mu_prior, dtype=np.float64)
    sigma0 = np.full(14, sigma_prior, dtype=np.float64)
    sigma_min_init, alpha_obs_init = _get_update_params(explore_params, "init")
    return bayesian_update(
        mu0,
        sigma0,
        fixation_node=0,
        node_rewards=rewards,
        dist_matrix=dist_matrix,
        sigma_min=sigma_min_init,
        alpha_obs=alpha_obs_init,
    )


def run_trial_forward(
    explore_params: dict,
    node_rewards: np.ndarray,
    fixation_seq: list[int],
    geom: dict,
) -> dict:
    """用 exploration 模型重放一个观测到的 trial。

    关键索引约定：
    - fixation_seq 存储的是任务节点编号 1..14；
    - current_fixation 跟踪的是几何矩阵索引 0..14；
    - mu/sigma 数组始终是面向 14 个任务节点的 0-based 表示。

    返回的轨迹都包含 t=0，也就是中央注视初始化之后的 belief。
    """
    rewards = as_float64_vector(node_rewards, 14, "node_rewards")
    fixation_nodes = as_fixation_list(fixation_seq)
    dist_matrix = np.asarray(geom["dist_matrix"], dtype=np.float64)
    path_indices = np.asarray(geom["path_indices"], dtype=np.int64)
    side_left_mask = np.asarray(geom["side_left_mask"], dtype=np.float64)
    position_class_index = np.asarray(geom["position_class_index"], dtype=np.int64)

    total_steps = len(fixation_nodes)
    mu, sigma = init_belief(rewards, dist_matrix, explore_params)
    mu_path, sigma_path = compute_path_stats(mu, sigma, path_indices)

    mu_traj = np.empty((total_steps + 1, 14), dtype=np.float64)
    sigma_traj = np.empty((total_steps + 1, 14), dtype=np.float64)
    mu_path_traj = np.empty((total_steps + 1, 8), dtype=np.float64)
    sigma_path_traj = np.empty((total_steps + 1, 8), dtype=np.float64)
    fix_prob_seq: list[np.ndarray] = []

    mu_traj[0] = mu
    sigma_traj[0] = sigma
    mu_path_traj[0] = mu_path
    sigma_path_traj[0] = sigma_path
    sigma_min_explore, alpha_obs_explore = _get_update_params(explore_params, "explore")

    # 文档规定 trial 在自由探索前先从中央白点 O 开始，所以 current_fixation
    # 在 t=0 初始化为 O。
    current_fixation = 0
    for t, fixation_node in enumerate(fixation_nodes, start=1):
        # exploration 对数似然使用的是“当前更新之前”的 belief 对真实 fixation
        # 的预测概率，因此这里先算 prob，再执行 bayesian_update。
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
            float(explore_params["beta_side"]),
            float(explore_params["beta_switch"]),
            float(explore_params["beta_class1"]),
            float(explore_params["beta_class2"]),
            float(explore_params["beta_class3"]),
        )
        fix_prob_seq.append(prob)

        # 观察到真实 fixation 之后，对 14 个节点同时进行一次全局更新。
        mu, sigma = bayesian_update(
            mu,
            sigma,
            fixation_node,
            rewards,
            dist_matrix,
            sigma_min_explore,
            alpha_obs_explore,
        )
        mu_path, sigma_path = compute_path_stats(mu, sigma, path_indices)

        mu_traj[t] = mu
        sigma_traj[t] = sigma
        mu_path_traj[t] = mu_path
        sigma_path_traj[t] = sigma_path
        current_fixation = fixation_node

    return {
        "mu_traj": mu_traj,
        "sigma_traj": sigma_traj,
        "mu_path_traj": mu_path_traj,
        "sigma_path_traj": sigma_path_traj,
        "fix_prob_seq": fix_prob_seq,
    }


def save_belief_trajs(belief_trajs: list[dict], path: str) -> None:
    """将 belief 轨迹保存为 `joblib` 文件。

    这里只保存后续 stopping/choice 阶段真正需要的数组。
    `fix_prob_seq` 不保存，因为后两阶段消费的是 belief trajectory，而不是
    exploration logits。
    """
    save_path = Path(path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "belief_trajs": [
            {
                "mu_traj": np.asarray(traj["mu_traj"], dtype=np.float64),
                "sigma_traj": np.asarray(traj["sigma_traj"], dtype=np.float64),
                "mu_path_traj": np.asarray(traj["mu_path_traj"], dtype=np.float64),
                "sigma_path_traj": np.asarray(traj["sigma_path_traj"], dtype=np.float64),
            }
            for traj in belief_trajs
        ],
        "n_trials": int(len(belief_trajs)),
    }
    joblib.dump(payload, save_path, compress=3)


def load_belief_trajs(path: str) -> list[dict]:
    """加载由 `save_belief_trajs()` 保存过的轨迹。"""
    payload = joblib.load(Path(path))
    if not isinstance(payload, dict):
        raise TypeError(f"belief traj file must contain a dict, got {type(payload).__name__}.")
    belief_trajs = payload.get("belief_trajs")
    if not isinstance(belief_trajs, list):
        raise ValueError("belief traj file is missing key 'belief_trajs'.")
    return [
        {
            "mu_traj": np.asarray(traj["mu_traj"], dtype=np.float64),
            "sigma_traj": np.asarray(traj["sigma_traj"], dtype=np.float64),
            "mu_path_traj": np.asarray(traj["mu_path_traj"], dtype=np.float64),
            "sigma_path_traj": np.asarray(traj["sigma_path_traj"], dtype=np.float64),
        }
        for traj in belief_trajs
    ]


def compute_D_seq(mu_path_traj: np.ndarray, sigma_path_traj: np.ndarray) -> np.ndarray:
    """为单个 trial 计算完整的 stopping 特征序列 D_0 ... D_T。

    输入轨迹应当包含 t=0，因此返回的 D_seq 长度也是 T+1。
    这与 `model.md` 中 stopping 标签的定义一致：`y_0, ..., y_T`，且最后一个
    元素为 1。
    """
    mu_path_array = np.asarray(mu_path_traj, dtype=np.float64)
    sigma_path_array = np.asarray(sigma_path_traj, dtype=np.float64)
    if mu_path_array.ndim != 2 or mu_path_array.shape[1] != 8:
        raise ValueError(
            f"mu_path_traj must have shape (T+1, 8), got {mu_path_array.shape}."
        )
    if sigma_path_array.shape != mu_path_array.shape:
        raise ValueError(
            "sigma_path_traj must have the same shape as mu_path_traj, "
            f"got {sigma_path_array.shape} and {mu_path_array.shape}."
        )

    return np.array(
        [
            decision_certainty(mu_path_array[t], sigma_path_array[t])
            for t in range(mu_path_array.shape[0])
        ],
        dtype=np.float64,
    )
