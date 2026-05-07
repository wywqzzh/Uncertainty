# -*- coding: utf-8 -*-
# test_forward_scaling.py — 前向计算与 global_scaling 流程测试
#
# 覆盖：
#   - run_trial_forward_raw: 单 trial 前向，raw regressor 缓存
#   - finalize_trial_fix_prob_seq: 基于 raw regressor + scaler 生成注视概率
#   - _compute_global_scaler_from_trials: 全局 z-score 统计量计算
#   - run_trials_forward: global_scaling 端到端
#   - Numba 内核 vs 前向层 NLL 一致性

from __future__ import annotations

import unittest

import numpy as np

from model.batch import (
    negll_exploration_batch,
    negll_exploration_batch_numba,
    negll_exploration_trial_wrapper,
    prepare_exploration_data,
)
from model.core import fixation_prob, fixation_scores
from model.forward import (
    _compute_global_scaler_from_trials,
    finalize_trial_fix_prob_seq,
    get_update_params,
    init_belief,
    run_trial_forward_raw,
    run_trials_forward,
)
from model.geometry import build_geometry
from model.utils import DEFAULT_MODEL_SPEC, exploration_param_keys, normalize_model_spec


# ── 公共 fixture ────────────────────────────────────────────────────────

EXPLORE_PARAMS = {
    "mu_prior": 3.5,
    "sigma_prior": 3.0,
    "sigma_min_init": 0.05,
    "alpha_obs_init": 1.0,
    "sigma_min_explore": 0.05,
    "alpha_obs_explore": 1.0,
    "beta_v": 0.5,
    "beta_u": -1.0,
    "beta_d": 0.1,
    "beta_side": 0.0,
    "beta_switch": 0.0,
    "beta_class1": 0.0,
    "beta_class2": 0.0,
    "beta_class3": 0.0,
}


class RunTrialForwardRawTests(unittest.TestCase):
    """run_trial_forward_raw 的单元测试。"""

    def setUp(self) -> None:
        self.geom = build_geometry(l=1.0)
        self.node_rewards = np.array(
            [3, 1, 5, 2, 6, 4, 1, 3, 2, 5, 4, 1, 6, 2],
            dtype=np.float64,
        )
        self.fixation_seq = [1, 3, 8]
        self.spec = normalize_model_spec(DEFAULT_MODEL_SPEC)

    def test_trajectory_shapes(self) -> None:
        """轨迹数组的形状应与注视序列长度一致。"""
        T = len(self.fixation_seq)
        result = run_trial_forward_raw(
            EXPLORE_PARAMS, self.node_rewards, self.fixation_seq, self.geom, self.spec
        )
        # T+1 行（初始化 + T 次更新）
        self.assertEqual(result["mu_traj"].shape, (T + 1, 14))
        self.assertEqual(result["sigma_traj"].shape, (T + 1, 14))
        self.assertEqual(result["mu_path_traj"].shape, (T + 1, 8))
        self.assertEqual(result["sigma_path_traj"].shape, (T + 1, 8))
        # T 个 raw regressor
        self.assertEqual(result["raw_reg_traj"].shape, (T, 14, 3))

    def test_current_fix_before_starts_at_O(self) -> None:
        """第一步预测时的当前位置应为中央 O（索引 0）。"""
        result = run_trial_forward_raw(
            EXPLORE_PARAMS, self.node_rewards, self.fixation_seq, self.geom, self.spec
        )
        self.assertEqual(result["current_fix_before"][0], 0)

    def test_current_fix_before_follows_fixation_seq(self) -> None:
        """每步的 current_fix_before 应与前一步注视的节点一致。"""
        result = run_trial_forward_raw(
            EXPLORE_PARAMS, self.node_rewards, self.fixation_seq, self.geom, self.spec
        )
        T = len(self.fixation_seq)
        for t in range(1, T):
            self.assertEqual(result["current_fix_before"][t], self.fixation_seq[t - 1])

    def test_model_spec_in_output(self) -> None:
        """输出应包含规范化后的 model_spec。"""
        result = run_trial_forward_raw(
            EXPLORE_PARAMS, self.node_rewards, self.fixation_seq, self.geom, self.spec
        )
        self.assertIn("model_spec", result)
        self.assertEqual(result["model_spec"]["update_mode"], "separate")

    def test_empty_fixation_seq(self) -> None:
        """空注视序列应只产生初始化步。"""
        result = run_trial_forward_raw(
            EXPLORE_PARAMS, self.node_rewards, [], self.geom, self.spec
        )
        self.assertEqual(result["mu_traj"].shape, (1, 14))  # 仅初始化
        self.assertEqual(result["raw_reg_traj"].shape, (0, 14, 3))


class FinalizeTrialFixProbSeqTests(unittest.TestCase):
    """finalize_trial_fix_prob_seq 的单元测试。"""

    def setUp(self) -> None:
        self.geom = build_geometry(l=1.0)
        self.node_rewards = np.array(
            [3, 1, 5, 2, 6, 4, 1, 3, 2, 5, 4, 1, 6, 2],
            dtype=np.float64,
        )
        self.fixation_seq = [1, 3, 8]
        self.spec = normalize_model_spec(DEFAULT_MODEL_SPEC)
        self.raw_forward = run_trial_forward_raw(
            EXPLORE_PARAMS, self.node_rewards, self.fixation_seq, self.geom, self.spec
        )

    def test_stepwise_zscore_probabilities_sum_to_one(self) -> None:
        """stepwise_zscore 模式下，每步的注视概率和为 1。"""
        fix_prob_seq = finalize_trial_fix_prob_seq(
            self.raw_forward, EXPLORE_PARAMS, self.geom, self.spec
        )
        for t, probs in enumerate(fix_prob_seq):
            self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=10,
                                  msg=f"步 {t} 的概率和不为 1")

    def test_stepwise_zscore_probabilities_are_positive(self) -> None:
        """所有注视概率应 > 0。"""
        fix_prob_seq = finalize_trial_fix_prob_seq(
            self.raw_forward, EXPLORE_PARAMS, self.geom, self.spec
        )
        for t, probs in enumerate(fix_prob_seq):
            self.assertTrue(np.all(probs > 0), f"步 {t} 存在非正概率")

    def test_consistent_with_fixation_prob(self) -> None:
        """finalize 产生的概率应与 core.fixation_prob 端到端结果一致。"""
        fix_prob_seq = finalize_trial_fix_prob_seq(
            self.raw_forward, EXPLORE_PARAMS, self.geom, self.spec
        )
        # 手动计算第一步的概率（当前位置 = O = 0）
        mu = self.raw_forward["mu_traj"][0]
        sigma = self.raw_forward["sigma_traj"][0]
        expected = fixation_prob(
            mu, sigma, current_fixation=0,
            dist_matrix=self.geom["dist_matrix"],
            side_left_mask=self.geom["side_left_mask"],
            position_class_index=self.geom["position_class_index"],
            beta_v=EXPLORE_PARAMS["beta_v"],
            beta_u=EXPLORE_PARAMS["beta_u"],
            beta_d=EXPLORE_PARAMS["beta_d"],
            beta_side=0.0, beta_switch=0.0,
            beta_class1=0.0, beta_class2=0.0, beta_class3=0.0,
            model_spec=self.spec,
        )
        np.testing.assert_array_almost_equal(fix_prob_seq[0], expected, decimal=10)

    def test_global_scaling_requires_scaler(self) -> None:
        """global_scaling 模式下缺少 scaler 应抛出异常。"""
        spec_gs = normalize_model_spec({"normalization": "global_scaling"})
        with self.assertRaises(ValueError):
            finalize_trial_fix_prob_seq(
                self.raw_forward, EXPLORE_PARAMS, self.geom, spec_gs
            )


class ComputeGlobalScalerTests(unittest.TestCase):
    """_compute_global_scaler_from_trials 的测试。"""

    def test_matching_numpy_computation(self) -> None:
        """统计量应与 numpy 手算一致。"""
        # 创建 2 个 trial 的 raw 特征（各 3 步）
        rng = np.random.default_rng(42)
        trajs = [rng.standard_normal((3, 14, 3)).astype(np.float64) for _ in range(2)]
        result = _compute_global_scaler_from_trials(trajs)
        # numpy 手算
        stacked = np.concatenate([t.reshape(-1, 3) for t in trajs], axis=0)
        np.testing.assert_array_almost_equal(result["mean"], np.mean(stacked, axis=0))
        np.testing.assert_array_almost_equal(result["std"], np.std(stacked, axis=0))

    def test_empty_trajs_raises(self) -> None:
        """空 trial 列表应抛出异常。"""
        with self.assertRaises(ValueError):
            _compute_global_scaler_from_trials([])


class RunTrialsForwardGlobalScalingTests(unittest.TestCase):
    """run_trials_forward 在 global_scaling 模式下的端到端测试。"""

    def setUp(self) -> None:
        self.geom = build_geometry(l=1.0)
        self.base_rewards = np.array(
            [3, 1, 5, 2, 6, 4, 1, 3, 2, 5, 4, 1, 6, 2],
            dtype=np.float64,
        )
        self.alt_rewards = np.array(
            [1, 6, 2, 5, 3, 4, 7, 2, 6, 1, 5, 2, 4, 3],
            dtype=np.float64,
        )
        self.trials = [
            {"trial_id": 1, "node_rewards": self.base_rewards,
             "fixation_seq": [1, 3, 8], "chosen_path": (1, 3, 8)},
            {"trial_id": 2, "node_rewards": self.alt_rewards,
             "fixation_seq": [2, 5, 11], "chosen_path": (2, 5, 11)},
        ]

    def test_global_scaling_scaler_is_not_none(self) -> None:
        """global_scaling 模式下应返回非空的 global_scaler。"""
        spec = normalize_model_spec({"normalization": "global_scaling"})
        belief_trajs, global_scaler = run_trials_forward(
            EXPLORE_PARAMS, self.trials, self.geom, spec
        )
        self.assertIsNotNone(global_scaler)
        self.assertIn("mean", global_scaler)
        self.assertIn("std", global_scaler)

    def test_global_scaling_fix_prob_sum_to_one(self) -> None:
        """global_scaling 模式下注视概率仍应和为 1。"""
        spec = normalize_model_spec({"normalization": "global_scaling"})
        belief_trajs, _ = run_trials_forward(
            EXPLORE_PARAMS, self.trials, self.geom, spec
        )
        for traj in belief_trajs:
            for t, probs in enumerate(traj["fix_prob_seq"]):
                self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=10)

    def test_stepwise_zscore_returns_none_scaler(self) -> None:
        """stepwise_zscore 模式下 global_scaler 应为 None。"""
        spec = normalize_model_spec({"normalization": "stepwise_zscore"})
        _, global_scaler = run_trials_forward(
            EXPLORE_PARAMS, self.trials, self.geom, spec
        )
        self.assertIsNone(global_scaler)

    def test_raw_mode_returns_none_scaler(self) -> None:
        """raw 模式下 global_scaler 应为 None。"""
        spec = normalize_model_spec({"normalization": "raw"})
        _, global_scaler = run_trials_forward(
            EXPLORE_PARAMS, self.trials, self.geom, spec
        )
        self.assertIsNone(global_scaler)


class NumbaVsForwardConsistencyTests(unittest.TestCase):
    """Numba 批量 NLL 与前向层逐 trial NLL 在相同输入下应给出一致结果。"""

    def setUp(self) -> None:
        self.geom = build_geometry(l=1.0)
        self.base_rewards = np.array(
            [3, 1, 5, 2, 6, 4, 1, 3, 2, 5, 4, 1, 6, 2],
            dtype=np.float64,
        )
        self.alt_rewards = np.array(
            [1, 6, 2, 5, 3, 4, 7, 2, 6, 1, 5, 2, 4, 3],
            dtype=np.float64,
        )
        self.trials = [
            {"trial_id": 1, "node_rewards": self.base_rewards,
             "fixation_seq": [1, 3, 8], "chosen_path": (1, 3, 8)},
            {"trial_id": 2, "node_rewards": self.alt_rewards,
             "fixation_seq": [2, 5, 11], "chosen_path": (2, 5, 11)},
        ]
        self.spec = normalize_model_spec(DEFAULT_MODEL_SPEC)

    def test_exploration_nll_consistency(self) -> None:
        """exploration NLL：Numba 批量结果与逐 trial wrapper 结果应一致。"""
        # 逐 trial wrapper
        nll_wrapper = negll_exploration_trial_wrapper(
            EXPLORE_PARAMS, self.trials, self.geom, self.spec
        )
        # 批量 Numba
        keys = exploration_param_keys(self.spec)
        prepared = prepare_exploration_data(
            self.trials, self.geom, model_spec=self.spec, param_keys=keys
        )
        param_array = np.array([float(EXPLORE_PARAMS[k]) for k in keys], dtype=np.float64)
        nll_batch = negll_exploration_batch_numba(param_array, prepared)
        self.assertAlmostEqual(nll_wrapper, nll_batch, places=6,
                              msg="Numba 批量 NLL 与逐 trial wrapper 不一致")


if __name__ == "__main__":
    unittest.main()
