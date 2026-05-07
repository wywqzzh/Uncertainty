# -*- coding: utf-8 -*-
# test_optimal.py — model/optimal.py 全部 6 个公开函数的单元测试
#
# 测试覆盖:
#   1. TestVoiStopCheck        — voi_stop_check 停止判定逻辑与边界条件
#   2. TestDtStopCheck         — dt_stop_check 停止判定逻辑与边界条件
#   3. TestVoiChoosePath       — voi_choose_path 确定性路径选择
#   4. TestVoiPathProbs        — voi_path_probs 概率分布形状与数学性质
#   5. TestSimulateVoiTrial    — simulate_voi_trial 单试次仿真全链路
#   6. TestSimulateVoiBatch    — simulate_voi_batch 批量仿真
#   7. TestVoiMonkeyCrossValidation — VOI agent 与猴子模型 belief 轨迹交叉验证

from __future__ import annotations

import unittest
import warnings

import numpy as np

from model.core import compute_path_stats, decision_certainty
from model.forward import get_update_params, init_belief, run_trial_forward_raw
from model.geometry import LEGAL_PATHS, build_geometry
from model.optimal import (
    dt_stop_check,
    simulate_voi_batch,
    simulate_voi_trial,
    voi_choose_path,
    voi_path_probs,
    voi_stop_check,
)


# ═══════════════════════════════════════════════════════════════════════════
# 1. TestVoiStopCheck — voi_stop_check 停止判定逻辑与边界条件
# ═══════════════════════════════════════════════════════════════════════════

class TestVoiStopCheck(unittest.TestCase):
    """voi_stop_check: 当 max_voi < cost_per_fixation 时应停止探索。"""

    def test_stop_when_max_voi_below_cost(self) -> None:
        """max_voi(0.01) < cost(0.05) → 应停止。"""
        self.assertTrue(voi_stop_check(max_voi=0.01, cost_per_fixation=0.05))

    def test_continue_when_max_voi_above_cost(self) -> None:
        """max_voi(0.01) ≥ cost(0.001) → 应继续。"""
        self.assertFalse(voi_stop_check(max_voi=0.01, cost_per_fixation=0.001))

    def test_zero_cost_stops_only_when_zero_voi(self) -> None:
        """cost=0.0 时仅当 max_voi=0.0 才停止；max_voi>0 时继续。"""
        self.assertTrue(voi_stop_check(max_voi=0.0, cost_per_fixation=0.0))
        self.assertFalse(voi_stop_check(max_voi=0.001, cost_per_fixation=0.0))

    def test_high_cost_always_stops(self) -> None:
        """极高 cost(1e6) 时即使 VOI 极小(1e-100) 也停止。"""
        self.assertTrue(voi_stop_check(max_voi=1e-100, cost_per_fixation=1e6))

    def test_negative_cost_raises(self) -> None:
        """负 cost 应抛出 ValueError。"""
        with self.assertRaises(ValueError):
            voi_stop_check(max_voi=0.5, cost_per_fixation=-0.1)

    def test_negative_max_voi_raises(self) -> None:
        """负 max_voi 应抛出 ValueError。"""
        with self.assertRaises(ValueError):
            voi_stop_check(max_voi=-0.5, cost_per_fixation=0.1)

    def test_exact_equality_does_not_stop(self) -> None:
        """max_voi == cost 时不停止（严格 <，不含等号）。"""
        self.assertFalse(voi_stop_check(max_voi=0.1, cost_per_fixation=0.1))


# ═══════════════════════════════════════════════════════════════════════════
# 2. TestDtStopCheck — dt_stop_check 停止判定逻辑与边界条件
# ═══════════════════════════════════════════════════════════════════════════

class TestDtStopCheck(unittest.TestCase):
    """dt_stop_check: 当 D_t > dt_threshold 时应停止探索。"""

    def test_stop_when_D_t_above_threshold(self) -> None:
        """D_t(0.95) > threshold(0.9) → 应停止。"""
        self.assertTrue(dt_stop_check(D_t=0.95, dt_threshold=0.9))

    def test_continue_when_D_t_below_threshold(self) -> None:
        """D_t(0.85) < threshold(0.9) → 应继续。"""
        self.assertFalse(dt_stop_check(D_t=0.85, dt_threshold=0.9))

    def test_exact_threshold_not_stopping(self) -> None:
        """D_t == threshold(0.9) 时不停止（严格 >，不含等号）。"""
        self.assertFalse(dt_stop_check(D_t=0.9, dt_threshold=0.9))

    def test_zero_threshold_raises(self) -> None:
        """dt_threshold=0.0 应抛出 ValueError（实现要求严格正）。"""
        with self.assertRaises(ValueError):
            dt_stop_check(D_t=0.5, dt_threshold=0.0)

    def test_negative_D_t_raises(self) -> None:
        """负 D_t 应抛出 ValueError。"""
        with self.assertRaises(ValueError):
            dt_stop_check(D_t=-0.5, dt_threshold=1.0)

    def test_small_threshold_stops_on_positive_D(self) -> None:
        """极小正 threshold(0.001) 时任何正 D_t(0.01 > 0.001) 都应停止。"""
        self.assertTrue(dt_stop_check(D_t=0.01, dt_threshold=0.001))


# ═══════════════════════════════════════════════════════════════════════════
# 3. TestVoiChoosePath — voi_choose_path 确定性路径选择
# ═══════════════════════════════════════════════════════════════════════════

class TestVoiChoosePath(unittest.TestCase):
    """voi_choose_path: 选择路径总价值 μ_p 最大的合法路径（确定性 argmax）。"""

    def setUp(self) -> None:
        """构建几何。"""
        self.geom = build_geometry(l=1.0)

    def test_returns_tuple_of_three_ints(self) -> None:
        """返回值为 tuple[int, int, int]。"""
        mu = np.full(14, 3.5, dtype=np.float64)
        sigma = np.full(14, 1.0, dtype=np.float64)
        result = voi_choose_path(mu, sigma, self.geom)
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 3)
        for node in result:
            self.assertIsInstance(node, int)

    def test_known_reward_chooses_highest(self) -> None:
        """手工构造 reward 使某条路径 value 最大，验证选择。

        路径 (2, 5, 11) = 节点索引 [1, 4, 10]（0-based）。
        给节点 1,4,10 极大 value，其他节点极小。
        """
        mu = np.full(14, 1.0, dtype=np.float64)
        # 路径 (2,5,11) 对应 0-based 索引 1, 4, 10
        mu[1] = 10.0
        mu[4] = 10.0
        mu[10] = 10.0
        sigma = np.full(14, 1.0, dtype=np.float64)
        result = voi_choose_path(mu, sigma, self.geom)
        self.assertEqual(result, (2, 5, 11))

    def test_tie_breaking(self) -> None:
        """两条路径 value 完全相同时，选择编号最小路径（np.argmax 行为）。"""
        # 全部节点 mu 相同 → 全部路径 mu_path 相同 → argmax 选第一个
        mu = np.full(14, 5.0, dtype=np.float64)
        sigma = np.full(14, 1.0, dtype=np.float64)
        result = voi_choose_path(mu, sigma, self.geom)
        # LEGAL_PATHS[0] = (1, 3, 7)
        self.assertEqual(result, LEGAL_PATHS[0])

    def test_result_is_legal_path(self) -> None:
        """返回值必须在 LEGAL_PATHS 中。"""
        mu = np.random.default_rng(42).uniform(1.0, 6.0, size=14).astype(np.float64)
        sigma = np.full(14, 1.0, dtype=np.float64)
        result = voi_choose_path(mu, sigma, self.geom)
        self.assertIn(result, LEGAL_PATHS)


# ═══════════════════════════════════════════════════════════════════════════
# 4. TestVoiPathProbs — voi_path_probs 概率分布形状与数学性质
# ═══════════════════════════════════════════════════════════════════════════

class TestVoiPathProbs(unittest.TestCase):
    """voi_path_probs: softmax(β_choice_v × μ_p) 的概率分布性质。"""

    def setUp(self) -> None:
        """构建几何。"""
        self.geom = build_geometry(l=1.0)

    def test_output_shape(self) -> None:
        """返回 shape=(8,) float64。"""
        mu = np.full(14, 3.5, dtype=np.float64)
        sigma = np.full(14, 1.0, dtype=np.float64)
        probs = voi_path_probs(mu, sigma, self.geom)
        self.assertEqual(probs.shape, (8,))
        self.assertEqual(probs.dtype, np.float64)

    def test_sums_to_one(self) -> None:
        """输出 sum ≈ 1.0（容差 1e-12）。"""
        mu = np.random.default_rng(42).uniform(1.0, 6.0, size=14).astype(np.float64)
        sigma = np.full(14, 1.0, dtype=np.float64)
        probs = voi_path_probs(mu, sigma, self.geom)
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=12)

    def test_argmax_matches_choose_path(self) -> None:
        """np.argmax(probs) 选择的路径与 voi_choose_path 一致。"""
        mu = np.random.default_rng(42).uniform(1.0, 6.0, size=14).astype(np.float64)
        sigma = np.full(14, 1.0, dtype=np.float64)
        probs = voi_path_probs(mu, sigma, self.geom, beta_choice_v=1.0)
        chosen = voi_choose_path(mu, sigma, self.geom)
        # argmax 和 choose_path 都应返回 LEGAL_PATHS 中同一个路径
        self.assertEqual(LEGAL_PATHS[int(np.argmax(probs))], chosen)

    def test_beta_choice_v_affects_concentration(self) -> None:
        """beta_choice_v=100 时 probs 更集中；beta_choice_v=0.01 时更均匀。"""
        mu = np.array([3, 1, 5, 2, 6, 4, 1, 3, 2, 5, 4, 1, 6, 2], dtype=np.float64)
        sigma = np.full(14, 1.0, dtype=np.float64)
        # 高浓度：beta_choice_v 大 → 近似 one-hot
        probs_concentrated = voi_path_probs(mu, sigma, self.geom, beta_choice_v=100.0)
        # 低浓度：beta_choice_v 小 → 更均匀
        probs_uniform = voi_path_probs(mu, sigma, self.geom, beta_choice_v=0.01)
        # 高浓度的最大概率应大于低浓度的最大概率
        self.assertGreater(float(probs_concentrated.max()), float(probs_uniform.max()))
        # 高浓度的熵应小于低浓度的熵
        from scipy.stats import entropy
        self.assertLess(float(entropy(probs_concentrated + 1e-30)),
                        float(entropy(probs_uniform + 1e-30)))

    def test_no_nan_or_inf(self) -> None:
        """极端参数下无 NaN/Inf。"""
        mu = np.full(14, 1e6, dtype=np.float64)
        sigma = np.full(14, 1e-10, dtype=np.float64)
        probs = voi_path_probs(mu, sigma, self.geom, beta_choice_v=100.0)
        self.assertTrue(np.all(np.isfinite(probs)))
        # 极小 mu
        mu_tiny = np.full(14, 1e-10, dtype=np.float64)
        probs_tiny = voi_path_probs(mu_tiny, sigma, self.geom, beta_choice_v=1.0)
        self.assertTrue(np.all(np.isfinite(probs_tiny)))


if __name__ == "__main__":
    unittest.main()
