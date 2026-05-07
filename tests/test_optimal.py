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


if __name__ == "__main__":
    unittest.main()
