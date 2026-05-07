# -*- coding: utf-8 -*-
# test_core_math.py — 核心数学函数单元测试
#
# 本文件覆盖 model/core.py 和 model/utils.py 中未被现有测试文件覆盖的关键函数，
# 按优先级分为：
#   P0 — 数学基础（直接影响拟合结果正确性）
#   P1 — 特征工程和归一化

from __future__ import annotations

import unittest

import numpy as np

from model.core import (
    build_exploration_bias_vector,
    choice_logits_from_regressors,
    decision_certainty,
    normalize_choice_continuous,
    normalize_exploration_continuous,
    obs_noise_sq,
    stop_probability,
)
from model.forward import get_update_params
from model.geometry import (
    LEFT_NODE_IDS,
    POSITION_CLASS_IDS,
    build_geometry,
)
from model.utils import (
    apply_column_scaler,
    node_to_external,
    node_to_internal,
    zscore_matrix_columns,
    zscore_vector,
)


# ═══════════════════════════════════════════════════════════════════════
# P0 — 数学基础
# ═══════════════════════════════════════════════════════════════════════


class ObsNoiseSqTests(unittest.TestCase):
    """观测噪声模型 obs_noise_sq 的单元测试。"""

    def setUp(self) -> None:
        self.geom = build_geometry(l=1.0)
        self.dist_matrix = self.geom["dist_matrix"]

    def test_fixation_on_node_zero_noise(self) -> None:
        """注视节点自身时，d=0，σ_obs² 应等于 σ_min²。"""
        # 注视节点 1（索引1），对自身（索引0 in dist_to_node_1..14 → 1-1=0）
        result = obs_noise_sq(1, self.dist_matrix, sigma_min=2.0, alpha_obs=3.0)
        # dist_matrix[1, 1] = 0 → d²=0 → exp(0)=1 → σ_obs² = 4.0
        self.assertAlmostEqual(result[0], 4.0, places=10)

    def test_shape_is_14(self) -> None:
        """输出 shape 必须为 (14,)。"""
        result = obs_noise_sq(0, self.dist_matrix, sigma_min=0.5, alpha_obs=1.0)
        self.assertEqual(result.shape, (14,))

    def test_closer_nodes_have_lower_noise(self) -> None:
        """距离注视点越近的节点，观测噪声越小。"""
        result = obs_noise_sq(1, self.dist_matrix, sigma_min=0.5, alpha_obs=1.0)
        # 节点 1 自身距离为 0（最小噪声），其他节点距离 > 0（更大噪声）
        node1_idx = 0  # 节点 1 在 0-based 中的索引
        for i in range(14):
            if i != node1_idx:
                self.assertLess(result[node1_idx], result[i],
                                f"节点 1 的噪声应小于节点 {i+1} 的噪声")

    def test_sigma_min_positive_required(self) -> None:
        """sigma_min 必须 > 0。"""
        with self.assertRaises(ValueError):
            obs_noise_sq(1, self.dist_matrix, sigma_min=0.0, alpha_obs=1.0)
        with self.assertRaises(ValueError):
            obs_noise_sq(1, self.dist_matrix, sigma_min=-0.1, alpha_obs=1.0)

    def test_alpha_obs_positive_required(self) -> None:
        """alpha_obs 必须 > 0。"""
        with self.assertRaises(ValueError):
            obs_noise_sq(1, self.dist_matrix, sigma_min=0.5, alpha_obs=0.0)
        with self.assertRaises(ValueError):
            obs_noise_sq(1, self.dist_matrix, sigma_min=0.5, alpha_obs=-1.0)

    def test_noise_floor_is_1e16(self) -> None:
        """噪声方差不能低于 1e-16。"""
        result = obs_noise_sq(1, self.dist_matrix, sigma_min=1e-8, alpha_obs=1e-8)
        self.assertTrue(np.all(result >= 1e-16), "噪声方差不应低于 1e-16")


class GetUpdateParamsTests(unittest.TestCase):
    """get_update_params 的参数映射测试。"""

    def test_single_mode_init_stage(self) -> None:
        """single 模式：初始化阶段返回共用的 sigma_min + alpha_obs。"""
        params = {"sigma_min": 0.5, "alpha_obs": 2.0}
        spec = {"update_mode": "single"}
        s_min, a_obs = get_update_params(params, "init", spec)
        self.assertAlmostEqual(s_min, 0.5)
        self.assertAlmostEqual(a_obs, 2.0)

    def test_single_mode_explore_stage(self) -> None:
        """single 模式：探索阶段返回同一套共用参数。"""
        params = {"sigma_min": 0.5, "alpha_obs": 2.0}
        spec = {"update_mode": "single"}
        s_min, a_obs = get_update_params(params, "explore", spec)
        self.assertAlmostEqual(s_min, 0.5)
        self.assertAlmostEqual(a_obs, 2.0)

    def test_init_sigma_mode_init_stage(self) -> None:
        """init_sigma 模式：初始化阶段使用 sigma_min_init，alpha_obs 共用。"""
        params = {"sigma_min_init": 1.0, "sigma_min_explore": 2.0, "alpha_obs": 3.0}
        spec = {"update_mode": "init_sigma"}
        s_min, a_obs = get_update_params(params, "init", spec)
        self.assertAlmostEqual(s_min, 1.0)
        self.assertAlmostEqual(a_obs, 3.0)

    def test_init_sigma_mode_explore_stage(self) -> None:
        """init_sigma 模式：探索阶段使用 sigma_min_explore，alpha_obs 共用。"""
        params = {"sigma_min_init": 1.0, "sigma_min_explore": 2.0, "alpha_obs": 3.0}
        spec = {"update_mode": "init_sigma"}
        s_min, a_obs = get_update_params(params, "explore", spec)
        self.assertAlmostEqual(s_min, 2.0)
        self.assertAlmostEqual(a_obs, 3.0)

    def test_separate_mode_init_stage(self) -> None:
        """separate 模式：初始化阶段使用完全独立的 sigma_min_init + alpha_obs_init。"""
        params = {"sigma_min_init": 0.5, "alpha_obs_init": 1.0,
                  "sigma_min_explore": 2.0, "alpha_obs_explore": 3.0}
        spec = {"update_mode": "separate"}
        s_min, a_obs = get_update_params(params, "init", spec)
        self.assertAlmostEqual(s_min, 0.5)
        self.assertAlmostEqual(a_obs, 1.0)

    def test_separate_mode_explore_stage(self) -> None:
        """separate 模式：探索阶段使用完全独立的 sigma_min_explore + alpha_obs_explore。"""
        params = {"sigma_min_init": 0.5, "alpha_obs_init": 1.0,
                  "sigma_min_explore": 2.0, "alpha_obs_explore": 3.0}
        spec = {"update_mode": "separate"}
        s_min, a_obs = get_update_params(params, "explore", spec)
        self.assertAlmostEqual(s_min, 2.0)
        self.assertAlmostEqual(a_obs, 3.0)


class BuildExplorationBiasVectorTests(unittest.TestCase):
    """build_exploration_bias_vector 的偏置向量构建测试。"""

    def setUp(self) -> None:
        self.geom = build_geometry(l=1.0)
        self.side_left_mask = self.geom["side_left_mask"]
        self.position_class_index = self.geom["position_class_index"]

    def test_all_biases_disabled_returns_zeros(self) -> None:
        """所有偏置禁用时，返回全零向量。"""
        result = build_exploration_bias_vector(
            current_fixation=1,
            side_left_mask=self.side_left_mask,
            position_class_index=self.position_class_index,
            beta_side=1.0, beta_switch=1.0,
            beta_class1=1.0, beta_class2=1.0, beta_class3=1.0,
            model_spec={"enabled_biases": ()},
        )
        np.testing.assert_array_equal(result, np.zeros(14))

    def test_side_bias_only(self) -> None:
        """仅启用 side 偏置时，左侧节点贡献 = β_side，右侧节点贡献 = 0。"""
        result = build_exploration_bias_vector(
            current_fixation=1,
            side_left_mask=self.side_left_mask,
            position_class_index=self.position_class_index,
            beta_side=0.5, beta_switch=0.0,
            beta_class1=0.0, beta_class2=0.0, beta_class3=0.0,
            model_spec={"enabled_biases": ("side",)},
        )
        left_count = int(np.sum(self.side_left_mask == 1.0))
        right_count = 14 - left_count
        self.assertAlmostEqual(np.sum(result == 0.5), left_count)
        self.assertAlmostEqual(np.sum(result == 0.0), right_count)

    def test_switch_bias_at_central_O_is_zero(self) -> None:
        """当前注视为中央 O 时，switch 偏置对全部节点为 0。"""
        result = build_exploration_bias_vector(
            current_fixation=0,  # 中央 O
            side_left_mask=self.side_left_mask,
            position_class_index=self.position_class_index,
            beta_side=0.0, beta_switch=1.0,
            beta_class1=0.0, beta_class2=0.0, beta_class3=0.0,
            model_spec={"enabled_biases": ("switch",)},
        )
        np.testing.assert_array_equal(result, np.zeros(14))

    def test_switch_bias_crosses_sides(self) -> None:
        """当前注视在左侧时，switch 偏置使右侧节点分数增加。"""
        result = build_exploration_bias_vector(
            current_fixation=1,  # 节点 1 在左侧
            side_left_mask=self.side_left_mask,
            position_class_index=self.position_class_index,
            beta_side=0.0, beta_switch=0.8,
            beta_class1=0.0, beta_class2=0.0, beta_class3=0.0,
            model_spec={"enabled_biases": ("switch",)},
        )
        # 左侧节点的 switch 贡献应为 0，右侧节点应为 0.8
        for i in range(14):
            is_left = self.side_left_mask[i] == 1.0
            if is_left:
                self.assertAlmostEqual(result[i], 0.0)
            else:
                self.assertAlmostEqual(result[i], 0.8)

    def test_class_bias_class4_is_baseline(self) -> None:
        """class 4（内侧叶节点）作为隐式基线，不应贡献额外偏置。"""
        result = build_exploration_bias_vector(
            current_fixation=1,
            side_left_mask=self.side_left_mask,
            position_class_index=self.position_class_index,
            beta_side=0.0, beta_switch=0.0,
            beta_class1=2.0, beta_class2=1.0, beta_class3=0.5,
            model_spec={"enabled_biases": ("class",)},
        )
        # class 4 节点（8,9,12,13 → 0-based 索引 7,8,11,12）应有 0 贡献
        class4_nodes_0based = [n - 1 for n in POSITION_CLASS_IDS[3]]
        for idx in class4_nodes_0based:
            self.assertAlmostEqual(result[idx], 0.0,
                                  msg=f"Class 4 节点 {idx+1} 应为 0")


class DecisionCertaintyTests(unittest.TestCase):
    """决策确定度 D_t 的计算测试。"""

    def test_large_value_gap_gives_large_D(self) -> None:
        """领先路径与次优路径价值差异大时，D_t 应较大。"""
        mu_path = np.array([15.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0], dtype=np.float64)
        sigma_path = np.ones(8, dtype=np.float64)  # 全部相等
        d_t = decision_certainty(mu_path, sigma_path)
        self.assertGreater(d_t, 5.0, "大价值差 + 低不确定性 → D_t 应接近价值差/√2")

    def test_equal_values_gives_zero_D(self) -> None:
        """所有路径 μ 相同时，D_t 应为 0。"""
        mu_path = np.full(8, 10.5, dtype=np.float64)
        sigma_path = np.ones(8, dtype=np.float64)
        d_t = decision_certainty(mu_path, sigma_path)
        self.assertAlmostEqual(d_t, 0.0, places=10)

    def test_positive_when_clear_winner(self) -> None:
        """有明确的领先路径时 D_t > 0。"""
        mu_path = np.array([10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0], dtype=np.float64)
        sigma_path = np.ones(8, dtype=np.float64)
        d_t = decision_certainty(mu_path, sigma_path)
        self.assertGreater(d_t, 0.0)


class StopProbabilityTests(unittest.TestCase):
    """停止概率 sigmoid 函数的测试。"""

    def test_at_threshold_is_approx_half(self) -> None:
        """D_t = θ_stop 时，停止概率应接近 0.5。"""
        p = stop_probability(D_t=1.5, theta_stop=1.5, beta_s=3.0)
        self.assertAlmostEqual(p, 0.5, places=5)

    def test_D_above_threshold_high_probability(self) -> None:
        """D_t 远大于 θ_stop 时，停止概率应接近 1。"""
        p = stop_probability(D_t=5.0, theta_stop=1.5, beta_s=3.0)
        self.assertGreater(p, 0.99)

    def test_D_below_threshold_low_probability(self) -> None:
        """D_t 远小于 θ_stop 时，停止概率应接近 0。"""
        p = stop_probability(D_t=-2.0, theta_stop=1.5, beta_s=3.0)
        self.assertLess(p, 0.01)

    def test_beta_s_positive_required(self) -> None:
        """beta_s 必须 > 0。"""
        with self.assertRaises(ValueError):
            stop_probability(D_t=1.5, theta_stop=1.5, beta_s=0.0)
        with self.assertRaises(ValueError):
            stop_probability(D_t=1.5, theta_stop=1.5, beta_s=-1.0)

    def test_large_beta_s_approaches_hard_threshold(self) -> None:
        """β_s 很大时，行为趋近硬阈值：略微超过 θ_stop 就接近 1。"""
        p_above = stop_probability(D_t=1.6, theta_stop=1.5, beta_s=100.0)
        p_below = stop_probability(D_t=1.4, theta_stop=1.5, beta_s=100.0)
        self.assertGreater(p_above, 0.99)
        self.assertLess(p_below, 0.01)


# ═══════════════════════════════════════════════════════════════════════
# P1 — 特征工程和归一化
# ═══════════════════════════════════════════════════════════════════════


class NormalizeExplorationContinuousTests(unittest.TestCase):
    """exploration 连续 regressor 归一化测试。"""

    def test_raw_mode_is_identity(self) -> None:
        """raw 模式下输出应与输入完全相同。"""
        cont = np.random.randn(14, 3).astype(np.float64)
        result = normalize_exploration_continuous(cont, "raw")
        np.testing.assert_array_equal(result, cont)

    def test_stepwise_zscore_shape_preserved(self) -> None:
        """stepwise_zscore 模式下输出 shape 保持 (14, 3)。"""
        cont = np.random.randn(14, 3).astype(np.float64)
        result = normalize_exploration_continuous(cont, "stepwise_zscore")
        self.assertEqual(result.shape, (14, 3))

    def test_stepwise_zscore_zero_variance_column(self) -> None:
        """z-score 模式下，全等值列应输出全 0。"""
        cont = np.ones((14, 3), dtype=np.float64)
        cont[:, 1] = 5.0  # 第二列全为 5（零方差）
        cont[:, 0] = np.random.randn(14)  # 非零方差
        cont[:, 2] = np.random.randn(14)  # 非零方差
        result = normalize_exploration_continuous(cont, "stepwise_zscore")
        np.testing.assert_array_equal(result[:, 1], np.zeros(14))

    def test_global_scaling_applies_scaler(self) -> None:
        """global_scaling 模式下使用预计算的 mean/std 做缩放。"""
        cont = np.array([[1.0, 2.0, 3.0]] * 14, dtype=np.float64)
        mean = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        std = np.array([0.5, 0.5, 0.5], dtype=np.float64)
        result = normalize_exploration_continuous(cont, "global_scaling",
                                                   global_mean=mean, global_std=std)
        np.testing.assert_array_almost_equal(result, np.zeros((14, 3)))

    def test_global_scaling_requires_scaler(self) -> None:
        """global_scaling 缺少 scaler 时应抛出异常。"""
        cont = np.random.randn(14, 3).astype(np.float64)
        with self.assertRaises(ValueError):
            normalize_exploration_continuous(cont, "global_scaling")


class NormalizeChoiceContinuousTests(unittest.TestCase):
    """choice 连续 regressor 归一化测试。"""

    def test_raw_mode_is_identity(self) -> None:
        cont = np.random.randn(8, 2).astype(np.float64)
        result = normalize_choice_continuous(cont, "raw")
        np.testing.assert_array_equal(result, cont)

    def test_stepwise_zscore_shape_preserved(self) -> None:
        cont = np.random.randn(8, 2).astype(np.float64)
        result = normalize_choice_continuous(cont, "stepwise_zscore")
        self.assertEqual(result.shape, (8, 2))

    def test_wrong_shape_raises(self) -> None:
        """shape 不为 (8,2) 时应抛出异常。"""
        cont = np.random.randn(14, 3).astype(np.float64)
        with self.assertRaises(ValueError):
            normalize_choice_continuous(cont, "raw")


class ChoiceLogitsFromRegressorsTests(unittest.TestCase):
    """choice logits 计算测试。"""

    def test_shape_is_8(self) -> None:
        cont = np.random.randn(8, 2).astype(np.float64)
        result = choice_logits_from_regressors(cont, beta_choice_v=1.0, beta_choice_u=0.0)
        self.assertEqual(result.shape, (8,))

    def test_zero_beta_u_gives_proportional_to_mu(self) -> None:
        """β_u=0 时，logits 应与第一列（μ）成正比。"""
        mu = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=np.float64)
        sigma = np.zeros(8, dtype=np.float64)
        cont = np.column_stack([mu, sigma])
        result = choice_logits_from_regressors(cont, beta_choice_v=2.0, beta_choice_u=0.0)
        np.testing.assert_array_almost_equal(result, 2.0 * mu)

    def test_wrong_shape_raises(self) -> None:
        cont = np.random.randn(14, 2).astype(np.float64)
        with self.assertRaises(ValueError):
            choice_logits_from_regressors(cont, beta_choice_v=1.0, beta_choice_u=0.0)


class ZscoreVectorTests(unittest.TestCase):
    """zscore_vector 的单元测试。"""

    def test_constant_vector_returns_zeros(self) -> None:
        """常向量的 z-score 应为全零（零方差保护）。"""
        result = zscore_vector(np.full(5, 3.0, dtype=np.float64))
        np.testing.assert_array_equal(result, np.zeros(5))

    def test_standardization_mean_zero_std_one(self) -> None:
        """标准 z-score：结果均值为 0、标准差为 1。"""
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
        result = zscore_vector(values)
        self.assertAlmostEqual(float(np.mean(result)), 0.0, places=10)
        self.assertAlmostEqual(float(np.std(result)), 1.0, places=10)

    def test_1d_required(self) -> None:
        """非 1D 输入应抛出异常。"""
        with self.assertRaises(ValueError):
            zscore_vector(np.ones((3, 2), dtype=np.float64))


class ZscoreMatrixColumnsTests(unittest.TestCase):
    """zscore_matrix_columns 的单元测试。"""

    def test_returns_z_mean_std(self) -> None:
        """返回值应为 (z, mean, std) 三元组。"""
        values = np.random.randn(10, 3).astype(np.float64)
        z, mean, std = zscore_matrix_columns(values)
        self.assertEqual(z.shape, (10, 3))
        self.assertEqual(mean.shape, (3,))
        self.assertEqual(std.shape, (3,))

    def test_constant_column_outputs_zero(self) -> None:
        """全等值列的 z-score 应输出全 0。"""
        values = np.ones((5, 3), dtype=np.float64)
        values[:, 1] = 7.0
        z, _, _ = zscore_matrix_columns(values)
        np.testing.assert_array_equal(z[:, 0], np.zeros(5))
        np.testing.assert_array_equal(z[:, 1], np.zeros(5))

    def test_2d_required(self) -> None:
        """非 2D 输入应抛出异常。"""
        with self.assertRaises(ValueError):
            zscore_matrix_columns(np.ones(5, dtype=np.float64))


class NodeIndexConversionTests(unittest.TestCase):
    """node_to_internal / node_to_external 的索引转换测试。"""

    def test_roundtrip(self) -> None:
        """1→0, 14→13 的双向转换。"""
        self.assertEqual(node_to_internal(1), 0)
        self.assertEqual(node_to_external(0), 1)
        self.assertEqual(node_to_internal(14), 13)
        self.assertEqual(node_to_external(13), 14)

    def test_all_valid_roundtrips(self) -> None:
        """所有合法节点 ID 的双向转换应自洽。"""
        for ext in range(1, 15):
            self.assertEqual(node_to_external(node_to_internal(ext)), ext)

    def test_out_of_range_raises(self) -> None:
        """越界输入应抛出 ValueError。"""
        with self.assertRaises(ValueError):
            node_to_internal(0)
        with self.assertRaises(ValueError):
            node_to_internal(15)
        with self.assertRaises(ValueError):
            node_to_external(-1)
        with self.assertRaises(ValueError):
            node_to_external(14)


class ApplyColumnScalerTests(unittest.TestCase):
    """apply_column_scaler 的测试。"""

    def test_known_scaler(self) -> None:
        """使用已知 mean/std 的 scaler 应得到正确结果。"""
        values = np.array([[3.0, 6.0], [5.0, 8.0]], dtype=np.float64)
        mean = np.array([4.0, 7.0], dtype=np.float64)
        std = np.array([1.0, 1.0], dtype=np.float64)
        result = apply_column_scaler(values, mean, std)
        expected = np.array([[-1.0, -1.0], [1.0, 1.0]], dtype=np.float64)
        np.testing.assert_array_almost_equal(result, expected)

    def test_zero_std_column_outputs_zero(self) -> None:
        """std ≤ 1e-12 的列应输出 0。"""
        values = np.array([[5.0, 1.0], [5.0, 2.0]], dtype=np.float64)
        mean = np.array([5.0, 1.5], dtype=np.float64)
        std = np.array([0.0, 0.5], dtype=np.float64)
        result = apply_column_scaler(values, mean, std)
        np.testing.assert_array_equal(result[:, 0], np.zeros(2))

    def test_1d_input(self) -> None:
        """1D 输入也应正确处理。"""
        values = np.array([3.0, 5.0], dtype=np.float64)
        mean = np.array([4.0, 6.0], dtype=np.float64)
        std = np.array([1.0, 1.0], dtype=np.float64)
        result = apply_column_scaler(values, mean, std)
        np.testing.assert_array_almost_equal(result, np.array([-1.0, -1.0]))


if __name__ == "__main__":
    unittest.main()
