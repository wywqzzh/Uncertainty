# -*- coding: utf-8 -*-
# test_distribution.py — 行为分布统计检验函数测试
#
# 测试 model/distribution.py 中的全部 5 个公开函数：
#   1. compare_exploration_length — 探索长度分布对比
#   2. compare_fixation_probability — 注视概率分布对比
#   3. compare_path_choice — 路径选择分布对比
#   4. bh_fdr_correct — BH-FDR 多重检验校正
#   5. compute_multi_seed_robustness — 多 seed 稳健性汇总

from __future__ import annotations

import unittest

import numpy as np

from model.constants import NODE_COUNT, PATH_COUNT
from model.distribution import (
    bh_fdr_correct,
    compare_exploration_length,
    compare_fixation_probability,
    compare_path_choice,
    compute_multi_seed_robustness,
)
from model.geometry import LEGAL_PATHS


# ═══════════════════════════════════════════════════════════════════════
# 1. 探索长度分布对比测试
# ═══════════════════════════════════════════════════════════════════════

class TestCompareExplorationLength(unittest.TestCase):
    """测试 compare_exploration_length()。"""

    def test_identical_distributions(self) -> None:
        """相同分布 → KS p > 0.05, Cohen's d ≈ 0, Wasserstein ≈ 0。"""
        rng = np.random.default_rng(42)
        data = rng.poisson(5, size=500).tolist()
        result = compare_exploration_length(data, data)
        self.assertGreater(result["ks_pvalue"], 0.05)
        self.assertAlmostEqual(result["cohens_d"], 0.0, places=5)
        self.assertAlmostEqual(result["wasserstein"], 0.0, places=5)

    def test_different_distributions(self) -> None:
        """明显不同的分布 → KS p < 0.05。"""
        rng = np.random.default_rng(42)
        sim = rng.poisson(5, size=500).tolist()
        data = rng.poisson(10, size=500).tolist()
        result = compare_exploration_length(sim, data)
        self.assertLess(result["ks_pvalue"], 0.05)
        # sim_mean < data_mean → Cohen's d < 0
        self.assertLess(result["cohens_d"], 0.0)
        self.assertGreater(result["wasserstein"], 0.0)

    def test_empty_inputs(self) -> None:
        """空列表输入不报错，返回零值。"""
        result = compare_exploration_length([], [])
        self.assertEqual(result["ks_stat"], 0.0)
        self.assertEqual(result["ks_pvalue"], 1.0)
        self.assertEqual(result["wasserstein"], 0.0)
        self.assertEqual(result["cohens_d"], 0.0)
        self.assertEqual(len(result["ecdf_x"]), 0)

    def test_single_element(self) -> None:
        """单元素列表可计算。"""
        result = compare_exploration_length([5], [10])
        # KS 检验对单元素样本也可运行，p 值应该存在
        self.assertIn("ks_stat", result)
        self.assertIn("ks_pvalue", result)

    def test_ecdf_shape(self) -> None:
        """ecdf_x, sim_ecdf, data_ecdf 长度合理。"""
        result = compare_exploration_length([1, 2, 3, 4, 5], [3, 4, 5, 6, 7])
        # x_grid 为两样本的并集唯一值
        n_unique = len(result["ecdf_x"])
        self.assertEqual(len(result["sim_ecdf"]), n_unique)
        self.assertEqual(len(result["data_ecdf"]), n_unique)
        # ECDF 值应在 [0, 1]
        self.assertTrue(np.all(result["sim_ecdf"] >= 0))
        self.assertTrue(np.all(result["sim_ecdf"] <= 1))
        self.assertTrue(np.all(result["data_ecdf"] >= 0))
        self.assertTrue(np.all(result["data_ecdf"] <= 1))

    def test_cohens_d_sign(self) -> None:
        """sim_mean > data_mean 时 d > 0，反之 < 0。"""
        # sim 均值 8 > data 均值 5（使用有方差的样本）
        rng = np.random.default_rng(42)
        sim = (rng.normal(8.0, 1.0, size=100)).tolist()
        data = (rng.normal(5.0, 1.0, size=100)).tolist()
        result_high = compare_exploration_length(sim, data)
        self.assertGreater(result_high["cohens_d"], 0.0)
        # sim 均值 3 < data 均值 6
        sim2 = (rng.normal(3.0, 1.0, size=100)).tolist()
        data2 = (rng.normal(6.0, 1.0, size=100)).tolist()
        result_low = compare_exploration_length(sim2, data2)
        self.assertLess(result_low["cohens_d"], 0.0)


# ═══════════════════════════════════════════════════════════════════════
# 2. 注视概率分布对比测试
# ═══════════════════════════════════════════════════════════════════════

class TestCompareFixationProbability(unittest.TestCase):
    """测试 compare_fixation_probability()。"""

    def _make_trials(self, fix_seqs: list[list[int]]) -> list[dict]:
        """从注视序列列表构建试次字典列表。"""
        return [{"fixation_seq": seq} for seq in fix_seqs]

    def test_freq_matrix_shape(self) -> None:
        """返回的 freq_matrix 形状 = (14, max_steps)。"""
        max_steps = 10
        sim = self._make_trials([[1, 2, 3], [4, 5, 6]])
        data = self._make_trials([[7, 8, 9], [10, 11, 12]])
        result = compare_fixation_probability(sim, data, max_steps=max_steps)
        self.assertEqual(result["sim_freq_matrix"].shape, (NODE_COUNT, max_steps))
        self.assertEqual(result["data_freq_matrix"].shape, (NODE_COUNT, max_steps))

    def test_freq_matrix_row_sums_approx_one(self) -> None:
        """每步（列）的 14 节点行和 ≈ 1.0（每个试次每步恰好注视 1 个节点）。"""
        max_steps = 5
        # 所有试次都有足够长的 fixation_seq
        sim = self._make_trials([
            [1, 2, 3, 4, 5],
            [6, 7, 8, 9, 10],
            [11, 12, 13, 14, 1],
        ])
        result = compare_fixation_probability(sim, sim, max_steps=max_steps)
        freq = result["sim_freq_matrix"]
        # 每列的行和应 ≈ 1.0（因为每个试次每步恰好注视 1 个节点）
        for t in range(max_steps):
            col_sum = float(freq[:, t].sum())
            self.assertAlmostEqual(col_sum, 1.0, places=5)

    def test_identical_fixation(self) -> None:
        """相同 fixation_seq → χ² p > 0.05。"""
        trials = self._make_trials([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        result = compare_fixation_probability(trials, trials, max_steps=5)
        # 完全相同的注视模式，p 值应该较大
        self.assertGreater(result["chi2_pvalue"], 0.01)

    def test_different_fixation(self) -> None:
        """明显不同的注视模式 → χ² p < 0.05。"""
        # sim 总是看 1 号节点，data 总是看 14 号节点
        sim = self._make_trials([[1, 1, 1]] * 50)
        data = self._make_trials([[14, 14, 14]] * 50)
        result = compare_fixation_probability(sim, data, max_steps=5)
        self.assertLess(result["chi2_pvalue"], 0.05)

    def test_empty_trials(self) -> None:
        """空列表输入返回零矩阵和零统计量。"""
        result = compare_fixation_probability([], [], max_steps=5)
        self.assertEqual(result["chi2_stat"], 0.0)
        self.assertEqual(result["chi2_pvalue"], 1.0)
        self.assertEqual(result["cramers_v"], 0.0)
        self.assertEqual(result["sim_freq_matrix"].shape, (NODE_COUNT, 5))

    def test_cramers_v_range(self) -> None:
        """Cramér's V ∈ [0, 1]。"""
        sim = self._make_trials([[1, 2, 3]] * 30)
        data = self._make_trials([[14, 13, 12]] * 30)
        result = compare_fixation_probability(sim, data)
        self.assertGreaterEqual(result["cramers_v"], 0.0)
        self.assertLessEqual(result["cramers_v"], 1.0)


# ═══════════════════════════════════════════════════════════════════════
# 3. 路径选择分布对比测试
# ═══════════════════════════════════════════════════════════════════════

class TestComparePathChoice(unittest.TestCase):
    """测试 compare_path_choice()。"""

    def _make_trials(self, paths: list[tuple]) -> list[dict]:
        """从路径列表构建试次字典列表。"""
        return [{"chosen_path": p} for p in paths]

    def test_path_freq_covers_all_legal(self) -> None:
        """freq dict 键集合 = LEGAL_PATHS 的 8 条路径。"""
        # 使用均匀分布的路径选择
        all_paths = [LEGAL_PATHS[i % len(LEGAL_PATHS)] for i in range(40)]
        trials = self._make_trials(all_paths)
        result = compare_path_choice(trials, trials)
        self.assertEqual(set(result["sim_path_freq"].keys()), set(LEGAL_PATHS))
        self.assertEqual(set(result["data_path_freq"].keys()), set(LEGAL_PATHS))

    def test_path_freq_sums_to_one(self) -> None:
        """sim_path_freq 和 data_path_freq 各自 sum ≈ 1.0。"""
        all_paths = [LEGAL_PATHS[i % len(LEGAL_PATHS)] for i in range(40)]
        trials = self._make_trials(all_paths)
        result = compare_path_choice(trials, trials)
        # 频率之和 ≈ 1.0
        sim_sum = sum(result["sim_path_freq"].values())
        data_sum = sum(result["data_path_freq"].values())
        self.assertAlmostEqual(sim_sum, 1.0, places=5)
        self.assertAlmostEqual(data_sum, 1.0, places=5)

    def test_identical_paths(self) -> None:
        """相同路径选择 → χ² p > 0.05。"""
        all_paths = [LEGAL_PATHS[i % len(LEGAL_PATHS)] for i in range(40)]
        trials = self._make_trials(all_paths)
        result = compare_path_choice(trials, trials)
        # 完全相同的路径分布，p 值应较大
        self.assertGreater(result["chi2_pvalue"], 0.01)

    def test_different_paths(self) -> None:
        """极端不同的路径选择 → χ² p < 0.05。"""
        # sim 全选路径 1，data 全选路径 8
        sim = self._make_trials([LEGAL_PATHS[0]] * 100)
        data = self._make_trials([LEGAL_PATHS[-1]] * 100)
        result = compare_path_choice(sim, data)
        self.assertLess(result["chi2_pvalue"], 0.05)

    def test_empty_trials(self) -> None:
        """空列表返回零频率零统计量。"""
        result = compare_path_choice([], [])
        self.assertEqual(result["chi2_stat"], 0.0)
        self.assertEqual(result["chi2_pvalue"], 1.0)
        self.assertEqual(result["cramers_v"], 0.0)
        # 频率字典覆盖全部 LEGAL_PATHS，值为 0
        for path in LEGAL_PATHS:
            self.assertEqual(result["sim_path_freq"][path], 0.0)
            self.assertEqual(result["data_path_freq"][path], 0.0)

    def test_cramers_v_range(self) -> None:
        """Cramér's V ∈ [0, 1]。"""
        sim = self._make_trials([LEGAL_PATHS[0]] * 50)
        data = self._make_trials([LEGAL_PATHS[-1]] * 50)
        result = compare_path_choice(sim, data)
        self.assertGreaterEqual(result["cramers_v"], 0.0)
        self.assertLessEqual(result["cramers_v"], 1.0)


# ═══════════════════════════════════════════════════════════════════════
# 4. BH-FDR 校正测试
# ═══════════════════════════════════════════════════════════════════════

class TestBhFdrCorrect(unittest.TestCase):
    """测试 bh_fdr_correct()。"""

    def test_no_correction_needed(self) -> None:
        """全部 > 0.05 的 p 值 → corrected 全 > 0.05。"""
        pvalues = [0.5, 0.6, 0.7, 0.8]
        result = bh_fdr_correct(pvalues)
        self.assertTrue(np.all(result["corrected_pvalues"] > 0.05))
        self.assertTrue(np.all(~result["rejected"]))

    def test_correction_works(self) -> None:
        """[0.01, 0.04, 0.03] → 校正后最显著者 < 0.05。"""
        pvalues = [0.01, 0.04, 0.03]
        result = bh_fdr_correct(pvalues)
        # 最小 p 值校正后 = 0.01 * 3 / 1 = 0.03 < 0.05
        self.assertLess(float(result["corrected_pvalues"].min()), 0.05)
        self.assertTrue(np.any(result["rejected"]))

    def test_monotonicity(self) -> None:
        """校正后 p 值满足 step-down 单调性。"""
        pvalues = [0.01, 0.04, 0.03]
        result = bh_fdr_correct(pvalues)
        # 排序后的校正 p 值应单调递增
        sorted_corrected = np.sort(result["corrected_pvalues"])
        for i in range(len(sorted_corrected) - 1):
            self.assertLessEqual(sorted_corrected[i], sorted_corrected[i + 1])

    def test_empty_inputs(self) -> None:
        """空列表返回空数组。"""
        result = bh_fdr_correct([])
        self.assertEqual(len(result["corrected_pvalues"]), 0)
        self.assertEqual(len(result["rejected"]), 0)

    def test_single_pvalue(self) -> None:
        """单个 p 值校正后 = 原值。"""
        result = bh_fdr_correct([0.03])
        self.assertAlmostEqual(float(result["corrected_pvalues"][0]), 0.03)

    def test_rejected_mask(self) -> None:
        """rejected 布尔数组与校正后 p < 0.05 一致。"""
        pvalues = [0.001, 0.5, 0.02]
        result = bh_fdr_correct(pvalues)
        for i in range(len(pvalues)):
            expected = result["corrected_pvalues"][i] < 0.05
            self.assertEqual(bool(result["rejected"][i]), bool(expected))

    def test_all_same_pvalues(self) -> None:
        """全同 p 值 [0.5, 0.5, 0.5]，校正后值 = [0.5, 0.5, 0.5]。"""
        result = bh_fdr_correct([0.5, 0.5, 0.5])
        np.testing.assert_array_almost_equal(result["corrected_pvalues"], [0.5, 0.5, 0.5])


# ═══════════════════════════════════════════════════════════════════════
# 5. 多 seed 稳健性测试
# ═══════════════════════════════════════════════════════════════════════

class TestComputeMultiSeedRobustness(unittest.TestCase):
    """测试 compute_multi_seed_robustness()。"""

    def test_consistent_conclusion(self) -> None:
        """全部 seed p > 0.05 → conclusion_consistent=True。"""
        per_seed = {
            0: {"ks_pvalue": 0.20, "cohens_d": 0.1},
            1: {"ks_pvalue": 0.30, "cohens_d": 0.05},
            2: {"ks_pvalue": 0.50, "cohens_d": 0.08},
        }
        result = compute_multi_seed_robustness(per_seed, "ks", "ks_pvalue")
        self.assertTrue(result["conclusion_consistent"])
        self.assertEqual(result["n_seeds"], 3)

    def test_inconsistent_conclusion(self) -> None:
        """部分 seed p < 0.05 → conclusion_consistent=False。"""
        per_seed = {
            0: {"ks_pvalue": 0.01, "cohens_d": 0.5},
            1: {"ks_pvalue": 0.30, "cohens_d": 0.05},
            2: {"ks_pvalue": 0.50, "cohens_d": 0.08},
        }
        result = compute_multi_seed_robustness(per_seed, "ks", "ks_pvalue")
        self.assertFalse(result["conclusion_consistent"])

    def test_fdr_applied(self) -> None:
        """返回的 corrected_pvalues 为 BH-FDR 校正后结果。"""
        per_seed = {
            0: {"ks_pvalue": 0.01, "cohens_d": 0.5},
            1: {"ks_pvalue": 0.04, "cohens_d": 0.3},
            2: {"ks_pvalue": 0.03, "cohens_d": 0.4},
        }
        result = compute_multi_seed_robustness(per_seed, "ks", "ks_pvalue")
        # 校正后 p 值应存在且长度与 seed 数相同
        self.assertEqual(len(result["corrected_pvalues"]), 3)
        # 校正后 p 值应 ≥ 原始 p 值（FDR 保守性）
        for i, seed in enumerate(sorted(per_seed.keys())):
            self.assertGreaterEqual(
                result["corrected_pvalues"][i],
                per_seed[seed]["ks_pvalue"] * (1 - 1e-10),  # 容差
            )

    def test_effect_size_stats(self) -> None:
        """effect_size_mean/std 正确计算。"""
        per_seed = {
            0: {"ks_pvalue": 0.10, "cohens_d": 0.2},
            1: {"ks_pvalue": 0.20, "cohens_d": 0.4},
            2: {"ks_pvalue": 0.30, "cohens_d": 0.6},
        }
        result = compute_multi_seed_robustness(per_seed, "ks", "ks_pvalue")
        self.assertEqual(result["effect_size_key"], "cohens_d")
        self.assertAlmostEqual(result["effect_size_mean"], 0.4, places=5)
        # std(ddof=1) of [0.2, 0.4, 0.6]
        expected_std = float(np.std([0.2, 0.4, 0.6], ddof=1))
        self.assertAlmostEqual(result["effect_size_std"], expected_std, places=5)

    def test_empty_inputs(self) -> None:
        """空 per_seed_results 返回空结构。"""
        result = compute_multi_seed_robustness({}, "ks", "ks_pvalue")
        self.assertEqual(result["n_seeds"], 0)
        self.assertTrue(result["conclusion_consistent"])
        self.assertEqual(len(result["corrected_pvalues"]), 0)

    def test_all_significant_consistent(self) -> None:
        """全部 seed p < 0.05 → conclusion_consistent=True。"""
        per_seed = {
            0: {"chi2_pvalue": 0.001, "cramers_v": 0.3},
            1: {"chi2_pvalue": 0.002, "cramers_v": 0.25},
        }
        result = compute_multi_seed_robustness(per_seed, "chi2", "chi2_pvalue")
        self.assertTrue(result["conclusion_consistent"])


if __name__ == "__main__":
    unittest.main()
