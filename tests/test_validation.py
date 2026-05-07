# -*- coding: utf-8 -*-
# test_validation.py — model/validation.py 全部公开函数的单元测试
#
# 测试覆盖:
#   1. TestModelSpecCartesian        — 笛卡尔积 model_spec 生成器
#   2. TestDestructiveControls        — 破坏性对照参数生成器
#   3. TestSimulateMonkeyMultiSeed   — 多 seed 仿真
#   4. TestComputeValidationMetrics  — 验证指标计算
#   5. TestModelSpecVariants          — model_spec 变体集成测试

from __future__ import annotations

import unittest

import numpy as np

from model.constants import EXPLORE_BOUNDS_BASE, CHOICE_BOUNDS, STOP_BOUNDS
from model.geometry import LEGAL_PATHS, build_geometry
from model.simulate import simulate_trial
from model.utils import normalize_model_spec
from model.validation import (
    compute_validation_metrics,
    generate_destructive_controls,
    generate_model_spec_cartesian,
    simulate_monkey_multi_seed,
)


# ── 通用测试数据 ───────────────────────────────────────────────────────

def _make_default_params() -> tuple[dict, dict, dict, dict]:
    """构造默认的猴子模型参数和 model_spec。"""
    model_spec = normalize_model_spec({
        "update_mode": "separate",
        "normalization": "stepwise_zscore",
        "enabled_biases": ("side", "switch", "class"),
    })
    explore_params = {
        "sigma_prior": 10.0,
        "mu_prior": 3.5,
        "sigma_min_init": 0.5,
        "alpha_obs_init": 0.3,
        "sigma_min_explore": 0.5,
        "alpha_obs_explore": 0.3,
        "beta_v": 1.0,
        "beta_u": 0.5,
        "beta_d": 0.5,
        "beta_side": 0.3,
        "beta_switch": -0.8,
        "beta_class1": 2.1,
        "beta_class2": 1.4,
        "beta_class3": 1.0,
    }
    stop_params = {"theta_stop": 1.5, "beta_s": 3.0}
    choice_params = {"beta_choice_v": 1.0, "beta_choice_u": -0.5}
    return explore_params, stop_params, choice_params, model_spec


def _make_test_trials(n_trials: int = 3) -> list[dict]:
    """构造测试用的试次列表（含 node_rewards 和 fixation_seq）。"""
    rng = np.random.default_rng(42)
    trials = []
    for _ in range(n_trials):
        rewards = rng.uniform(1.0, 6.0, size=14).astype(np.float64)
        # 生成 3-5 步的注视序列
        fix_len = int(rng.integers(3, 6))
        fixation_seq = [int(rng.integers(1, 15)) for _ in range(fix_len)]
        # 选择一条随机合法路径
        chosen_path = LEGAL_PATHS[int(rng.integers(0, len(LEGAL_PATHS)))]
        trials.append({
            "node_rewards": rewards,
            "fixation_seq": fixation_seq,
            "chosen_path": chosen_path,
        })
    return trials


GEOM = build_geometry(l=1.0)


# ═══════════════════════════════════════════════════════════════════════════
# 1. TestModelSpecCartesian — 笛卡尔积生成器
# ═══════════════════════════════════════════════════════════════════════════

class TestModelSpecCartesian(unittest.TestCase):
    """generate_model_spec_cartesian() 测试。"""

    def test_default_returns_4(self) -> None:
        """默认调用 (1×2×2) 返回 4 个 spec。"""
        specs = generate_model_spec_cartesian()
        self.assertEqual(len(specs), 4)

    def test_custom_update_modes(self) -> None:
        """自定义 update_modes=("single","separate") → 2×2×2=8。"""
        specs = generate_model_spec_cartesian(
            update_modes=("single", "separate"),
        )
        self.assertEqual(len(specs), 8)

    def test_all_specs_normalized(self) -> None:
        """每个 spec 都通过 normalize_model_spec 校验（无异常即通过）。"""
        specs = generate_model_spec_cartesian(
            update_modes=("single", "separate", "init_sigma"),
            normalizations=("raw", "stepwise_zscore"),
            bias_combos=("all", "none"),
        )
        for spec in specs:
            # 如果 normalize_model_spec 能正常返回，说明格式合法
            self.assertIn("update_mode", spec)
            self.assertIn("normalization", spec)
            self.assertIn("enabled_biases", spec)

    def test_bias_combos_mapping(self) -> None:
        """all/none 映射正确性。"""
        specs = generate_model_spec_cartesian(bias_combos=("all", "none"))
        # 检查 "all" 对应全偏置
        all_spec = [s for s in specs if s["enabled_biases"] == ("side", "switch", "class")]
        self.assertEqual(len(all_spec), 2)  # 2 种 normalization
        # 检查 "none" 对应无偏置
        none_spec = [s for s in specs if s["enabled_biases"] == ()]
        self.assertEqual(len(none_spec), 2)

    def test_custom_bias_tuple(self) -> None:
        """直接传 tuple 作为 bias_combo。"""
        specs = generate_model_spec_cartesian(
            bias_combos=(("side",),),
        )
        self.assertEqual(len(specs), 2)  # 1×2×1
        for spec in specs:
            self.assertEqual(spec["enabled_biases"], ("side",))


# ═══════════════════════════════════════════════════════════════════════════
# 2. TestDestructiveControls — 破坏性对照参数
# ═══════════════════════════════════════════════════════════════════════════

class TestDestructiveControls(unittest.TestCase):
    """generate_destructive_controls() 测试。"""

    def setUp(self) -> None:
        self.explore, self.stop, self.choice, self.spec = _make_default_params()

    def test_sigma_min_10x(self) -> None:
        """sigma_min 键值乘以 10，其他参数不变。"""
        controls = generate_destructive_controls(
            self.explore, self.stop, self.choice, self.spec,
        )
        ctrl_explore = controls["sigma_min_10x"][0]
        # sigma_min_init 和 sigma_min_explore 应该乘以 10
        self.assertAlmostEqual(
            ctrl_explore["sigma_min_init"],
            self.explore["sigma_min_init"] * 10.0,
        )
        self.assertAlmostEqual(
            ctrl_explore["sigma_min_explore"],
            self.explore["sigma_min_explore"] * 10.0,
        )
        # 其他参数不变
        self.assertAlmostEqual(ctrl_explore["beta_v"], self.explore["beta_v"])
        self.assertAlmostEqual(ctrl_explore["beta_u"], self.explore["beta_u"])

    def test_beta_v_flip(self) -> None:
        """beta_v 取反，其他参数不变。"""
        controls = generate_destructive_controls(
            self.explore, self.stop, self.choice, self.spec,
        )
        ctrl_explore = controls["beta_v_flip"][0]
        self.assertAlmostEqual(ctrl_explore["beta_v"], -self.explore["beta_v"])
        # 其他参数不变
        self.assertAlmostEqual(ctrl_explore["beta_u"], self.explore["beta_u"])
        self.assertAlmostEqual(ctrl_explore["sigma_min_init"], self.explore["sigma_min_init"])

    def test_full_random_in_bounds(self) -> None:
        """全随机参数在边界范围内。"""
        controls = generate_destructive_controls(
            self.explore, self.stop, self.choice, self.spec, seed=123,
        )
        ctrl_explore, ctrl_stop, ctrl_choice = controls["full_random"]

        # 检查 explore 参数在边界内
        from model.utils import exploration_param_keys
        explore_keys = exploration_param_keys(self.spec)
        for key in explore_keys:
            if key in EXPLORE_BOUNDS_BASE:
                lo, hi = EXPLORE_BOUNDS_BASE[key]
                self.assertGreaterEqual(ctrl_explore[key], lo)
                self.assertLessEqual(ctrl_explore[key], hi)

        # 检查 stop 参数在边界内
        for key in STOP_BOUNDS:
            lo, hi = STOP_BOUNDS[key]
            self.assertGreaterEqual(ctrl_stop[key], lo)
            self.assertLessEqual(ctrl_stop[key], hi)

        # 检查 choice 参数在边界内
        for key in CHOICE_BOUNDS:
            lo, hi = CHOICE_BOUNDS[key]
            self.assertGreaterEqual(ctrl_choice[key], lo)
            self.assertLessEqual(ctrl_choice[key], hi)

    def test_full_random_reproducible(self) -> None:
        """同 seed 两次调用结果一致。"""
        c1 = generate_destructive_controls(
            self.explore, self.stop, self.choice, self.spec, seed=42,
        )
        c2 = generate_destructive_controls(
            self.explore, self.stop, self.choice, self.spec, seed=42,
        )
        e1, s1, ch1 = c1["full_random"]
        e2, s2, ch2 = c2["full_random"]
        for key in e1:
            self.assertAlmostEqual(e1[key], e2[key], places=10)
        for key in s1:
            self.assertAlmostEqual(s1[key], s2[key], places=10)
        for key in ch1:
            self.assertAlmostEqual(ch1[key], ch2[key], places=10)


# ═══════════════════════════════════════════════════════════════════════════
# 3. TestSimulateMonkeyMultiSeed — 多 seed 仿真
# ═══════════════════════════════════════════════════════════════════════════

class TestSimulateMonkeyMultiSeed(unittest.TestCase):
    """simulate_monkey_multi_seed() 测试。"""

    def setUp(self) -> None:
        self.explore, self.stop, self.choice, self.spec = _make_default_params()
        self.trials = _make_test_trials(n_trials=2)

    def test_basic_output_structure(self) -> None:
        """返回值结构正确，包含指定的 seed 键。"""
        seeds = (0, 1, 2)
        results = simulate_monkey_multi_seed(
            self.explore, self.stop, self.choice, self.trials, GEOM, self.spec,
            seeds=seeds, n_repeats=10, max_steps=5,
        )
        self.assertEqual(set(results.keys()), set(seeds))
        for seed in seeds:
            self.assertIn("simulated_trials", results[seed])
            self.assertIn("metrics", results[seed])
            # 每个 trial × n_repeats = 2 × 10 = 20 个仿真结果
            self.assertEqual(len(results[seed]["simulated_trials"]), 20)

    def test_seed_reproducibility(self) -> None:
        """同 seed 仿真结果完全一致。"""
        results1 = simulate_monkey_multi_seed(
            self.explore, self.stop, self.choice, self.trials, GEOM, self.spec,
            seeds=(42,), n_repeats=5, max_steps=5,
        )
        results2 = simulate_monkey_multi_seed(
            self.explore, self.stop, self.choice, self.trials, GEOM, self.spec,
            seeds=(42,), n_repeats=5, max_steps=5,
        )
        trials1 = results1[42]["simulated_trials"]
        trials2 = results2[42]["simulated_trials"]
        self.assertEqual(len(trials1), len(trials2))
        for t1, t2 in zip(trials1, trials2):
            self.assertEqual(t1["fixation_seq"], t2["fixation_seq"])
            self.assertEqual(t1["chosen_path"], t2["chosen_path"])

    def test_different_seeds_different_results(self) -> None:
        """不同 seed 产生不同的注视序列。"""
        results = simulate_monkey_multi_seed(
            self.explore, self.stop, self.choice, self.trials, GEOM, self.spec,
            seeds=(0, 1), n_repeats=20, max_steps=10,
        )
        # 不同 seed 的结果不应完全相同（极低概率巧合可忽略）
        seqs_0 = [tuple(t["fixation_seq"]) for t in results[0]["simulated_trials"]]
        seqs_1 = [tuple(t["fixation_seq"]) for t in results[1]["simulated_trials"]]
        # 使用 n_repeats=20，至少应有一个不同的序列
        self.assertNotEqual(seqs_0, seqs_1)

    def test_multi_seed_cv(self) -> None:
        """3 个 seed 的 avg_steps 变异系数应合理（CV < 0.5）。"""
        results = simulate_monkey_multi_seed(
            self.explore, self.stop, self.choice, self.trials, GEOM, self.spec,
            seeds=(0, 1, 2), n_repeats=50, max_steps=10,
        )
        avg_steps_list = [results[s]["metrics"]["avg_steps"] for s in (0, 1, 2)]
        mean_steps = float(np.mean(avg_steps_list))
        if mean_steps > 0:
            cv = float(np.std(avg_steps_list)) / mean_steps
            # 宽松阈值：试次少时 CV 可以较大
            self.assertLess(cv, 0.5)


# ═══════════════════════════════════════════════════════════════════════════
# 4. TestComputeValidationMetrics — 验证指标计算
# ═══════════════════════════════════════════════════════════════════════════

class TestComputeValidationMetrics(unittest.TestCase):
    """compute_validation_metrics() 测试。"""

    def test_basic_metrics(self) -> None:
        """基本指标：avg_steps >= 0, forced_stop_rate ∈ [0,1]。"""
        trials = _make_test_trials(n_trials=5)
        # 用 simulate Trial 生成仿真数据
        rng = np.random.default_rng(0)
        sim_trials = []
        spec = normalize_model_spec(None)
        explore, stop, choice, _ = _make_default_params()
        for t in trials:
            sim = simulate_trial(
                explore_params=explore,
                stop_params=stop,
                choice_params=choice,
                node_rewards=t["node_rewards"],
                geom=GEOM,
                model_spec=spec,
                max_steps=10,
                rng=rng,
            )
            sim_trials.append(sim)

        metrics = compute_validation_metrics(sim_trials)
        self.assertGreaterEqual(metrics["avg_steps"], 0.0)
        self.assertGreaterEqual(metrics["forced_stop_rate"], 0.0)
        self.assertLessEqual(metrics["forced_stop_rate"], 1.0)

    def test_step_distribution_length(self) -> None:
        """step_distribution 长度 = len(simulated_trials)。"""
        sim_trials = [{"fixation_seq": [1, 2, 3], "chosen_path": LEGAL_PATHS[0], "forced_stop": False}]
        metrics = compute_validation_metrics(sim_trials)
        self.assertEqual(len(metrics["step_distribution"]), 1)

    def test_empty_trials(self) -> None:
        """空输入返回零值指标。"""
        metrics = compute_validation_metrics([])
        self.assertEqual(metrics["avg_steps"], 0.0)
        self.assertEqual(metrics["forced_stop_rate"], 0.0)
        self.assertEqual(len(metrics["step_distribution"]), 0)

    def test_ks_test_against_self(self) -> None:
        """仿真 vs 自身的 KS 检验 p > 0.05。"""
        # 生成足够的仿真数据来比较
        spec = normalize_model_spec(None)
        explore, stop, choice, _ = _make_default_params()
        rng = np.random.default_rng(0)
        trials = _make_test_trials(n_trials=5)
        sim_trials = []
        for t in trials:
            for _ in range(30):
                sim = simulate_trial(
                    explore_params=explore,
                    stop_params=stop,
                    choice_params=choice,
                    node_rewards=t["node_rewards"],
                    geom=GEOM,
                    model_spec=spec,
                    max_steps=10,
                    rng=rng,
                )
                sim_trials.append(sim)

        # 将仿真数据与自身对比（同一个分布）
        # 复制一份作为 "real_trials"（但需要 fixation_seq 格式）
        real_trials = [
            {"fixation_seq": t["fixation_seq"], "chosen_path": t["chosen_path"]}
            for t in sim_trials
        ]
        metrics = compute_validation_metrics(sim_trials, real_trials=real_trials)
        # KS 检验 p 值应很高（同一个分布）
        if "ks_pvalue" in metrics:
            self.assertGreater(metrics["ks_pvalue"], 0.05)


# ═══════════════════════════════════════════════════════════════════════════
# 5. TestModelSpecVariants — model_spec 变体集成测试
# ═══════════════════════════════════════════════════════════════════════════

class TestModelSpecVariants(unittest.TestCase):
    """各种 model_spec 变体的 simulate_trial 集成测试。"""

    def _run_one_trial(self, model_spec: dict, normalization_stats: dict | None = None) -> dict:
        """用给定 model_spec 运行一次 simulate_trial。"""
        explore = {
            "mu_prior": 3.5,
            "beta_v": 1.0,
            "beta_u": 0.5,
            "beta_d": 0.5,
        }
        spec = normalize_model_spec(model_spec)
        # 根据 update_mode 补充参数
        if spec["update_mode"] == "single":
            explore.update({"sigma_prior": 10.0, "sigma_min": 0.5, "alpha_obs": 0.3})
        elif spec["update_mode"] == "init_sigma":
            explore.update({
                "sigma_prior": 10.0,
                "sigma_min_init": 0.5, "sigma_min_explore": 0.5, "alpha_obs": 0.3,
            })
        else:  # separate
            explore.update({
                "sigma_prior": 10.0,
                "sigma_min_init": 0.5, "alpha_obs_init": 0.3,
                "sigma_min_explore": 0.5, "alpha_obs_explore": 0.3,
            })
        # 补充偏置参数
        if "side" in spec["enabled_biases"]:
            explore["beta_side"] = 0.3
        if "switch" in spec["enabled_biases"]:
            explore["beta_switch"] = -0.8
        if "class" in spec["enabled_biases"]:
            explore.update({"beta_class1": 2.1, "beta_class2": 1.4, "beta_class3": 1.0})

        rng = np.random.default_rng(42)
        rewards = rng.uniform(1.0, 6.0, size=14).astype(np.float64)
        return simulate_trial(
            explore_params=explore,
            stop_params={"theta_stop": 1.5, "beta_s": 3.0},
            choice_params={"beta_choice_v": 1.0, "beta_choice_u": -0.5},
            node_rewards=rewards,
            geom=GEOM,
            model_spec=spec,
            max_steps=10,
            rng=rng,
            normalization_stats=normalization_stats,
        )

    def test_all_update_modes(self) -> None:
        """single/init_sigma/separate 各跑 simulate_trial 至少 1 次，无报错。"""
        for mode in ("single", "init_sigma", "separate"):
            spec = {"update_mode": mode, "normalization": "raw", "enabled_biases": ()}
            result = self._run_one_trial(spec)
            self.assertIn("fixation_seq", result)
            self.assertIn("chosen_path", result)

    def test_all_normalizations(self) -> None:
        """raw/stepwise_zscore 各跑至少 1 次。"""
        for norm in ("raw", "stepwise_zscore"):
            spec = {"update_mode": "separate", "normalization": norm, "enabled_biases": ()}
            result = self._run_one_trial(spec)
            self.assertIn("fixation_seq", result)

    def test_global_scaling_requires_stats(self) -> None:
        """global_scaling 无 normalization_stats 时报 ValueError。"""
        spec = {"update_mode": "separate", "normalization": "global_scaling", "enabled_biases": ()}
        with self.assertRaises(ValueError):
            self._run_one_trial(spec, normalization_stats=None)

    def test_global_scaling_with_stats(self) -> None:
        """global_scaling 提供 normalization_stats 时可正常运行。"""
        spec = {"update_mode": "separate", "normalization": "global_scaling", "enabled_biases": ()}
        # 构造假 normalization_stats
        fake_stats = {
            "exploration_mean": np.zeros(3, dtype=np.float64),
            "exploration_std": np.ones(3, dtype=np.float64),
            "choice_mean": np.zeros(2, dtype=np.float64),
            "choice_std": np.ones(2, dtype=np.float64),
        }
        result = self._run_one_trial(spec, normalization_stats=fake_stats)
        self.assertIn("fixation_seq", result)

    def test_all_bias_combos(self) -> None:
        """all/side_only/side_switch/none 各跑至少 1 次。"""
        for biases in [("side", "switch", "class"), ("side",), ("side", "switch"), ()]:
            spec = {"update_mode": "separate", "normalization": "raw", "enabled_biases": biases}
            result = self._run_one_trial(spec)
            self.assertIn("fixation_seq", result)

    def test_chosen_path_legal(self) -> None:
        """每个 simulate_trial 返回的 chosen_path ∈ LEGAL_PATHS。"""
        legal_set = set(LEGAL_PATHS)
        for mode in ("single", "separate"):
            spec = {"update_mode": mode, "normalization": "raw", "enabled_biases": ()}
            result = self._run_one_trial(spec)
            self.assertIn(tuple(result["chosen_path"]), legal_set)


if __name__ == "__main__":
    unittest.main()
