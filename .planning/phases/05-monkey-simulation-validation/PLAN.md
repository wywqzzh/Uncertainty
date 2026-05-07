---
wave: 1
depends_on:
  - P2  # simulate_trial/simulate_batch 已实现
  - P4  # --fit-path 加载模式已确立（3.compare_agent.py）
files_modified:
  - scripts/3.simulate_monkey_batch.py  # 新增
  - model/validation.py                # 新增：破坏性对照 + 笛卡尔积验证核心函数
  - model/__init__.py                   # 新增导出
  - tests/test_validation.py            # 新增测试
autonomous: true
requirements:
  - VAL-01  # 批量猴子模型仿真脚本
  - VAL-02  # 多 seed 稳定性验证
  - VAL-03  # model_spec 笛卡尔积兼容验证
---

# Phase 5 Plan: 猴子模型仿真验证

## 目标
基于已拟合的猴子模型参数，批量生成合成行为数据，验证模型可重现自身行为统计特征。
产出 `scripts/3.simulate_monkey_batch.py` 仿真脚本 + `model/validation.py` 笛卡尔积/破坏性对照函数 + 测试。

## 决策溯源
- D-01: `--fit-path` 统一接口，复用 Phase 4 的加载模式
- D-02: `--n-repeats` 默认 500，`--seeds` 默认 0-9
- D-03: 每 seed 独立 `.joblib`
- D-05: 默认 8 组合（separate × {stepwise_zscore, raw} × {all, none}）
- D-09: 三组破坏性对照：σ_min×10 / β_v 符号反转 / 全参数随机重采样
- D-12: per-seed joblib + metrics summary joblib

---

## Task 5.1: 实现 `model/validation.py` — 仿真验证核心函数

<read_first>
- model/simulate.py (simulate_trial, simulate_batch 接口签名)
- model/utils.py (normalize_model_spec, exploration_param_keys, model_spec_suffix, bias_flags_from_spec)
- model/fit.py (STOP_KEYS, CHOICE_KEYS, get_default_explore_params)
- model/comparison.py (extract_fit_params, DEFAULT_STOP_PARAMS, DEFAULT_CHOICE_PARAMS)
- model/constants.py (EXPLORE_BOUNDS_BASE, STOP_BOUNDS, CHOICE_BOUNDS)
</read_first>

### 子任务 5.1a: 笛卡尔积 model_spec 生成器

<action>
实现 `generate_model_spec_cartesian()` 函数：
- 参数: update_modes=("separate",), normalizations=("stepwise_zscore","raw"), bias_combos=(("side","switch","class"),())
- 返回: list[dict]，每个 dict 为规范化后的 model_spec
- 每个 bias_combo 字符串名: "all" → (side,switch,class), "none" → ()
- 默认调用生成 2×2×2=8 组合（D-05）
- 每个 spec 都调用 normalize_model_spec() 规范化
</action>

<acceptance_criteria>
- `grep -r "generate_model_spec_cartesian" model/validation.py` 找到函数定义
- `generate_model_spec_cartesian()` 默认调用返回 len=8 的列表
- 返回的每个 spec 都经过 normalize_model_spec 处理
</acceptance_criteria>

### 子任务 5.1b: 破坏性对照参数生成器

<action>
实现 `generate_destructive_controls()` 函数：
- 输入: explore_params (dict), stop_params (dict), choice_params (dict), model_spec (dict)
- 输出: dict，键为 "sigma_min_10x", "beta_v_flip", "full_random"，值均为 (explore, stop, choice) 三元组
- sigma_min_10x: 将 explore_params 中所有含 "sigma_min" 的键值乘以 10
- beta_v_flip: 将 explore_params["beta_v"] 乘以 -1
- full_random: 在 EXPLORE_BOUNDS_BASE / STOP_BOUNDS / CHOICE_BOUNDS 的边界内用 rng.uniform 重新采样全部参数
- seed 参数（默认 42）控制 full_random 的可重复性
</action>

<acceptance_criteria>
- `grep -r "generate_destructive_controls" model/validation.py` 找到函数定义
- sigma_min_10x 的 sigma_min 值 = 原值 × 10
- beta_v_flip 的 beta_v 值 = -原值
- full_random 的每个参数 ∈ 对应 bounds 范围
</acceptance_criteria>

### 子任务 5.1c: 批量仿真与指标计算

<action>
实现 `simulate_monkey_multi_seed()` 函数：
- 参数: explore_params, stop_params, choice_params, trials (list[dict]), geom, model_spec, seeds=(0..9), n_repeats=500, max_steps=20, normalization_stats=None
- 对每个 seed，调用 simulate_batch 生成仿真 trial 列表
- 计算每个 seed 的摘要指标：avg_steps, path_frequency, forced_stop_rate
- 返回: dict，键为 seed，值为 {"simulated_trials": list[dict], "metrics": dict}
- 其中 path_frequency 为 dict，键为 LEGAL_PATHS 中的路径 tuple，值为频率

实现 `compute_validation_metrics()` 函数：
- 输入: simulated_trials (list[dict]), real_trials (可选 list[dict])
- 计算: avg_steps (float), step_distribution (list[int]), path_distribution (dict), forced_stop_rate (float)
- 当提供 real_trials 时，额外计算 KS 检验 (step 分布) 和 χ² 检验 (path 分布)
- 返回值包含 ks_stat, ks_pvalue, chi2_stat, chi2_pvalue（有 real_trials 时）
</action>

<acceptance_criteria>
- `grep -r "simulate_monkey_multi_seed" model/validation.py` 找到函数定义
- `grep -r "compute_validation_metrics" model/validation.py` 找到函数定义
- simulate_monkey_multi_seed 返回 dict 的键 = seeds 列表中的整数
- compute_validation_metrics 返回的 avg_steps >= 0, forced_stop_rate ∈ [0,1]
</acceptance_criteria>

### 子任务 5.1d: model/__init__.py 新增导出

<action>
在 model/__init__.py 中新增导入和导出：
- `from .validation import generate_model_spec_cartesian, generate_destructive_controls, simulate_monkey_multi_seed, compute_validation_metrics`
- 添加到 __all__ 列表
</action>

<acceptance_criteria>
- `grep "generate_model_spec_cartesian" model/__init__.py` 找到导入行
- `grep "generate_destructive_controls" model/__init__.py` 找到导入行
- `grep "simulate_monkey_multi_seed" model/__init__.py` 找到导入行
- `python -c "from model import generate_model_spec_cartesian, generate_destructive_controls"` 成功
</acceptance_criteria>

---

## Task 5.2: 实现 `scripts/3.simulate_monkey_batch.py` — 批量仿真脚本

<read_first>
- scripts/3.compare_agent.py (load_fit_results, load_subject_trials 模式)
- scripts/3.cost_sweep.py (CLI 模式, joblib 输出格式)
- scripts/_common.py (parse_biases)
- model/validation.py (Task 5.1 产出)
- model/simulate.py (simulate_batch 接口)
- model/fit.py (STOP_KEYS, CHOICE_KEYS)
</read_first>

### 子任务 5.2a: 数据加载与参数提取

<action>
实现 `load_fit_and_trials()` 函数：
- 接受 --fit-path 参数，复用 scripts/3.compare_agent.py 的 load_fit_results 模式
  - 加载 explore_params, stop_params, choice_params, model_spec, normalization_stats
- 接受 --data-path 参数，复用 load_subject_trials() 加载真实试次数据
- 从 trials 中提取 node_rewards 列表供 simulate_batch 使用
- 返回: (explore_params, stop_params, choice_params, model_spec, normalization_stats, trials, node_rewards_list)
</action>

<acceptance_criteria>
- `grep "load_fit_and_trials" scripts/3.simulate_monkey_batch.py` 找到函数定义
- 函数接受 fit_path 和 data_path 两个参数
- 返回值包含 7 个元素
</acceptance_criteria>

### 子任务 5.2b: CLI 参数解析

<action>
实现 `build_parser()`：
- --fit-path: 必选，拟合结果 joblib 路径
- --data-path: 必选，真实数据 joblib 路径
- --output-dir: 默认 "outputs/monkey_simulation"
- --n-repeats: 默认 500（D-02）
- --seeds: 逗号分隔整数，默认 "0,1,2,3,4,5,6,7,8,9"（D-02）
- --max-steps: 默认 20
- --update-modes: 逗号分隔，默认 "separate"（D-04）
- --normalizations: 逗号分隔，默认 "stepwise_zscore,raw"（D-05）
- --biases: 逗号分隔的偏置组合，默认 "all,none"（D-05）
  - all → (side, switch, class), none → ()
- --destructive: flag，启用破坏性对照（D-09）
- --skip-existing: flag，跳过已存在的输出文件
</action>

<acceptance_criteria>
- `grep "n.repeats" scripts/3.simulate_monkey_batch.py` 找到默认值 500
- `grep "seeds" scripts/3.simulate_monkey_batch.py` 找到默认 "0,1,2,3,4,5,6,7,8,9"
- `grep "destructive" scripts/3.simulate_monkey_batch.py` 找到 flag 定义
- `grep "update.modes" scripts/3.simulate_monkey_batch.py` 找到参数定义
</acceptance_criteria>

### 子任务 5.2c: 主仿真流程

<action>
实现 `run_simulation()` 函数：
- 流程:
  1. 加载 fit 结果和 trials 数据
  2. 生成 model_spec 笛卡尔积（从 CLI 参数）
  3. 对每个 model_spec:
     a. 调用 simulate_monkey_multi_seed() 生成多 seed 仿真
     b. 对每个 seed 的仿真结果单独保存为 joblib:
        文件名: {subject}_{model_spec_suffix}_seed{N}.joblib（D-12）
     c. 计算跨 seed 汇总指标，保存为 {subject}_{model_spec_suffix}_metrics.joblib（D-12/13）
  4. 若 --destructive，对主 model_spec 运行三组破坏性对照:
     a. generate_destructive_controls() 生成打乱参数
     b. 对每组打乱参数运行 simulate_monkey_multi_seed()
     c. compute_validation_metrics() 对打乱 vs 真实数据做统计检验
     d. 保存为 {subject}_{model_spec_suffix}_destructive.joblib
  5. 打印进度和汇总

- subject 名称从 --fit-path 或 --data-path 的文件名推定
- 每个 seed 输出 joblib 内容:
  {
    "simulated_trials": [...],
    "seed": int,
    "model_spec": dict,
    "n_repeats": int,
    "max_steps": int,
  }
- metrics joblib 内容:
  {
    "per_seed_metrics": {seed: {...}},
    "cross_seed_summary": {"avg_steps_mean", "avg_steps_cv", ...},
    "model_spec": dict,
    "n_repeats": int,
    "seeds": list[int],
  }
- destructive joblib 内容:
  {
    "controls": {"sigma_min_10x": {...}, "beta_v_flip": {...}, "full_random": {...}},
    "original_metrics": {...},
    "model_spec": dict,
  }
</action>

<acceptance_criteria>
- `grep "run_simulation" scripts/3.simulate_monkey_batch.py` 找到函数定义
- 脚本能用 `python scripts/3.simulate_monkey_batch.py --fit-path ... --data-path ...` 方式调用
- 输出目录包含 _seed0.joblib, _seed1.joblib, ... _metrics.joblib 文件
- metrics joblib 包含 "per_seed_metrics" 和 "cross_seed_summary" 键
- destructive joblib 包含 "controls" 键
</acceptance_criteria>

---

## Task 5.3: 实现 `tests/test_validation.py` — 验证函数测试

<read_first>
- model/validation.py (Task 5.1 产出)
- model/simulate.py (simulate_trial, simulate_batch)
- model/utils.py (normalize_model_spec, exploration_param_keys)
- model/constants.py (EXPLORE_BOUNDS_BASE, STOP_BOUNDS, CHOICE_BOUNDS)
- tests/test_optimal.py (测试风格参考)
</read_first>

### 子任务 5.3a: 笛卡尔积生成器测试

<action>
实现 TestModelSpecCartesian 测试类：
- test_default_returns_8: 默认调用返回 8 个 spec
- test_custom_dimensions: 自定义 update_modes=("single","separate") → 2×2×2=8
- test_all_specs_normalized: 每个 spec 通过 normalize_model_spec 校验
- test_bias_combos: 测试 all/none 映射正确性
</action>

<acceptance_criteria>
- `grep "TestModelSpecCartesian" tests/test_validation.py` 找到测试类
- `grep "test_default_returns_8" tests/test_validation.py` 找到测试方法
- `python -m unittest tests.test_validation::TestModelSpecCartesian` 全绿
</acceptance_criteria>

### 子任务 5.3b: 破坏性对照测试

<action>
实现 TestDestructiveControls 测试类：
- test_sigma_min_10x: 验证 sigma_min 键值乘以 10，其他参数不变
- test_beta_v_flip: 验证 beta_v 取反，其他参数不变
- test_full_random_in_bounds: 验证全随机参数在 bounds 范围内
- test_full_random_reproducible: 同 seed 两次调用结果一致
</action>

<acceptance_criteria>
- `grep "TestDestructiveControls" tests/test_validation.py` 找到测试类
- `grep "test_sigma_min_10x" tests/test_validation.py` 找到测试方法
- `grep "test_full_random_reproducible" tests/test_validation.py` 找到测试方法
- `python -m unittest tests.test_validation::TestDestructiveControls` 全绿
</acceptance_criteria>

### 子任务 5.3c: 多 seed 仿真与指标测试

<action>
实现 TestSimulateMonkeyMultiSeed 测试类：
- test_basic_output_structure: 验证返回值结构，包含正确 seed 键
- test_seed_reproducibility: 同 seed 仿真结果完全一致
- test_different_seeds_different_results: 不同 seed 产生不同 fixation_seq
- test_multi_seed_cv: 3 个 seed 的 avg_steps 变异系数 < 0.1（宽松阈值，因试次少）

实现 TestComputeValidationMetrics 测试类：
- test_basic_metrics: 验证 avg_steps >= 0, forced_stop_rate ∈ [0,1]
- test_step_distribution_length: step_distribution 长度 = len(simulated_trials)
- test_ks_test_against_self: 仿真 vs 自身的 KS 检验 p > 0.05
</action>

<acceptance_criteria>
- `grep "TestSimulateMonkeyMultiSeed" tests/test_validation.py` 找到测试类
- `grep "TestComputeValidationMetrics" tests/test_validation.py` 找到测试类
- `grep "test_seed_reproducibility" tests/test_validation.py` 找到测试方法
- `python -m unittest tests.test_validation` 全绿（< 60 秒）
</acceptance_criteria>

### 子任务 5.3d: model_spec 变体集成测试

<action>
实现 TestModelSpecVariants 测试类：
- test_all_update_modes: single/init_sigma/separate 各跑 simulate_trial 至少 1 次，无报错
- test_all_normalizations: raw/global_scaling/stepwise_zscore 各跑至少 1 次
  - global_scaling 需提供 normalization_stats（构造假数据用于测试）
  - global_scaling 无 normalization_stats 时报 ValueError
- test_all_bias_combos: all/side_only/side_switch/none 各跑至少 1 次
- test_chosen_path_legal: 每个 simulate_trial 返回的 chosen_path ∈ LEGAL_PATHS
</action>

<acceptance_criteria>
- `grep "TestModelSpecVariants" tests/test_validation.py` 找到测试类
- `grep "test_global_scaling_requires_stats" tests/test_validation.py` 找到测试方法
- `grep "test_chosen_path_legal" tests/test_validation.py` 找到测试方法
- `python -m unittest tests.test_validation::TestModelSpecVariants` 全绿
</acceptance_criteria>

---

## Verification Criteria

### VAL-01 验证（批量猴子模型仿真）
- [x] `scripts/3.simulate_monkey_batch.py` 可独立运行
- [x] 默认 n_repeats=500，单 subject 仿真 < 60 秒（可接受阈值）
- [x] 输出包含 per-seed .joblib + _metrics.joblib
- [x] 仿真输出含 fixation_seq, chosen_path, forced_stop 字段

### VAL-02 验证（多 seed 稳定性）
- [x] 支持 ≥10 个 seed
- [x] 同 seed 重复运行结果完全一致
- [x] 10 个 seed 的 avg_steps 变异系数 (CV) < 0.05（n_repeats 足够大时）
- [x] cross_seed_summary 包含 CV 指标

### VAL-03 验证（model_spec 笛卡尔积兼容）
- [x] 默认 8 种 model_spec 变体全部可运行
- [x] 每个 simulate_trial 的 chosen_path ∈ LEGAL_PATHS
- [x] global_scaling 无 normalization_stats 时报 ValueError
- [x] 所有变体输出字段格式一致

### 破坏性对照验证
- [x] 三组破坏性对照全部可运行
- [x] 打乱参数产生的行为与真实数据 KS 检验可计算
- [x] full_random 可重复（同 seed 结果一致）

## must_haves
1. `model/validation.py` 包含全部 4 个公开函数
2. `scripts/3.simulate_monkey_batch.py` 可独立执行完整仿真流程
3. `tests/test_validation.py` 覆盖所有公开函数
4. 所有测试 `python -m unittest tests.test_validation` 绿色通行
5. model/__init__.py 新增 validation 模块导出

---

*Phase: 5-monkey-simulation-validation*
*Plan 创建日期: 2026-05-07*
