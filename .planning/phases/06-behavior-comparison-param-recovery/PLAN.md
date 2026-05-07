---
wave: 1
depends_on:
  - P5  # simulate_monkey_batch.py 已实现，per-seed joblib 输出格式已确定
files_modified:
  - scripts/3.behavior_comparison.py  # 新增：行为分布对比脚本
  - model/distribution.py             # 新增：统计检验 + 效果量核心函数
  - model/__init__.py                 # 新增导出
  - tests/test_distribution.py        # 新增测试
autonomous: true
requirements:
  - DIST-01  # 探索长度分布对比：KS + Wasserstein + ECDF
  - DIST-02  # 注视概率分布对比：χ² + 14 节点热图
  - DIST-03  # 路径选择分布对比：χ² + 8 路径柱状图
---

# Phase 6 Plan: 行为分布对比

## 目标
统计层面对比猴子模型仿真与真实数据的行为分布，做多 seed 稳健性汇总报告。
产出 `model/distribution.py` 统计检验核心函数 + `scripts/3.behavior_comparison.py` 行为对比脚本 + 测试。
参数恢复（PARAM-01/02）已移除，不在本 Phase 范围内。

## 决策溯源
- D-02: --sim-dir + --data-path + --fit-path 输入接口
- D-04: 参数恢复 REMOVED
- D-05: Cohen's d 连续效果量
- D-06: Cramér's V 离散效果量
- D-07: BH-FDR 校正 p 值
- D-08: 探索长度 KS + Wasserstein + ECDF
- D-09: 注视概率 χ² + 热图
- D-10: 路径选择 χ² + 柱状图
- D-11: 汇总 ≥10 seed 的结果
- D-12: 所有 seed 结论一致

---

## Task 6.1: 实现 `model/distribution.py` — 统计检验与效果量核心函数

<read_first>
- model/comparison.py (compute_efficiency_metrics 现有 KS/Wasserstein 实现，可复用模式)
- model/validation.py (compute_validation_metrics 现有 KS/χ² 实现，可复用模式)
- model/constants.py (NODE_COUNT=14, PATH_COUNT=8)
- model/geometry.py (LEGAL_PATHS)
- model/utils.py (normalize_model_spec, model_spec_suffix)
- scripts/3.simulate_monkey_batch.py (Phase 5 输出格式：per-seed joblib 结构)
</read_first>

### 子任务 6.1a: 探索长度分布对比函数（DIST-01）

<action>
实现 `compare_exploration_length()` 函数：
- 参数:
  - sim_steps: list[int] | np.ndarray — 仿真试次的探索步数列表
  - data_steps: list[int] | np.ndarray — 真实数据的探索步数列表
- 计算:
  1. KS 检验: scipy.stats.ks_2samp(sim_steps, data_steps) → ks_stat, ks_pvalue（D-08）
  2. Wasserstein 距离: scipy.stats.wasserstein_distance(sim_steps, data_steps)（D-08）
  3. Cohen's d = (mean₁ - mean₂) / pooled_std（D-05）
     pooled_std = sqrt(((n1-1)*s1² + (n2-1)*s2²) / (n1+n2-2))
  4. ECDF 数据: 对 sim_steps 和 data_steps 各计算经验 CDF
     - 排序唯一值 → x_grid
     - 两个 ECDF 在 x_grid 上的值 → sim_ecdf, data_ecdf
- 返回: dict 包含 ks_stat, ks_pvalue, wasserstein, cohens_d, ecdf_x, sim_ecdf, data_ecdf
- 边界处理: 空/单元素输入返回零值统计量和空数组
</action>

<acceptance_criteria>
- `grep -r "compare_exploration_length" model/distribution.py` 找到函数定义
- 函数返回 dict 包含 ks_stat, ks_pvalue, wasserstein, cohens_d, ecdf_x, sim_ecdf, data_ecdf 全部 7 个键
- 空输入不报错，返回零值
- Cohen's d 计算使用 pooled_std（非单样本 std）
</acceptance_criteria>

### 子任务 6.1b: 注视概率分布对比函数（DIST-02）

<action>
实现 `compare_fixation_probability()` 函数：
- 参数:
  - sim_trials: list[dict] — 仿真试次列表，每个含 fixation_seq(1-based 节点 1-14)
  - data_trials: list[dict] — 真实试次列表，每个含 fixation_seq
  - max_steps: int = 20 — 截断步数上限
- 计算逻辑:
  1. 构建 14×max_steps 注视频率矩阵:
     - 对每个试次的每步 t (0-indexed)，节点 j = fixation_seq[t]-1 (转为 0-based 索引)
     - freq_matrix[j, t] = 在第 t 步注视节点 j+1 的试次占比
     - 分别对 sim 和 data 构建
  2. χ² 检验: 将两个 14×max_steps 矩阵展平为 14×max_steps 长向量，
     用 scipy.stats.chi2_contingency 构建 2×(14×max_steps) 列联表
     - 但需先过滤掉两行合计为 0 的列（D-09）
  3. Cramér's V: sqrt(χ² / (n × min(r-1, c-1)))（D-06）
     - r=2 (sim vs data), c=有效列数
     - n = sim_trials数 + data_trials数
  4. 14 节点注视频率热图数据: sim_freq_matrix, data_freq_matrix
- 返回: dict 包含 chi2_stat, chi2_pvalue, cramers_v, sim_freq_matrix, data_freq_matrix
- 边界处理: 空 trials 返回零矩阵和零统计量
</action>

<acceptance_criteria>
- `grep -r "compare_fixation_probability" model/distribution.py` 找到函数定义
- 返回 dict 包含 chi2_stat, chi2_pvalue, cramers_v, sim_freq_matrix, data_freq_matrix 全部 5 个键
- sim_freq_matrix 形状 = (14, max_steps)
- fixation_seq 中节点 1-14 映射到矩阵行索引 0-13
- Cramér's V 公式正确: sqrt(χ² / (n × min(r-1, c-1)))
</acceptance_criteria>

### 子任务 6.1c: 路径选择分布对比函数（DIST-03）

<action>
实现 `compare_path_choice()` 函数：
- 参数:
  - sim_trials: list[dict] — 仿真试次列表，每个含 chosen_path (1-based tuple)
  - data_trials: list[dict] — 真实试次列表，每个含 chosen_path
- 计算逻辑:
  1. 统计 8 条 LEGAL_PATHS 的路径频率:
     - 对 sim 和 data 分别计数，除以各自总试次得频率
  2. χ² 检验: 构建 2×8 列联表 (sim vs data × 8 路径)
     - 用 scipy.stats.chi2_contingency(contingency_table, correction=False)
     - 若某路径 sim 和 data 均为 0，该列滤除（D-10）
  3. Cramér's V: 同 D-06 公式（D-10）
- 返回: dict 包含 chi2_stat, chi2_pvalue, cramers_v, sim_path_freq, data_path_freq
  - sim_path_freq / data_path_freq: dict[tuple, float]，键为 LEGAL_PATHS 中的路径，值为频率
- 边界处理: 空 trials 返回零频率和零统计量
</action>

<acceptance_criteria>
- `grep -r "compare_path_choice" model/distribution.py` 找到函数定义
- 返回 dict 包含 chi2_stat, chi2_pvalue, cramers_v, sim_path_freq, data_path_freq 全部 5 个键
- sim_path_freq 和 data_path_freq 的键集合 = LEGAL_PATHS 的 8 条路径
- 所有频率值 ∈ [0, 1] 且各自 sum ≈ 1.0
</acceptance_criteria>

### 子任务 6.1d: BH-FDR 多重检验校正函数

<action>
实现 `bh_fdr_correct()` 函数：
- 参数:
  - pvalues: list[float] | np.ndarray — 原始 p 值列表
- BH-FDR 算法:
  1. 将 p 值按升序排序，记录原始索引
  2. 对排序后的第 i 个 p 值 (i 从 1 开始)，计算校正值: p_adj = p_i × m / i
     其中 m = p 值总数
  3. 从最大 rank 开始向前取 min: p_adj[i] = min(p_adj[i], p_adj[i+1])
  4. 将校正值映射回原始顺序
- 返回: dict 包含 corrected_pvalues (ndarray), rejected (bool ndarray, corrected < 0.05)
- 边界处理: 空 p 值列表返回空数组
</action>

<acceptance_criteria>
- `grep -r "bh_fdr_correct" model/distribution.py` 找到函数定义
- 返回 dict 包含 corrected_pvalues 和 rejected 两个键
- 对全同 p 值 [0.5, 0.5, 0.5]，校正后值 = [0.5, 0.5, 0.5]
- 对 [0.01, 0.04, 0.03]，校正后值单调递增（step-down 性质）
</acceptance_criteria>

### 子任务 6.1e: 多 seed 稳健性汇总函数

<action>
实现 `compute_multi_seed_robustness()` 函数：
- 参数:
  - per_seed_results: dict[int, dict] — 键为 seed 值，值为 compare_exploration_length / compare_fixation_probability / compare_path_choice 的返回 dict
  - test_name: str — 检验名称，如 "ks", "chi2_fixation", "chi2_path"
  - pvalue_key: str — 从 per_seed_results 的值中提取 p 值的键名，如 "ks_pvalue"
- 计算逻辑:
  1. 收集所有 seed 的 p 值列表
  2. BH-FDR 校正这批 p 值
  3. 结论一致性检查: 所有 seed 的原始 p 值是否都在 0.05 的同一侧
     - 一致 = 全部 > 0.05 或全部 < 0.05（D-12）
     - 不一致 = 有些 > 0.05 有些 < 0.05
  4. 统计 p 值的均值、中位数、最小值、最大值
  5. 统计效果量的均值和标准差（从 per_seed_results 的值中提取 cohens_d 或 cramers_v）
- 返回: dict 包含:
  - pvalues: list[float] — 每 seed 的原始 p 值
  - corrected_pvalues: ndarray — BH-FDR 校正后
  - rejected: ndarray — bool，是否拒绝
  - conclusion_consistent: bool — 所有 seed 结论是否一致（D-12）
  - n_seeds: int
  - pvalue_mean, pvalue_median, pvalue_min, pvalue_max: float
  - effect_size_key: str — 从 per_seed_results 自动检测
  - effect_size_mean, effect_size_std: float
- 边界处理: 空 per_seed_results 返回空结构
</action>

<acceptance_criteria>
- `grep -r "compute_multi_seed_robustness" model/distribution.py` 找到函数定义
- 返回 dict 包含 conclusion_consistent 键
- 当所有 seed 的 p 值 > 0.05 时，conclusion_consistent = True
- 当有些 seed p > 0.05 有些 < 0.05 时，conclusion_consistent = False
</acceptance_criteria>

### 子任务 6.1f: model/__init__.py 新增导出

<action>
在 model/__init__.py 中新增导入和导出：
- `from .distribution import compare_exploration_length, compare_fixation_probability, compare_path_choice, bh_fdr_correct, compute_multi_seed_robustness`
- 添加到 __all__ 列表
</action>

<acceptance_criteria>
- `grep "compare_exploration_length" model/__init__.py` 找到导入行
- `grep "bh_fdr_correct" model/__init__.py` 找到导入行
- `grep "compute_multi_seed_robustness" model/__init__.py` 找到导入行
- `python -c "from model import compare_exploration_length, bh_fdr_correct, compute_multi_seed_robustness"` 成功
</acceptance_criteria>

---

## Task 6.2: 实现 `scripts/3.behavior_comparison.py` — 行为分布对比脚本

<read_first>
- scripts/3.simulate_monkey_batch.py (Phase 5 输出格式: per-seed joblib 路径模式 + _metrics.joblib)
- scripts/3.compare_agent.py (--fit-path + --data-path 加载模式)
- model/distribution.py (Task 6.1 产出的全部函数)
- model/comparison.py (extract_fit_params)
- model/validation.py (compute_validation_metrics)
- model/geometry.py (LEGAL_PATHS)
- model/utils.py (model_spec_suffix, normalize_model_spec)
</read_first>

### 子任务 6.2a: Phase 5 仿真数据加载

<action>
实现 `load_simulation_data()` 函数：
- 参数: sim_dir (str | Path), subject (str), spec_suffix (str), seeds (tuple[int, ...])
- 从 sim_dir 自动扫描匹配 `{subject}_{spec_suffix}_seed{N}.joblib` 的文件
- 对每个 seed 文件加载 joblib，提取 simulated_trials 列表合并
- 加载 `{subject}_{spec_suffix}_metrics.joblib` 获取跨 seed 汇总
- 返回: dict 包含:
  - all_sim_trials: list[dict] — 合并所有 seed 的仿真试次
  - per_seed_trials: dict[int, list[dict]] — 每 seed 单独的仿真试次
  - metrics: dict — _metrics.joblib 内容
  - n_seeds: int
  - n_repeats: int
- 边界处理: 目录不存在或文件缺失时报 FileNotFoundError 并提示正确路径
</action>

<acceptance_criteria>
- `grep "load_simulation_data" scripts/3.behavior_comparison.py` 找到函数定义
- 函数接受 sim_dir, subject, spec_suffix, seeds 四个参数
- 返回 dict 包含 all_sim_trials, per_seed_trials, metrics, n_seeds, n_releases 五个键
</acceptance_criteria>

### 子任务 6.2b: 真实数据加载（复用现有模式）

<action>
实现 `load_real_trials()` 函数：
- 参数: data_path (str | Path) — 真实数据 joblib 路径
- 复用 scripts/3.compare_agent.py 的 load_subject_trials 模式
- 从 DataFrame 或 dict 中提取 trials，每个 trial 含 fixation_seq 和 chosen_path
- 返回: list[dict]
- 确保每个 trial 含 fixation_seq (list[int], 1-based) 和 chosen_path (tuple[int,int,int])
</action>

<acceptance_criteria>
- `grep "load_real_trials" scripts/3.behavior_comparison.py` 找到函数定义
- 返回列表中每个 dict 含 "fixation_seq" 和 "chosen_path" 键
- 兼容 DataFrame 格式和 dict 格式的 joblib
</acceptance_criteria>

### 子任务 6.2c: CLI 参数解析

<action>
实现 `build_parser()`：
- --sim-dir: 必选，Phase 5 输出目录（自动扫描 *seed*.joblib）（D-02）
- --data-path: 必选，真实数据 joblib 路径（D-02）
- --fit-path: 必选，拟合结果 joblib 路径（获取参数和 geom）（D-02）
- --output-dir: 默认 "outputs/behavior_comparison"
- --seeds: 逗号分隔整数，默认 "0,1,2,3,4,5,6,7,8,9"（D-11）
- --max-steps: 默认 20，注视频率矩阵的步数截断上限
- --subject: 可选，subject 名称（默认从 --data-path 推导）
- --skip-existing: flag，跳过已存在的输出文件
</action>

<acceptance_criteria>
- `grep "sim.dir" scripts/3.behavior_comparison.py` 找到必选参数定义
- `grep "data.path" scripts/3.behavior_comparison.py` 找到必选参数定义
- `grep "fit.path" scripts/3.behavior_comparison.py` 找到必选参数定义
- `grep "seeds" scripts/3.behavior_comparison.py` 找到默认值包含 "0,1,2,3,4,5,6,7,8,9"
</acceptance_criteria>

### 子任务 6.2d: 主对比分析流程

<action>
实现 `run_comparison()` 函数：
- 流程:
  1. 加载真实数据 → data_trials
  2. 加载拟合结果 → explore_params, stop_params, choice_params, model_spec
  3. 解析 subject 名称和 model_spec_suffix
  4. 从 --sim-dir 加载仿真数据 → sim_data（per seed）
  5. 合并所有 seed 仿真结果为 all_sim_trials
  6. **单 pool 对比**（全 seed 合并后 vs 真实数据）:
     a. compare_exploration_length(all_sim_steps, data_steps) → exploration_result
     b. compare_fixation_probability(all_sim_trials, data_trials, max_steps) → fixation_result
     c. compare_path_choice(all_sim_trials, data_trials) → path_result
  7. **多 seed 稳健性**（每 seed 单独 vs 真实数据）:
     a. 对每个 seed 重复 6a/6b/6c 计算
     b. compute_multi_seed_robustness(per_seed_exploration, "ks", "ks_pvalue") → exploration_robustness
     c. compute_multi_seed_robustness(per_seed_fixation, "chi2", "chi2_pvalue") → fixation_robustness
     d. compute_multi_seed_robustness(per_seed_path, "chi2", "chi2_pvalue") → path_robustness
  8. BH-FDR 校正: 收集三类检验的 p 值（单 pool 的 3 个 p 值）→ bh_fdr_correct → fdr_result
  9. 保存输出 joblib:
     - 文件名: {subject}_{spec_suffix}_comparison.joblib
     - 内容: {
         "metadata": {...model_spec, seeds, n_repeats, ...},
         "exploration": exploration_result,
         "fixation": fixation_result,
         "path_choice": path_result,
         "fdr_correction": fdr_result,
         "robustness": {
           "exploration": exploration_robustness,
           "fixation": fixation_robustness,
           "path_choice": path_robustness,
         },
         "per_seed": {
           "exploration": {seed: result, ...},
           "fixation": {seed: result, ...},
           "path_choice": {seed: result, ...},
         },
       }
  10. 打印汇总表
- 数据提取:
  - sim_steps = [len(t["fixation_seq"]) for t in sim_trials]
  - data_steps = [len(t["fixation_seq"]) for t in data_trials]
  - sim_trials 和 data_trials 的 fixation_seq 为 1-based 节点列表
  - chosen_path 为 1-based 3-tuple
</action>

<acceptance_criteria>
- `grep "run_comparison" scripts/3.behavior_comparison.py` 找到函数定义
- 输出 joblib 包含 exploration, fixation, path_choice, fdr_correction, robustness 五个顶层键
- robustness 包含 exploration, fixation, path_choice 三个子键
- 每个 robustness 子键包含 conclusion_consistent 字段
- 单 pool p 值经 BH-FDR 校正后结果在 fdr_correction 中
</acceptance_criteria>

### 子任务 6.2e: ECDF 图和热图输出

<action>
实现 `plot_comparison_figures()` 函数：
- 参数: comparison_result (dict), output_dir (Path), subject (str)
- 图 1: 探索长度 ECDF 对比图
  - X 轴: 探索步数, Y 轴: 累积概率
  - 两条线: 仿真 (蓝色) vs 数据 (黑色)
  - 标注 KS 统计量和 p 值
  - 保存为 PNG, DPI=150
- 图 2: 14 节点注视频率热图
  - 两个子图: 上=仿真, 下=真实数据
  - X 轴: 步数 t (1..max_steps), Y 轴: 节点 (1..14)
  - 颜色映射: 注视频率 0-1
  - 保存为 PNG, DPI=150
- 图 3: 路径选择频率柱状图
  - 8 条路径，并排双柱 (仿真蓝 / 数据黑)
  - X 轴: 路径编号 (1-8), Y 轴: 选择频率
  - 标注 χ² 统计量和 p 值
  - 保存为 PNG, DPI=150
- 返回: dict，键为 "ecdf", "heatmap", "path_bar"，值为输出文件路径
- 使用 matplotlib，非交互后端 (agg)
</action>

<acceptance_criteria>
- `grep "plot_comparison_figures" scripts/3.behavior_comparison.py` 找到函数定义
- 输出 3 个 PNG 文件
- ECDF 图包含仿真和数据两条线
- 热图包含 sim 和 data 两个子图
- 路径柱状图包含 8 条路径的双柱对比
</acceptance_criteria>

### 子任务 6.2f: 汇总打印函数

<action>
实现 `_print_summary()` 函数：
- 打印格式化汇总表，包含:
  1. 探索长度: KS统计量, p值(原始+FDR校正), Cohen's d, Wasserstein
  2. 注视概率: χ²统计量, p值(原始+FDR校正), Cramér's V
  3. 路径选择: χ²统计量, p值(原始+FDR校正), Cramér's V
  4. 多 seed 稳健性: 每个检验的结论一致性, p 值范围
  5. 显著性标记: * p<0.05, ** p<0.01, *** p<0.001
</action>

<acceptance_criteria>
- `grep "_print_summary" scripts/3.behavior_comparison.py` 找到函数定义
- 打印内容包含 KS、χ²、Wasserstein、Cohen's d、Cramér's V 全部指标
- 打印内容包含 FDR 校正后 p 值
- 打印内容包含结论一致性标记
</acceptance_criteria>

---

## Task 6.3: 实现 `tests/test_distribution.py` — 统计检验函数测试

<read_first>
- model/distribution.py (Task 6.1 产出)
- model/constants.py (NODE_COUNT, PATH_COUNT)
- model/geometry.py (LEGAL_PATHS)
- model/validation.py (compute_validation_metrics 对比参考)
- tests/test_validation.py (测试风格参考)
</read_first>

### 子任务 6.3a: 探索长度分布测试

<action>
实现 TestCompareExplorationLength 测试类：
- test_identical_distributions: 相同分布 → KS p > 0.05, Cohen's d ≈ 0, Wasserstein ≈ 0
- test_different_distributions: 明显不同的分布 → KS p < 0.05, Cohen's d > 0, Wasserstein > 0
- test_empty_inputs: 空列表输入不报错，返回零值
- test_single_element: 单元素列表可计算
- test_ecdf_shape: ecdf_x, sim_ecdf, data_ecdf 长度合理
- test_cohens_d_sign: sim_mean > data_mean 时 d > 0，反之 < 0
</action>

<acceptance_criteria>
- `grep "TestCompareExplorationLength" tests/test_distribution.py` 找到测试类
- `grep "test_identical_distributions" tests/test_distribution.py` 找到测试方法
- `grep "test_empty_inputs" tests/test_distribution.py` 找到测试方法
- `python -m unittest tests.test_distribution::TestCompareExplorationLength` 全绿
</acceptance_criteria>

### 子任务 6.3b: 注视概率分布测试

<action>
实现 TestCompareFixationProbability 测试类：
- test_freq_matrix_shape: 返回的 freq_matrix 形状 = (14, max_steps)
- test_freq_matrix_row_sums_approx_one: 每列（步数）的行和 ≈ 1.0（因为每个试次每步恰好注视 1 个节点）
- test_identical_fixation: 相同 fixation_seq → χ² p > 0.05
- test_different_fixation: 明显不同的注视模式 → χ² p < 0.05
- test_empty_trials: 空列表输入返回零矩阵
- test_cramers_v_range: Cramér's V ∈ [0, 1]
</action>

<acceptance_criteria>
- `grep "TestCompareFixationProbability" tests/test_distribution.py` 找到测试类
- `grep "test_freq_matrix_shape" tests/test_distribution.py` 找到测试方法
- `grep "test_cramers_v_range" tests/test_distribution.py` 找到测试方法
- `python -m unittest tests.test_distribution::TestCompareFixationProbability` 全绿
</acceptance_criteria>

### 子任务 6.3c: 路径选择分布测试

<action>
实现 TestComparePathChoice 测试类：
- test_path_freq_covers_all_legal: freq dict 键集合 = LEGAL_PATHS 的 8 条路径
- test_path_freq_sums_to_one: sim_path_freq 和 data_path_freq 各自 sum ≈ 1.0
- test_identical_paths: 相同路径选择 → χ² p > 0.05
- test_different_paths: 极端不同的路径选择 → χ² p < 0.05
- test_empty_trials: 空列表返回零频率零统计量
- test_cramers_v_range: Cramér's V ∈ [0, 1]
</action>

<acceptance_criteria>
- `grep "TestComparePathChoice" tests/test_distribution.py` 找到测试类
- `grep "test_path_freq_covers_all_legal" tests/test_distribution.py` 找到测试方法
- `grep "test_cramers_v_range" tests/test_distribution.py` 找到测试方法
- `python -m unittest tests.test_distribution::TestComparePathChoice` 全绿
</acceptance_criteria>

### 子任务 6.3d: BH-FDR 校正测试

<action>
实现 TestBhFdrCorrect 测试类：
- test_no_correction_needed: 全部 > 0.05 的 p 值 → corrected 全 > 0.05
- test_correction_works: [0.01, 0.04, 0.03] → 校正后最显著者 < 0.05
- test_monotonicity: 校正后 p 值满足 step-down 单调性
- test_empty_inputs: 空列表返回空数组
- test_single_pvalue: 单个 p 值校正后 = 原值
- test_rejected_mask: 返回 rejected 布尔数组与校正后 p < 0.05 一致
</action>

<acceptance_criteria>
- `grep "TestBhFdrCorrect" tests/test_distribution.py` 找到测试类
- `grep "test_monotonicity" tests/test_distribution.py` 找到测试方法
- `grep "test_rejected_mask" tests/test_distribution.py` 找到测试方法
- `python -m unittest tests.test_distribution::TestBhFdrCorrect` 全绿
</acceptance_criteria>

### 子任务 6.3e: 多 seed 稳健性测试

<action>
实现 TestComputeMultiSeedRobustness 测试类：
- test_consistent_conclusion: 全部 seed p > 0.05 → conclusion_consistent=True
- test_inconsistent_conclusion: 部分 seed p < 0.05 → conclusion_consistent=False
- test_fdr_applied: 返回的 corrected_pvalues 为 BH-FDR 校正后结果
- test_effect_size_stats: effect_size_mean/std 正确计算
- test_empty_inputs: 空 per_seed_results 返回空结构
</action>

<acceptance_criteria>
- `grep "TestComputeMultiSeedRobustness" tests/test_distribution.py` 找到测试类
- `grep "test_consistent_conclusion" tests/test_distribution.py` 找到测试方法
- `grep "test_inconsistent_conclusion" tests/test_distribution.py` 找到测试方法
- `python -m unittest tests.test_distribution::TestComputeMultiSeedRobustness` 全绿
</acceptance_criteria>

---

## Verification Criteria

### DIST-01 验证（探索长度分布对比）
- [ ] `compare_exploration_length()` 输出 KS 统计量 + p 值 + Wasserstein 距离 + Cohen's d + ECDF 数据
- [ ] 正确参数下 KS p > 0.05（模型-数据无显著差异）
- [ ] Cohen's d 计算使用 pooled_std
- [ ] 破坏性参数下 KS p < 0.05（验证检测能力）

### DIST-02 验证（注视概率分布对比）
- [ ] `compare_fixation_probability()` 输出 χ² 统计量 + p 值 + Cramér's V + 频率矩阵
- [ ] 频率矩阵形状 (14, max_steps)，行索引 = 0-based 节点编号
- [ ] Cramér's V ∈ [0, 1]
- [ ] 热图输出为 PNG 文件

### DIST-03 验证（路径选择分布对比）
- [ ] `compare_path_choice()` 输出 χ² 统计量 + p 值 + Cramér's V + 路径频率
- [ ] 路径频率覆盖全部 8 条 LEGAL_PATHS
- [ ] 柱状图输出为 PNG 文件

### BH-FDR 验证
- [ ] BH-FDR 校正算法实现正确
- [ ] 3 个检验的 BH-FDR 校正 p 值在输出中报告

### 多 seed 稳健性验证
- [ ] ≥10 seed 的结果汇总
- [ ] 结论一致性字段 conclusion_consistent 正确反映跨 seed 一致性
- [ ] 校正后 p 值跨 seed 汇总

### 脚本端到端验证
- [ ] `python scripts/3.behavior_comparison.py --sim-dir ... --data-path ... --fit-path ...` 可独立运行
- [ ] 输出 joblib 包含 exploration, fixation, path_choice, fdr_correction, robustness 全部键
- [ ] 输出 3 个 PNG 图（ECDF / 热图 / 柱状图）

## must_haves
1. `model/distribution.py` 包含全部 5 个公开函数
2. `scripts/3.behavior_comparison.py` 可独立执行完整对比流程
3. 所有测试 `python -m unittest tests.test_distribution` 绿色通行
4. model/__init__.py 新增 distribution 模块导出
5. BH-FDR 校正实现正确并通过 step-down 单调性测试
6. 多 seed 稳健性报告包含 conclusion_consistent 字段
7. 参数恢复 (PARAM-01/02) 不在本 Phase 范围内——未误包含

---

*Phase: 06-behavior-comparison-param-recovery*
*Plan 创建日期: 2026-05-07*
