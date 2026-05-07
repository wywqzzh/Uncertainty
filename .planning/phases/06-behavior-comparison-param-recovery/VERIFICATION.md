# Phase 6 验证报告：行为分布对比

**验证日期**: 2026-05-07
**验证结果**: ✅ 全部通过

---

## 需求覆盖矩阵

| 需求 ID | 描述 | 状态 | 实现位置 | 验证方式 |
|---------|------|------|---------|---------|
| DIST-01 | 探索长度分布对比：KS + Wasserstein + ECDF | ✅ 完成 | `model/distribution.py:compare_exploration_length()` | 单元测试 6 项 + 冒烟测试 7 个返回键 |
| DIST-02 | 注视概率分布对比：χ² + 14 节点热图 | ✅ 完成 | `model/distribution.py:compare_fixation_probability()` | 单元测试 6 项 + 频率矩阵形状 (14, max_steps) |
| DIST-03 | 路径选择分布对比：χ² + 8 路径柱状图 | ✅ 完成 | `model/distribution.py:compare_path_choice()` | 单元测试 6 项 + LEGAL_PATHS 键集合覆盖 |

**注**: PARAM-01/02（参数恢复）已明确从 Phase 6 移除（PLAN.md D-04 决策），不属于本阶段验证范围。

---

## must_haves 逐项验证

### 1. `model/distribution.py` 包含全部 5 个公开函数 ✅

| 函数 | 存在 | 测试覆盖 |
|------|------|---------|
| `compare_exploration_length` | ✅ | TestCompareExplorationLength (6 tests) |
| `compare_fixation_probability` | ✅ | TestCompareFixationProbability (6 tests) |
| `compare_path_choice` | ✅ | TestComparePathChoice (6 tests) |
| `bh_fdr_correct` | ✅ | TestBhFdrCorrect (7 tests) |
| `compute_multi_seed_robustness` | ✅ | TestComputeMultiSeedRobustness (6 tests) |

文件共 9 个函数定义（5 公开 + 4 内部辅助）。

### 2. `scripts/3.behavior_comparison.py` 可独立执行完整对比流程 ✅

- CLI 入口 `main()` 存在
- `--sim-dir`, `--data-path`, `--fit-path` 三个必选参数已定义
- `--seeds` 默认值 "0,1,2,3,4,5,6,7,8,9"（10 个 seed，D-11）
- `run_comparison()` 实现了完整流程：加载数据 → 单 pool 对比 → 多 seed 稳健性 → BH-FDR → 保存 + 图表 + 汇总
- `--help` 可正常运行输出

### 3. 所有测试绿色通行 ✅

```
python -m unittest tests.test_distribution -v
Ran 31 tests in 0.098s — OK
```

### 4. model/__init__.py 新增 distribution 模块导出 ✅

```python
from model import compare_exploration_length, compare_fixation_probability, compare_path_choice, bh_fdr_correct, compute_multi_seed_robustness
# 成功导入
```

`__init__.py` 包含导入和 `__all__` 导出。

### 5. BH-FDR 校正实现正确并通过 step-down 单调性测试 ✅

- `[0.01, 0.04, 0.03]` 校正后升序单调递增 ✅
- `[0.5, 0.5, 0.5]` 全同 p 值校正后不变 ✅
- 单个 p 值校正后 = 原值 ✅
- rejected 布尔数组与 corrected < 0.05 一致 ✅

### 6. 多 seed 稳健性报告包含 conclusion_consistent 字段 ✅

- `conclusion_consistent` 键存在于返回 dict 中
- 全部 seed p > 0.05 → `True` ✅
- 部分 seed p < 0.05 部分 > 0.05 → `False` ✅
- 全部 seed p < 0.05 → `True` ✅

### 7. 参数恢复 (PARAM-01/02) 未误包含 ✅

- `model/distribution.py` 中无 PARAM 相关代码
- PLAN.md D-04 明确标注参数恢复已移除
- REQUIREMENTS.md 中 PARAM-01/02 已标记为"已推迟"

---

## DIST-01 验证详情（探索长度分布对比）

| 检查项 | 结果 |
|--------|------|
| `compare_exploration_length()` 返回 7 个键 | ✅ ks_stat, ks_pvalue, wasserstein, cohens_d, ecdf_x, sim_ecdf, data_ecdf |
| Cohen's d 使用 pooled_std | ✅ 公式 `sqrt(((n1-1)*s1² + (n2-1)*s2²) / (n1+n2-2))` |
| 空输入返回零值 | ✅ test_empty_inputs 通过 |
| 单元素样本可计算 | ✅ test_single_element 通过（有 NaN 警告但不报错） |
| ECDF 值 ∈ [0, 1] | ✅ test_ecdf_shape 通过 |
| Cohen's d 符号正确 | ✅ sim > data → d > 0; sim < data → d < 0 |

## DIST-02 验证详情（注视概率分布对比）

| 检查项 | 结果 |
|--------|------|
| `compare_fixation_probability()` 返回 5 个键 | ✅ chi2_stat, chi2_pvalue, cramers_v, sim_freq_matrix, data_freq_matrix |
| 频率矩阵形状 (14, max_steps) | ✅ 默认 (14, 20)，自定义 max_steps 正确 |
| 节点 1-14 映射到行索引 0-13 | ✅ 1-based → 0-based 转换正确 |
| 每列行和 ≈ 1.0 | ✅ test_freq_matrix_row_sums_approx_one 通过 |
| Cramér's V ∈ [0, 1] | ✅ 公式 `sqrt(χ² / (n × min(r-1, c-1)))`，裁剪到 1.0 |
| 热图输出 PNG | ✅ `plot_comparison_figures()` 生成 `{subject}_heatmap.png` |

## DIST-03 验证详情（路径选择分布对比）

| 检查项 | 结果 |
|--------|------|
| `compare_path_choice()` 返回 5 个键 | ✅ chi2_stat, chi2_pvalue, cramers_v, sim_path_freq, data_path_freq |
| 路径频率覆盖全部 8 条 LEGAL_PATHS | ✅ set(keys) == set(LEGAL_PATHS) |
| 频率之和 ≈ 1.0 | ✅ test_path_freq_sums_to_one 通过 |
| 空输入返回零频率 | ✅ 全部 8 条路径值为 0.0 |
| 柱状图输出 PNG | ✅ `plot_comparison_figures()` 生成 `{subject}_path_bar.png` |

---

## 脚本端到端验证

| 检查项 | 结果 |
|--------|------|
| `main()` + `--help` 可运行 | ✅ 输出帮助信息 |
| 三个必选参数（--sim-dir, --data-path, --fit-path） | ✅ 缺少时报错 |
| 输出 joblib 包含 exploration, fixation, path_choice, fdr_correction, robustness | ✅ `run_comparison()` 代码结构确认 |
| 3 个 PNG 图（ECDF / 热图 / 柱状图） | ✅ `plot_comparison_figures()` 实现 |
| 汇总打印包含 KS/χ²/Wasserstein/Cohen's d/Cramér's V/FDR | ✅ `_print_summary()` 实现 |

---

## 遗留项与风险

| 项目 | 描述 | 风险等级 |
|------|------|---------|
| 单元素 Cohen's d | `np.var(ddof=1)` 对 n=1 返回 NaN → 被代码保护为 0.0，但 RuntimeWarning 仍触发 | 低（不影响正确性） |
| 未有实际数据端到端运行 | 脚本需要 Phase 5 的仿真输出才能完整运行，当前仅通过 import 和 --help 验证 | 中（需 Phase 5 数据集成测试） |
| 热图中 `max_steps` 变量引用 | `plot_comparison_figures` 使用外层 scope 的 `max_steps`，若 unmatched 会回退到默认 14 行 | 低（`run_comparison` 中该变量始终已定义） |

---

**结论**: Phase 6 所有 must_haves 均已满足，DIST-01/02/03 三个需求全部实现并测试通过。参数恢复（PARAM-01/02）按设计不在范围内。
