# Phase 6 Summary: 行为分布对比

**Phase:** 06-behavior-comparison-param-recovery
**Status:** ✅ 完成
**Date:** 2026-05-07

## 交付物

| 文件 | 类型 | 任务 | 状态 |
|------|------|------|------|
| `model/distribution.py` | 新增核心模块 | 6.1 | ✅ 5 个公开函数 |
| `model/__init__.py` | 更新导出 | 6.1f | ✅ 5 个新导出 |
| `scripts/3.behavior_comparison.py` | 新增脚本 | 6.2 | ✅ 完整 CLI 流程 |
| `tests/test_distribution.py` | 新增测试 | 6.3 | ✅ 31 测试全绿 |

## 需求覆盖

| 需求 ID | 描述 | 实现位置 | 验证方式 |
|---------|------|---------|---------|
| DIST-01 | 探索长度分布对比：KS + Wasserstein + ECDF | `distribution.compare_exploration_length()` | 6 测试 |
| DIST-02 | 注视概率分布对比：χ² + Cramér's V + 热图 | `distribution.compare_fixation_probability()` | 6 测试 |
| DIST-03 | 路径选择分布对比：χ² + Cramér's V + 柱状图 | `distribution.compare_path_choice()` | 6 测试 |
| (BH-FDR) | BH-FDR 多重检验校正 | `distribution.bh_fdr_correct()` | 7 测试 |
| (多 seed) | 多 seed 稳健性汇总 | `distribution.compute_multi_seed_robustness()` | 5 测试 |

## 关键实现细节

### model/distribution.py
- **compare_exploration_length**: KS 检验 + Wasserstein 距离 + Cohen's d (pooled_std) + ECDF 数据
- **compare_fixation_probability**: 14×max_steps 频率矩阵 + χ² 列联表检验(过滤零列) + Cramér's V
- **compare_path_choice**: 8 条 LEGAL_PATHS 频率统计 + χ² 列联表检验 + Cramér's V
- **bh_fdr_correct**: 标准BH-FDR算法，升序排列 → p×m/rank → step-down单调性 → 映射回原始顺序
- **compute_multi_seed_robustness**: 跨seed p值BH-FDR校正 + 结论一致性 + 效果量自动检测

### scripts/3.behavior_comparison.py
- **CLI**: --sim-dir/--data-path/--fit-path (3必选) + --seeds(默认0-9) + --max-steps + --subject + --skip-existing
- **load_simulation_data**: 扫描 `{subject}_{spec_suffix}_seed{N}.joblib`，合并所有seed，加载 `_metrics.joblib`
- **load_real_trials**: 兼容 DataFrame/dict 格式
- **run_comparison**: 单pool对比 + 多seed稳健性 + BH-FDR + 输出joblib + 图表 + 汇总表
- **plot_comparison_figures**: 3张PNG (ECDF/heatmap/path_bar)，DPI=150

### 测试覆盖
- 31个测试全绿，覆盖: 相同/不同分布、空输入、单元素、ECDF形状、Cohen's d符号、频率矩阵形状/行和、Cramér's V范围、BH-FDR单调性/全同等值、结论一致性

## Commits

1. `f744e6c` feat: implement model/distribution.py — statistical comparison functions for behavior distributions (DIST-01/02/03)
2. `c8d1bf2` feat: add distribution module exports to model/__init__.py
3. `de12f15` feat: implement scripts/3.behavior_comparison.py — behavior distribution comparison script
4. `def949d` test: implement tests/test_distribution.py — 31 tests for distribution comparison functions

## 测试结果

```
tests/test_distribution.py: 31 passed
model/__init__.py exports: 验证5个新导出函数可 from model import
全量测试套件: 356 tests, 3 pre-existing failures (unrelated)
```

## 潜在风险

1. **χ²检验低期望频次**: 当某些cell期望频次<5时效力下降；可考虑G-test或合并低频列
2. **ECDF网格合并**: 两样本在并集唯一值上计算ECDF，step绘制不受影响
3. **Cramér's V上界**: 对宽列联表可能低估关联强度
4. **多seed BH-FDR**: 当前对每类检验的跨seed p值做FDR，符合PLAN设计
