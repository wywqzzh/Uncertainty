# Optimal Agent 归档说明

归档时间：2026-09-03

本目录保存从主代码库移除前的 optimal agent 相关代码、脚本、文档和测试。归档目的不是继续维护这套模型，而是在清理主代码库时保留可追溯版本，方便以后需要时手动参考或恢复。

## 归档内容

原始核心模型代码：

```text
src/uncertainty/model/optimal_agent/
```

原始运行、搜索、拟合和画图脚本：

```text
scripts/optimal_agent/
```

原始 optimal-agent 搜索与对比分析模块：

```text
src/uncertainty/analysis/optimal_agent_search.py
src/uncertainty/analysis/value_continuation.py
src/uncertainty/analysis/fixation_sequence_similarity.py
src/uncertainty/analysis/fixation_strategy.py
src/uncertainty/plotting/optimal_agent.py
src/uncertainty/plotting/optimal_agent_search.py
src/uncertainty/plotting/value_continuation.py
src/uncertainty/plotting/fixation_sequence_similarity.py
src/uncertainty/plotting/fixation_strategy.py
```

原始 real/fitted/optimal 对比脚本：

```text
scripts/analysis/compare_fixation_transition_metrics.py
scripts/analysis/plot_fixation_sequence_similarity.py
scripts/analysis/plot_transition_metrics_real_fitted_optimal.py
scripts/analysis/plot_value_continuation_diagnostics.py
scripts/analysis/plot_fixation_strategy_diagnostics.py
```

原始测试：

```text
tests/test_optimal_fit.py
tests/test_planning.py
tests/test_run_optimal_agent.py
tests/test_plot_optimal_agent_diagnostics.py
tests/test_plot_optimal_fit_diagnostics.py
tests/test_fixation_sequence_similarity.py
tests/test_fixation_transition_metrics.py
tests/test_fixation_strategy_diagnostics.py
tests/test_value_continuation_diagnostics.py
```

原始文档：

```text
docs/optimal_agent_updated.html
docs/architecture.html
docs/slides/
```

## 未归档内容

生成数据、生成图片、运行日志和缓存没有复制到本目录。它们属于实验产物，不属于可维护源码。清理时会删除主目录和旧备份目录中的 optimal-agent 相关产物，例如：

```text
outputs/optimal_agent*
figures/optimal_agent
output_backups/**/optimal_agent*
output_backups/**/*value_continuation*
output_backups/**/*transition_metrics_real_fitted_optimal*
output_backups/**/*fixation_strategy_diagnostics*
```

## 恢复方式

如需恢复，请手动把本目录下对应文件复制回原始路径，并同步检查导入路径、测试和文档引用。该归档不会自动参与当前 descriptive model 主流程。
