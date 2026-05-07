# Phase 4 Summary: 最优 vs 猴子对比分析

**完成日期**: 2026-05-07
**状态**: 完成

---

## 已完成任务

### Task 4.1: 实现 model/comparison.py 核心对比函数 ✅

实现 9 个核心对比分析函数：

| 函数 | 需求 | 说明 |
|---|---|---|
| `extract_fit_params()` | 数据准备 | 从拟合 joblib 提取三阶段参数 + model_spec |
| `build_trial_configs_from_trials()` | 数据准备 | trials → trial_configs 格式转换 |
| `find_best_path()` | 数据准备 | 据节点真实奖励选出总价值最路径 |
| `find_implicit_cost()` | COMP-02 | 二分搜索隐含探索成本（D-01/D-02/D-03） |
| `make_no_bias_explore_params()` | 偏置分解 | 偏置参数清零（D-07/D-09） |
| `run_bias_decomposition()` | 偏置分解 | 三条件仿真 + 分解指标（D-08） |
| `compute_uncertainty_trajectories()` | COMP-01 | σ 轨迹均值 ± SEM |
| `compute_efficiency_metrics()` | COMP-02 | KS 检验 + Wasserstein 距离 |
| `compute_path_accuracy()` | COMP-03 | Wilson score CI 正确率对比 |

### Task 4.2: 实现 scripts/3.compare_agent.py ✅

CLI 脚本一次运行产出全部 COMP-01/02/03 指标 + 偏置分解。

### Task 4.3: 更新 model/__init__.py 导出 ✅

9 个 comparison 函数添加到公共 API。

### Task 4.4: 实现测试 tests/test_comparison.py ✅

40 个测试用例，覆盖全部 9 个函数。

### Task 4.5: 端到端验证 ✅

- 全部 144 个测试通过（test_comparison + test_optimal + test_voi）
- CLI --help 正常
- from model import 全部 9 个函数成功

---

## 需求覆盖

| 需求 ID | 状态 | 实现位置 |
|---|---|---|
| COMP-01 | ✅ 完成 | model/comparison.py: compute_uncertainty_trajectories() |
| COMP-02 | ✅ 完成 | model/comparison.py: find_implicit_cost() + compute_efficiency_metrics() |
| COMP-03 | ✅ 完成 | model/comparison.py: compute_path_accuracy() |

---

## 产出物清单

| 文件 | 类型 | 状态 |
|---|---|---|
| model/comparison.py | 新增代码 | ✅ 完成 |
| scripts/3.compare_agent.py | 新增脚本 | ✅ 完成 |
| tests/test_comparison.py | 新增测试 | ✅ 完成 |
| model/__init__.py | 更新导出 | ✅ 完成 |

---

## 设计要点

1. **隐含探索成本二分搜索**：在 [0, 5.0] 区间搜索 cost_per_fixation，使 VOI agent 平均步数与真实数据/猴子模型匹配（tolerance=0.5步）
2. **偏置分解**：bias_cost + strategy_gap = total_gap（D-08 精确等式）
3. **Wilson score interval**：用于路径正确率的 95% CI
4. **公平对比**：所有仿真共享 σ_min/α_obs/σ_prior + init_belief
5. **猴子模型 sigma_traj 缺失处理**：优雅降级为零数组
