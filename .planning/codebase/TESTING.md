# TESTING.md — 测试模式与覆盖评估

## 1. 测试框架

- **框架**：`unittest`（标准库），无 pytest 依赖。
- 运行方式：`python -m unittest discover -s tests -p "test_*.py"` 或 `python -m unittest tests.test_model`。
- 每个 `test_*.py` 末尾均有 `if __name__ == "__main__": unittest.main()`。
- 测试类统一继承 `unittest.TestCase`。

## 2. 测试目录结构

```
tests/
├── test_core_math.py              # model/core.py + model/utils.py 的底层数学函数
├── test_model.py                   # 整体模型集成测试（节点→路径→概率→NLL→仿真）
├── test_batch.py                   # 批量 NLL：Numba 内核一致性 + 并行一致性 + model_spec 变体
├── test_forward_scaling.py         # 前向计算 + global_scaling 流程
├── test_fit_optimizer.py           # 优化策略（lbfgsb/de/de_lbfgsb/cmaes）
├── test_fit_script.py              # 2.fit_subject_stages.py 脚本层端到端
├── test_fit_model_grid.py          # 2.fit_model_grid.py 网格拟合流程
├── test_fit_simulation_grid.py     # 2.fit_simulation_grid.py 仿真数据拟合网格
├── test_simulate_model_grid.py     # 1.simulate_model_grid.py 仿真数据生成
├── test_preprocess_data.py         # 1.preprocess_data.py 数据预处理
├── test_plot_model_summary.py      # 3.1.plot_model_summary.py
├── test_plot_obs_sigma.py          # 3.2.plot_obs_sigma.py
├── test_plot_uncertainty_over_time.py # 3.3.plot_belief_over_time.py
├── test_plot_combined_diagnostics.py  # 3.5.plot_combined_diagnostics.py
├── test_plot_simulation_combined_diagnostics.py  # 3.6.plot_simulation_combined_diagnostics.py
├── test_analyze_exploration_left_right_ratio.py  # 3.4.analyze_exploration_left_right_ratio.py
└── test_plot_t0_belief_quality.py  # 已废弃占位符（5 行）
```

**文件总量**：17 个测试文件，约 3591 行。
**测试方法总量**：158 个 `def test_*` 方法。
**测试类总量**：31 个 `TestCase` 子类。

## 3. 测试类与方法详细列表

### test_core_math.py（477 行，11 个类）
| 测试类 | 测试方法数 | 被测函数 |
|--------|-----------|---------|
| `ObsNoiseSqTests` | 6 | `obs_noise_sq` |
| `GetUpdateParamsTests` | 6 | `get_update_params` |
| `BuildExplorationBiasVectorTests` | 5 | `build_exploration_bias_vector` |
| `DecisionCertaintyTests` | 3 | `decision_certainty` |
| `StopProbabilityTests` | 5 | `stop_probability` |
| `NormalizeExplorationContinuousTests` | 5 | `normalize_exploration_continuous` |
| `NormalizeChoiceContinuousTests` | 3 | `normalize_choice_continuous` |
| `ChoiceLogitsFromRegressorsTests` | 3 | `choice_logits_from_regressors` |
| `ZscoreVectorTests` | 3 | `zscore_vector` |
| `ZscoreMatrixColumnsTests` | 3 | `zscore_matrix_columns` |
| `NodeIndexConversionTests` | 3 | `node_to_internal`/`node_to_external` |
| `ApplyColumnScalerTests` | 3 | `apply_column_scaler` |

### test_model.py（444 行，1 个类）
| 测试类 | 测试方法数 | 被测范围 |
|--------|-----------|---------|
| `ModelImplementationTests` | 12 | 几何/模型规格/贝叶斯更新/路径统计/固视概率/选择概率/前向计算/仿真/NLL |

### test_batch.py（272 行，1 个类）
| 测试类 | 测试方法数 | 被测范围 |
|--------|-----------|---------|
| `BatchObjectiveTests` | 4 | Numba NLL vs 逐 trial wrapper 一致性 + 并行一致性 + 非 default model_spec + fixed sigma_prior |

### test_forward_scaling.py（294 行，5 个类）
| 测试类 | 测试方法数 | 被测函数 |
|--------|-----------|---------|
| `RunTrialForwardRawTests` | 5 | `run_trial_forward_raw` |
| `FinalizeTrialFixProbSeqTests` | 4 | `finalize_trial_fix_prob_seq` |
| `ComputeGlobalScalerTests` | 2 | `_compute_global_scaler_from_trials` |
| `RunTrialsForwardGlobalScalingTests` | 4 | `run_trials_forward` (global_scaling) |
| `NumbaVsForwardConsistencyTests` | 1 | exploration NLL 一致性 |

### test_fit_optimizer.py（84 行，1 个类）
| 测试类 | 测试方法数 | 被测函数 |
|--------|-----------|---------|
| `OptimizerStrategyTests` | 4 | `_optimize_with_strategy`（lbfgsb/de/de_lbfgsb/cmaes） |

### test_fit_script.py（214 行，1 个类）
| 测试类 | 测试方法数 | 被测范围 |
|--------|-----------|---------|
| `FitScriptTests` | 5 | CLI 解析 / 数据加载 / 三阶段写入 / fixed sigma / global_scaling metadata |

### test_fit_model_grid.py（280 行，1 个类）
| 测试类 | 测试方法数 | 被测范围 |
|--------|-----------|---------|
| `FitModelGridTests` | 8 | 路径解析 / CLI / 网格展开 / skip-existing / dry-run |

### test_fit_simulation_grid.py（198 行，1 个类）
| 测试类 | 测试方法数 | 被测范围 |
|--------|-----------|---------|
| `FitSimulationGridTests` | 4 | 任务展开 / dry-run / skip-existing / sigma_prior 展开 |

### test_simulate_model_grid.py（198 行，1 个类）
| 测试类 | 测试方法数 | 被测范围 |
|--------|-----------|---------|
| `SimulateModelGridTests` | 7 | 参数解析 / 默认参数 / 固定长度仿真 / DataFrame 仿真 / 输出路径 / CLI / 绘图 |

### test_preprocess_data.py（97 行，1 个类）
| 测试类 | 测试方法数 | 被测范围 |
|--------|-----------|---------|
| `PreprocessDataTests` | 3 | 路径生成 / trial_uid 唯一性 / 无效路径淘汰 |

### test_plot_model_summary.py（210 行，1 个类）
| 测试类 | 测试方法数 | 被测范围 |
|--------|-----------|---------|
| `PlotModelSummaryTests` | 6 | 路径解析 / figure 目录 / CLI / 参数排序 / 偏置填充 / 选择精度 / 绘图输出 |

### test_plot_obs_sigma.py（347 行，1 个类）
| 测试类 | 测试方法数 | 被测范围 |
|--------|-----------|---------|
| `PlotObsSigmaTests` | 多个 | 路径解析 / figure 目录 / CLI / σ_obs 可视化逻辑 |

### test_plot_uncertainty_over_time.py（154 行，1 个类）
| 测试类 | 测试方法数 | 被测范围 |
|--------|-----------|---------|
| `PlotUncertaintyOverTimeTests` | 多个 | 路径解析 / figure 目录 / belief 可视化逻辑 |

### test_plot_combined_diagnostics.py（111 行，1 个类）
| 测试类 | 测试方法数 | 被测范围 |
|--------|-----------|---------|
| `PlotCombinedDiagnosticsTests` | 3 | figure 目录 / CLI / 组合诊断绘图 |

### test_plot_simulation_combined_diagnostics.py（155 行，1 个类）
| 测试类 | 测试方法数 | 被测范围 |
|--------|-----------|---------|
| `PlotSimulationCombinedDiagnosticsTests` | 多个 | CLI / 仿真文件发现 / 前缀解析 |

### test_analyze_exploration_left_right_ratio.py（51 行，1 个类）
| 测试类 | 测试方法数 | 被测范围 |
|--------|-----------|---------|
| `AnalyzeExplorationLeftRightRatioTests` | 1 | 左右侧固视统计 |

### test_plot_t0_belief_quality.py（5 行，已废弃）
| 测试类 | 测试方法数 | 被测范围 |
|--------|-----------|---------|
| （无） | 0 | 对应脚本 `2.9.plot_t0_belief_quality.py` 已不存在 |

## 4. 测试模式

### setUp 模式
- 几乎所有测试类使用 `setUp()` 方法初始化共享 fixture。
- **典型 fixture 内容**：
  ```python
  def setUp(self) -> None:
      self.geom = build_geometry(l=1.0)                  # 几何数据
      self.node_rewards = np.array([3, 1, 5, ...], dtype=np.float64)  # 14 节点奖励
      self.trial = {"trial_id": 1, "node_rewards": ..., "fixation_seq": [...], "chosen_path": (...)}
  ```
- 常用参数字典定义为模块级常量：`EXPLORE_PARAMS`、`STOP_PARAMS`、`CHOICE_PARAMS`，多个测试文件各自定义副本。

### 断言模式
- 数值比较：`self.assertAlmostEqual()`（固定精度）+ `np.testing.assert_allclose()`（相对/绝对容差）+ `np.testing.assert_array_equal()`。
- 异常测试：`with self.assertRaises(ValueError):` / `with self.assertRaisesRegex(ImportError, ...)`。
- 集合/成员测试：`self.assertIn()`、`self.assertNotIn()`。
- 形状测试：`self.assertEqual(array.shape, ...)`。

### 脚本测试模式（importlib 动态加载）
- 所有 `scripts/` 脚本的测试使用 `importlib.util.spec_from_file_location()` 加载：
  ```python
  SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "2.fit_subject_stages.py"
  SPEC = importlib.util.spec_from_file_location("fit_subject_stages", SCRIPT_PATH)
  fit_script = importlib.util.module_from_spec(SPEC)
  SPEC.loader.exec_module(fit_script)
  ```
- 部分测试还用 `sys.modules[SPEC.name] = fit_script` 注册模块（处理内部相互引用的情况）。
- 测试通过模块级变量（如 `fit_script`、`grid_script`、`plot_script`）访问脚本内函数。

### mock 模式
- `test_preprocess_data.py` 临时替换 `load_raw_csv` 函数：
  ```python
  original_loader = preprocess_script.load_raw_csv
  try:
      preprocess_script.load_raw_csv = lambda _: df.copy()
      processed = preprocess_script.preprocess_data(Path("data") / "dummy.csv")
  finally:
      preprocess_script.load_raw_csv = original_loader
  ```
- 不使用 `unittest.mock`，手动替换 + try/finally 恢复。

### 文件系统测试
- 大量使用 `tempfile.TemporaryDirectory()` 创建临时目录，测试输出文件写入和路径解析。
- 使用 `Path` 对象构造路径，`joblib.dump/load` 序列化验证。
- 脚本端到端测试使用真实数据子集（`full_df.iloc[:8].copy()`），写入临时目录后验证输出文件内容。

### Numba 可用性条件测试
- `test_batch.py` 中用 `if NUMBA_AVAILABLE:` 条件跳过 Numba 特定断言，避免无 Numba 环境下测试失败。
- `test_fit_optimizer.py` 中 `cmaes` 测试验证 `ImportError` 消息内容，确认缺少依赖时的清晰报错。

## 5. 模块测试覆盖评估

### model/ 模块覆盖

| 模块 | 行数 | 有直接测试 | 间接测试 | 覆盖评估 |
|------|------|-----------|---------|---------|
| `constants.py` | 119 | 无 | 通过其他模块间接覆盖 | ✅ 充分（纯常量定义 + 编译时校验） |
| `geometry.py` | 165 | `test_model.py`（形状/索引/对称性） | 无 | ✅ 较好 |
| `utils.py` | 518 | `test_core_math.py`（8 个类） | 无 | ✅ 良好 |
| `core.py` | 729 | `test_core_math.py`（6 个类）+ `test_model.py` | 无 | ⚠️ 中等——`fixation_scores_from_regressors`、`fixation_prob_from_features` 等部分函数缺少独立单测 |
| `forward.py` | 499 | `test_forward_scaling.py`（5 个类）+ `test_model.py` | 无 | ✅ 良好 |
| `batch.py` | 1457 | `test_batch.py` + `test_forward_scaling.py` | 无 | ⚠️ 中等——Numba 内核覆盖率受限于内部函数不可直接测试，但通过 wrapper 一致性间接覆盖 |
| `fit.py` | 775 | `test_fit_optimizer.py` | 通过 `test_fit_script.py` 端到端 | ⚠️ 中等——`fit_exploration`/`fit_stopping`/`fit_choice`/`fit_subject` 等高层函数仅端到端覆盖，缺少单元测试 |
| `simulate.py` | 207 | `test_model.py`（1 个方法） | 无 | ⚠️ 较弱——仅测试了 `simulate_trial` 基本输出，`simulate_batch` 无测试 |
| `__init__.py` | 231 | 无（纯聚合导出） | 通过其他测试间接覆盖 | ✅ 充分 |

### scripts/ 模块覆盖

| 脚本 | 行数 | 有测试 | 覆盖评估 |
|------|------|--------|---------|
| `1.preprocess_data.py` | 387 | `test_preprocess_data.py`（3 方法） | ⚠️ 较弱——仅 3 个方法，未覆盖 JSON 解析、edge case |
| `1.simulate_model_grid.py` | 1146 | `test_simulate_model_grid.py`（7 方法） | ✅ 较好 |
| `2.fit_subject_stages.py` | 1173 | `test_fit_script.py`（5 方法） | ⚠️ 中等——覆盖了主流程，但缺少更多 model_spec 组合测试 |
| `2.fit_model_grid.py` | 606 | `test_fit_model_grid.py`（8 方法） | ✅ 良好 |
| `2.fit_simulation_grid.py` | 676 | `test_fit_simulation_grid.py`（4 方法） | ⚠️ 中等 |
| `3.1.plot_model_summary.py` | 1240 | `test_plot_model_summary.py`（6 方法） | ✅ 较好 |
| `3.2.plot_obs_sigma.py` | 868 | `test_plot_obs_sigma.py` | ⚠️ 中等——主要测试路径解析和 CLI |
| `3.3.plot_belief_over_time.py` | 968 | `test_plot_uncertainty_over_time.py` | ⚠️ 中等 |
| `3.4.analyze_exploration_left_right_ratio.py` | 204 | `test_analyze_exploration_left_right_ratio.py`（1 方法） | ❌ 弱 |
| `3.5.plot_combined_diagnostics.py` | 1076 | `test_plot_combined_diagnostics.py`（3 方法） | ⚠️ 较弱 |
| `3.6.plot_simulation_combined_diagnostics.py` | 932 | `test_plot_simulation_combined_diagnostics.py` | ⚠️ 中等 |
| `_common.py` | 133 | 无直接测试 | 通过引用脚本间接覆盖 |

### 无测试模块（重要空缺）

| 模块/函数 | 说明 |
|-----------|------|
| `simulate.batch` | `simulate_batch()` 完全无测试 |
| `utils.expand_sigma_prior_model_specs` | `model/utils.py` 中定义但无任何测试 |
| `core.fixation_scores_from_regressors` | 与 `fixation_scores` 相比缺少独立单测 |
| `core.fixation_prob_from_features` | 仅在 `test_forward_scaling.py` 间接测试 |
| `core.choice_prob`（global_scaling 模式） | 仅 `test_model.py` 中少量测试 |
| `fit.fit_subject` | 高层函数仅通过端到端脚本测试间接覆盖 |
| `fit.fit_subject_from_saved` | 无测试 |
| `batch.py` Numba 内核函数 | 无法直接调用测试（`@njit` 装饰），仅通过 wrapper 层间接验证 |
| `_common.py` 全部 | 无直接测试，仅通过脚本测试间接覆盖 |

## 6. 测试运行命令

```bash
# 激活环境
conda activate uncertainty

# 运行全部测试
python -m unittest discover -s tests -p "test_*.py"

# 运行单个测试模块
python -m unittest tests.test_model
python -m unittest tests.test_core_math
python -m unittest tests.test_batch
python -m unittest tests.test_forward_scaling
python -m unittest tests.test_fit_optimizer
python -m unittest tests.test_fit_script
python -m unittest tests.test_fit_model_grid
python -m unittest tests.test_fit_simulation_grid
python -m unittest tests.test_simulate_model_grid
python -m unittest tests.test_preprocess_data

# 运行单个测试类
python -m unittest tests.test_core_math.ObsNoiseSqTests

# 运行单个测试方法
python -m unittest tests.test_core_math.ObsNoiseSqTests.test_fixation_on_node_zero_noise
```

## 7. 测试差距与改进建议

### 高优先级空缺
1. **`simulate_batch()` 无测试**：批量仿真函数是完整工作流的关键环节，应至少测试输出格式和 trial 数量。
2. **`fit_subject()` / `fit_subject_from_saved()` 缺少单元测试**：当前仅通过 `test_fit_script.py` 的端到端流程间接覆盖——如果脚本层函数签名变更，`fit.py` 层面的回归无法被捕获。
3. **`expand_sigma_prior_model_specs()` 无测试**：此函数控制 sigma_prior 网格搜索的逻辑分支，出错会直接影响网格拟合结果。
4. **`test_plot_t0_belief_quality.py` 应删除**：已废弃的 5 行占位符，不包含任何测试逻辑。

### 中优先级改进
5. **Numba 内核覆盖率**：内核函数因 `@njit` 无法直接单测，但可通过 `_wrapper` 层由更多不同 model_spec 组合的输入来增强间接覆盖。
6. **3.4 分析脚本测试过少**：仅 1 个测试方法，偏置统计计算逻辑存在未覆盖的边界情况（空 DataFrame、零固视等）。
7. **3.5 组合诊断测试过少**：仅 3 个方法，大量绘图辅助函数未测试。
8. **参数 fixture 重复定义**：`EXPLORE_PARAMS`、`STOP_PARAMS`、`CHOICE_PARAMS` 在 `test_model.py`、`test_batch.py`、`test_forward_scaling.py` 中各有一份副本——如参数键名变更，需同步修改多处。应提取到共享 fixture 模块。

### 低优先级改进
9. **缺少随机性回归测试**：如 `simulate_trial()` 的种子固定性测试（相同 seed 产出完全相同结果）、`_jittered_start()` 的分布统计测试。
10. **缺少性能回归测试**：Numba 编译、并行分块的正确性仅通过结果一致性验证，无计时基准。
11. **mock 使用不规范**：`test_preprocess_data.py` 用手动替换 + try/finally 代替 `unittest.mock.patch`，不如 mock 安全（异常路径可能跳过恢复）。
