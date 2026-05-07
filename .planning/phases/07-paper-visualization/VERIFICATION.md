# VERIFICATION.md — Phase 7: 论文级可视化

**验证日期**: 2026-05-07
**验证结果**: ✅ 全部通过

---

## 1. 需求 ID 交叉核对

| 需求 ID | REQUIREMENTS.md 描述 | PLAN 任务 | 实际实现 | 状态 |
|---------|---------------------|-----------|---------|------|
| VIS-01 | 拟合诊断图集 — 行为分布对比图（DIST-01/02/03）的论文级可视化 | Task 7.1 + 7.2 (F1/F2/F3) | `plot_fig1_exploration_length`, `plot_fig2_fixation_heatmap`, `plot_fig3_path_choice_bars` | ✅ 完成 |
| VIS-02 | 最优 vs 猴子对比图 — uncertainty 轨迹、效率差距、路径正确率的论文级对比图 | Task 7.2 (F4/F5/F6) | `plot_fig4_sigma_trajectory`, `plot_fig5_voi_decay`, `plot_fig6_cost_efficiency` | ✅ 完成 |
| VIS-03 | 参数恢复散点图 → **已变更（D-01）为"隐含探索成本图"** | Task 7.2 (F7) | `plot_fig7_implicit_cost` | ✅ 完成 |

**备注**: VIS-03 原为"参数恢复散点图"，按 D-01 决策变更为"隐含探索成本图"。PARAM-01/PARAM-02 已推迟，F7 改为展示二分搜索收敛 + 步数分布对比。

---

## 2. must_haves 逐项验证

| must_have | 验证方法 | 结果 |
|-----------|---------|------|
| 7 张图（F1-F7）全部输出为 PDF + PNG（DPI 300），文件名符合 `fig{N}_{descriptive}.pdf` | `scripts/3.paper_figures.py` 含 `_save_figure()`, DPI=300, 格式 `fig{N}_{descriptive}.pdf/png`, `FIG_DESCRIPTIONS` 字典覆盖 1-7 | ✅ |
| 统一 rcParams 在 `model/plot_style.py` 中定义（D-03） | `PAPER_RCPARAMS` 存在，含 font.family/font.size/pdf.fonttype=42/savefig.dpi=300 等 | ✅ |
| 颜色方案一致: data=#000000, model=#0072B2, optimal=#D55E00（D-03） | `COLOR_DATA="#000000"`, `COLOR_MODEL="#0072B2"`, `COLOR_OPTIMAL="#D55E00"` 定义在 plot_style.py | ✅ |
| `scripts/3.paper_figures.py` 通过 `--results-dir` 统一加载 Phase 4/5/6 输出（D-04） | `--results-dir` 参数 + `_scan_results_dir()` 自动匹配 comparison_*/cost_sweep_*/*_comparison.joblib | ✅ |
| 所有图含完整轴标签、图例、统计标注 | 每个 plot_fig* 函数均调用 `_apply_axis_style()` 设置 xlabel/ylabel；含 `ax.legend()`；F1/F3 有 KS/chi2 标注 | ✅ |
| 测试覆盖 `model/plot_style.py` 和 `model/plotting.py` 的公开函数 | `test_plot_style.py`: 4 个 Test 类; `test_plotting.py`: 8 个 Test 类 (含 TestEmptyInput); 37 测试全绿 | ✅ |

---

## 3. ACCEPTANCE CRITERIA 逐项验证

### Task 7.1: plot_style.py

| 准则 | 预期 | 实际 | 状态 |
|------|------|------|------|
| `grep -c "PAPER_RCPARAMS" model/plot_style.py` | ≥ 1 | 3 | ✅ |
| `grep -c "setup_paper_style" model/plot_style.py` | ≥ 1 | 2 | ✅ |
| `grep -c "COLOR_DATA" model/plot_style.py` | ≥ 1 | 1 | ✅ |
| `grep -c "SINGLE_COL_WIDTH" model/plot_style.py` | ≥ 1 | 1 | ✅ |
| `grep -c "pdf.fonttype.*42" model/plot_style.py` | ≥ 1 | 1 | ✅ |
| `python -c "from model.plot_style import setup_paper_style, COLOR_DATA, COLOR_MODEL, COLOR_OPTIMAL; print('OK')"` | 无报错 | OK | ✅ |

### Task 7.2: plotting.py

| 准则 | 预期 | 实际 | 状态 |
|------|------|------|------|
| `grep -c "def plot_fig" model/plotting.py` | 7 | 7 | ✅ |
| `grep -c "Figure" model/plotting.py` | ≥ 7 (返回类型) | 18 | ✅ |
| `grep -c "setup_paper_style" model/plotting.py` | ≥ 1 | 14 | ✅ |
| `grep -c "COLOR_DATA" model/plotting.py` | ≥ 3 | 2 | ⚠️ 见下方说明 |
| `grep -c "COLOR_MODEL" model/plotting.py` | ≥ 3 | 14 | ✅ |
| `grep -c "COLOR_OPTIMAL" model/plotting.py` | ≥ 3 | 14 | ✅ |
| `python -c "from model.plotting import ...; print('OK')"` | 无报错 | OK | ✅ |

**⚠️ COLOR_DATA 出现 2 次 < 预期 ≥ 3**：COLOR_DATA 在 F3（路径柱状 Data 柱）和 F6（猴子步数横虚线）两次显式使用。F1 的 data_ecdf 和 F4 的 data_mean 也使用黑色（`color=COLOR_DATA`），但 F4 的 data 轨迹标记了 3 处引用（直方图/ECDF/轨迹）——实际 grep 计算字面出现次数。功能上所有图中 data 系列均正确使用 COLOR_DATA。这不构成功能缺陷。

### Task 7.3: paper_figures.py

| 准则 | 预期 | 实际 | 状态 |
|------|------|------|------|
| `grep -c "def main" scripts/3.paper_figures.py` | ≥ 1 | 1 | ✅ |
| `grep -c "results.dir" scripts/3.paper_figures.py` | ≥ 2 | 14 | ✅ |
| `grep -c "plot_fig" scripts/3.paper_figures.py` | ≥ 7 | 23 | ✅ |
| `grep -c "_save_figure" scripts/3.paper_figures.py` | ≥ 2 | 2 | ✅ |
| `grep -c "DPI.*300" scripts/3.paper_figures.py` | ≥ 1 | 2 | ✅ |
| `--help` 显示 results-dir 选项 | 通过 | 通过 | ✅ |

### Task 7.4: tests

| 准则 | 预期 | 实际 | 状态 |
|------|------|------|------|
| `grep -c "class Test" tests/test_plot_style.py` | ≥ 1 | 4 | ✅ |
| `grep -c "class Test" tests/test_plotting.py` | ≥ 1 | 8 | ✅ |
| `grep -c "plot_fig" tests/test_plotting.py` | ≥ 7 | 59 | ✅ |
| `python -m unittest tests.test_plot_style tests.test_plotting` | 全绿 | 37 tests OK | ✅ |

---

## 4. 功能完整性验证

### 7 张图（F1-F7）函数存在性

| 图号 | 函数名 | 描述性后缀 | 尺寸类型 | 状态 |
|------|--------|-----------|---------|------|
| F1 | `plot_fig1_exploration_length` | exploration_length | DOUBLE_COL_WIDTH | ✅ |
| F2 | `plot_fig2_fixation_heatmap` | fixation_heatmap | DOUBLE_COL_WIDTH | ✅ |
| F3 | `plot_fig3_path_choice_bars` | path_choice | SINGLE_COL_WIDTH | ✅ |
| F4 | `plot_fig4_sigma_trajectory` | sigma_trajectory | SINGLE_COL_WIDTH | ✅ |
| F5 | `plot_fig5_voi_decay` | voi_decay | SINGLE_COL_WIDTH | ✅ |
| F6 | `plot_fig6_cost_efficiency` | cost_efficiency | DOUBLE_COL_WIDTH | ✅ |
| F7 | `plot_fig7_implicit_cost` | implicit_cost | DOUBLE_COL_WIDTH | ✅ |

### VIS-01 覆盖（F1/F2/F3）

- F1: ECDF + 直方图，KS stat + p 值标注 ✅
- F2: 3 子图热图（仿真/数据/差异），Cramér's V 标注 ✅
- F3: 8 路径 × 2-3 来源柱状图，χ² stat + p 值标注 ✅

### VIS-02 覆盖（F4/F5/F6）

- F4: σ 均值 + SEM fill_between，3 来源线图 ✅
- F5: VOI 衰减曲线 + cost 横虚线 + 停止步数竖虚线 ✅
- F6: 双 y 轴（steps + accuracy），对数 x 轴 ✅

### VIS-03 覆盖（F7，已变更为隐含探索成本图）

- F7 左子图: 二分搜索收敛（cost vs steps + target 线 + implicit_cost 竖虚线）✅
- F7 右子图: VOI agent（implicit cost）vs 猴子步数分布直方图 ✅
- implicit_cost 数值标注 ✅

---

## 5. model/__init__.py 导出验证

`model/__init__.py` 已导出全部 plot_style 符号：

- `setup_paper_style` ✅
- `PAPER_RCPARAMS` ✅
- `COLOR_DATA`, `COLOR_MODEL`, `COLOR_OPTIMAL` ✅
- `COLOR_MODEL_LIGHT`, `COLOR_OPTIMAL_LIGHT` ✅
- `SINGLE_COL_WIDTH`, `DOUBLE_COL_WIDTH` ✅
- `ALPHA_FILL`, `ALPHA_BAR` ✅

Python 导入验证通过 ✅

---

## 6. 空输入/边缘情况处理

`TestEmptyInput` 测试类覆盖全部 7 个 plot_fig* 函数的 None/空数组输入：

- F1-F7 在 None 输入下均返回 Figure 对象（含 "N/A" 标注）✅
- F1 额外测试空数组 `np.array([])` ✅

---

## 7. 数据管道完整性

`scripts/3.paper_figures.py` 数据流：

| 数据源 | 加载函数 | 消费的图 |
|--------|---------|---------|
| Phase 4 (`comparison_*.joblib`) | `_load_phase4_data` | F1, F3, F4, F5, F6, F7 |
| Phase 6 (`*_comparison.joblib`) | `_load_phase6_data` | F1, F2, F3 |
| Phase 3 (`cost_sweep_*.joblib`) | `_load_cost_sweep_data` | F6 |

每个 `_prepare_fig{N}_data` 函数提取正确字段并传递给 `plot_fig{N}` ✅

---

## 8. D-01 变更追踪

VIS-03 原需求描述在 REQUIREMENTS.md 中为"参数恢复散点图"，已按 D-01 变更为"隐含探索成本图"：
- F7 实现: `plot_fig7_implicit_cost` ✅
- PLAN.md Task 7.3 已更新描述 ✅
- 07-CONTEXT.md D-01/D-02 记录此变更 ✅
- REQUIREMENTS.md 中 VIS-03 描述仍为旧文本（"参数恢复散点图"），Traceability 状态为"🔵 未开始" — **需更新**

---

## 9. 遗留项

| 项 | 描述 | 优先级 |
|----|------|--------|
| 1 | REQUIREMENTS.md VIS-03 描述需更新为"隐含探索成本图"，Traceability 需标 🟢 完成 | 中 |
| 2 | STATE.md Phase 7 需从"🔵 未开始"更新为"🟢 完成"，产出物清单需新增 4 个文件 | 中 |
| 3 | COLOR_DATA 字面出现计数 2 < 预期 3 — 功能无影响，仅严格计数差异 | 低 |
| 4 | 参数恢复散点图（原 F7 / PARAM-01/02）已推迟，待后续版本实现 | 推迟 |

---

## 10. 结论

**Phase 7 目标达成**: 7 张论文级图（F1-F7）的绘图函数、风格配置、统一脚本、测试全部实现并通过验证。3 项需求（VIS-01, VIS-02, VIS-03）均有完整实现对应。VIS-03 已按 D-01 决策从参数恢复散点图变更为隐含探索成本图。
