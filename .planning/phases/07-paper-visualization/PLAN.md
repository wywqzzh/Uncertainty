---
wave: 7
depends_on:
  - phase-04-optimal-vs-monkey-comparison
  - phase-06-behavior-comparison-param-recovery
files_modified:
  - model/plot_style.py
  - model/plotting.py
  - scripts/3.paper_figures.py
  - tests/test_plot_style.py
  - tests/test_plotting.py
autonomous: true
requirements:
  - VIS-01
  - VIS-02
  - VIS-03
---

# Phase 7: 论文级可视化 — 执行计划

## 目标

生成 7 张论文级可视化图（F1-F7），达到 Nature/Science 可投稿质量。
交付统一绘图风格 `model/plot_style.py`、绘图辅助函数 `model/plotting.py`、
统一绘图脚本 `scripts/3.paper_figures.py`。

## must_haves

- [ ] 7 张图（F1-F7）全部输出为 PDF + PNG（DPI 300），文件名符合 `fig{N}_{descriptive}.pdf`
- [ ] 统一 rcParams 在 `model/plot_style.py` 中定义（D-03: Helvetica/Arial, 8-10pt, 240pt/480pt 宽）
- [ ] 颜色方案一致: data=#000000, model=#0072B2, optimal=#D55E00（D-03）
- [ ] `scripts/3.paper_figures.py` 通过 `--results-dir` 统一加载 Phase 4/5/6 输出（D-04）
- [ ] 所有图含完整轴标签、图例、统计标注
- [ ] 测试覆盖 `model/plot_style.py` 和 `model/plotting.py` 的公开函数

---

## Task 7.1: 创建统一绘图风格模块 `model/plot_style.py`

<read_first>
- model/constants.py — 了解现有常量定义模式
- 07-CONTEXT.md D-03 — 风格规范
</read_first>

<actions>
1. 创建 `model/plot_style.py`，定义:
   - `PAPER_RCPARAMS: dict` — matplotlib rcParams 字典，包含:
     - font.family: sans-serif, font.sans-serif: ['Helvetica', 'Arial']
     - font.size: 8, axes.labelsize: 9, axes.titlesize: 10
     - xtick.labelsize: 7, ytick.labelsize: 7, legend.fontsize: 7
     - lines.linewidth: 1.0, axes.linewidth: 0.5
     - figure.dpi: 300, savefig.dpi: 300, savefig.format: pdf
     - pdf.fonttype: 42 (TrueType 嵌入), ps.fonttype: 42
   - `SINGLE_COL_WIDTH: float = 240/72` (3.33in)
   - `DOUBLE_COL_WIDTH: float = 480/72` (6.67in)
   - 颜色常量: `COLOR_DATA = "#000000"`, `COLOR_MODEL = "#0072B2"`, `COLOR_OPTIMAL = "#D55E00"`
   - 辅助色: `COLOR_MODEL_LIGHT = "#56B4E9"`, `COLOR_OPTIMAL_LIGHT = "#E69F00"`
   - `ALPHA_FILL = 0.2` (SEM 带), `ALPHA_BAR = 0.8`
   - `setup_paper_style()` 函数: 调用 `plt.rcParams.update(PAPER_RCPARAMS)`
2. 在 `model/__init__.py` 中导出 `setup_paper_style`, 颜色常量和尺寸常量
</actions>

<acceptance_criteria>
- `grep -c "PAPER_RCPARAMS" model/plot_style.py` → ≥ 1
- `grep -c "setup_paper_style" model/plot_style.py` → ≥ 1
- `grep -c "COLOR_DATA" model/plot_style.py` → ≥ 1
- `grep -c "SINGLE_COL_WIDTH" model/plot_style.py` → ≥ 1
- `grep -c "pdf.fonttype.*42" model/plot_style.py` → ≥ 1
- `python -c "from model.plot_style import setup_paper_style, COLOR_DATA, COLOR_MODEL, COLOR_OPTIMAL; print('OK')"` 无报错
</acceptance_criteria>

---

## Task 7.2: 创建绘图辅助函数模块 `model/plotting.py`

<read_first>
- model/plot_style.py — 刚创建的风格常量和函数
- model/distribution.py — compare_exploration_length 返回 ecdf_x/sim_ecdf/data_ecdf
- model/comparison.py — compute_uncertainty_trajectories 返回 voi_mean/voi_sem 等
- model/geometry.py — LEGAL_PATHS
- 07-CONTEXT.md D-07 — 图表清单和数据格式
</read_first>

<actions>
1. 创建 `model/plotting.py`，实现 7 个 `plot_fig{N}` 函数，每个返回 `matplotlib.figure.Figure`:

   - `plot_fig1_exploration_length(ecdf_x, sim_ecdf, data_ecdf, voi_ecdf=None, ks_stat=None, ks_pvalue=None) -> Figure`
     - 双栏宽(480pt)，左子图: 步数直方图(data+model+optimal 3 组堆叠/kde)，右子图: ECDF 对比
     - 轴: 左 "Count"/"Exploration Steps"，右 "Cumulative Probability"/"Exploration Steps"
     - 颜色: data=黑实线, model=蓝实线, optimal=红虚线
     - 标注 KS stat + p 值

   - `plot_fig2_fixation_heatmap(sim_freq_matrix, data_freq_matrix, max_steps, cramers_v=None) -> Figure`
     - 双栏宽，3 个子图横排: 仿真/model / 差异热图
     - 14×max_steps 矩阵，轴: "Node (1-14)" / "Step"
     - 差异热图使用 diverging colormap (RdBu_r)

   - `plot_fig3_path_choice_bars(sim_path_freq, data_path_freq, voi_path_freq=None, chi2_stat=None, chi2_pvalue=None) -> Figure`
     - 单栏宽(240pt)，8 路径分3组(data/model/optimal)并排柱状图
     - 轴: "Selection Frequency" / "Path"
     - 标注 χ² stat + p 值

   - `plot_fig4_sigma_trajectory(voi_mean, voi_sem, monkey_mean, monkey_sem, data_mean=None, data_sem=None) -> Figure`
     - 单栏宽，线图 + fill_between SEM 带
     - 轴: "Mean σ (14 nodes)" / "Exploration Step"
     - 颜色: optimal=红, model=蓝, data=黑
     - SEM 带用 ALPHA_FILL 半透明

   - `plot_fig5_voi_decay(voi_seq_mean=None, monkey_voi_mean=None) -> Figure`
     - 单栏宽，每步 max VOI 衰减曲线
     - optimal=红线, monkey=蓝线
     - 竖虚线标注最优停止点(VOI = cost)
     - 横虚线标注 cost_per_fixation 水平

   - `plot_fig6_cost_efficiency(costs, avg_steps_list, path_accuracy_list, implicit_cost=None, monkey_avg_steps=None) -> Figure`
     - 双栏宽，双 y 轴: 左: avg_steps vs cost, 右: accuracy vs cost
     - 标注 implicit_cost 位置(竖虚线)和猴子步数(横虚线)
     - 置信带用 ALPHA_FILL

   - `plot_fig7_implicit_cost(implicit_cost, cost_history, steps_history, avg_steps_target, voi_steps_dist=None, monkey_steps_dist=None) -> Figure`
     - 双栏宽，左子图: 二分搜索收敛过程(cost vs steps, 标注目标线)
     - 右子图: VOI agent(implicit cost) vs 猴子步数分布直方图
     - 标注 implicit_cost 数值

2. 每个函数:
   - 入口调用 `setup_paper_style()`
   - 参数均有类型标注
   - 返回 `Figure` 对象（不 savefig，由脚本层控制保存）
   - 处理 None/空数组输入（返回空图或标注 "N/A"）

3. 辅助函数:
   - `_apply_axis_style(ax, xlabel, ylabel)` — 统一轴样式
   - `_add_stat_annotation(ax, text, x=0.65, y=0.15)` — 统计标注框
</actions>

<acceptance_criteria>
- `grep -c "def plot_fig" model/plotting.py` → 7
- `grep -c "-> Figure" model/plotting.py` → ≥ 7
- `grep -c "setup_paper_style" model/plotting.py` → ≥ 1
- `grep -c "COLOR_DATA" model/plotting.py` → ≥ 3
- `grep -c "COLOR_MODEL" model/plotting.py` → ≥ 3
- `grep -c "COLOR_OPTIMAL" model/plotting.py` → ≥ 3
- `python -c "from model.plotting import plot_fig1_exploration_length, plot_fig4_sigma_trajectory, plot_fig7_implicit_cost; print('OK')"` 无报错
</acceptance_criteria>

---

## Task 7.3: 创建统一绘图脚本 `scripts/3.paper_figures.py`

<read_first>
- scripts/3.compare_agent.py — Phase 4 输出 joblib 格式
- scripts/3.behavior_comparison.py — Phase 6 输出 joblib 格式
- scripts/3.cost_sweep.py — Phase 3 cost sweep 输出格式
- model/plotting.py — 刚创建的 plot_fig* 函数
- model/plot_style.py — 风格设置
- 07-CONTEXT.md D-04/D-05/D-06 — 数据加载接口
</read_first>

<actions>
1. 创建 `scripts/3.paper_figures.py`，主流程:

   **CLI 参数（D-04/D-05）:**
   - `--results-dir`: 统一数据目录，自动扫描 Phase 4/5/6 的 joblib 文件
   - `--fit-path`: 拟合结果路径（获取参数和 model_spec）
   - `--data-path`: 真实数据路径
   - `--comparison-path`: Phase 4 对比结果 joblib（如不指定则从 --results-dir 搜索 `comparison_*.joblib`）
   - `--behavior-path`: Phase 6 行为对比结果 joblib（如不指定则从 --results-dir 搜索 `*_comparison.joblib`）
   - `--cost-sweep-path`: Phase 3 cost sweep 结果 joblib（如不指定则从 --results-dir 搜索 `cost_sweep_*.joblib`）
   - `--output-dir`: 图表输出目录，默认 `outputs/paper_figures`
   - `--figs`: 指定要生成的图号列表，默认 `1,2,3,4,5,6,7`
   - `--format`: 输出格式 `pdf`/`png`/`both`，默认 `both`

   **数据加载逻辑（D-06 自动识别）:**
   - `_scan_results_dir(results_dir)`: 扫描目录，返回 {phase, path} 映射
     - 按 glob 模式匹配: `comparison_*` → Phase 4, `*_comparison.joblib` → Phase 6, `cost_sweep_*` → Phase 3
   - `_load_phase4_data(path)`: 加载 compare_agent 输出的 joblib，提取:
     - `uncertainty_trajectories` → F4 数据
     - `efficiency_metrics` → F5 数据
     - `raw_results.voi_results` → F4/F5/F7 数据
     - `raw_results.monkey_results` → F4/F5 数据
     - `metadata.implicit_cost_result` → F6/F7 数据
     - `bias_decomposition` → F5 补充
   - `_load_phase6_data(path)`: 加载 behavior_comparison 输出的 joblib，提取:
     - `exploration` → F1 数据 (ecdf_x, sim_ecdf, data_ecdf, ks_stat, ks_pvalue)
     - `fixation` → F2 数据 (sim_freq_matrix, data_freq_matrix, cramers_v)
     - `path_choice` → F3 数据 (sim_path_freq, data_path_freq, chi2_stat, chi2_pvalue)
   - `_load_cost_sweep_data(path)`: 加载 cost_sweep 输出的 joblib，提取:
     - `costs` + `results_by_cost` → F6 数据

   **图表生成流程:**
   ```
   for fig_num in args.figs:
       data = _prepare_fig_data(fig_num, phase4, phase6, cost_sweep)
       fig = plot_fig{N}(**data)
       _save_figure(fig, fig_num, output_dir, args.format)
   ```

   **保存函数:**
   - `_save_figure(fig, fig_num, output_dir, fmt)` — 保存为:
     - `fig{N}_{descriptive}.pdf` 和/或 `fig{N}_{descriptive}.png`
     - DPI=300, bbox_inches='tight'

2. VOI agent ECDF 补丁:
   - F1 需要 VOI agent 的探索步数 ECDF，从 Phase 4 的 `raw_results.voi_results` 中提取 `len(fixation_seq)` 计算步数分布
   - F1 `voi_ecdf` 在脚本内从 Phase 4 数据动态计算

3. F5 VOI 衰减数据准备:
   - 从 Phase 4 的 `raw_results.voi_results` 中提取 `voi_seq`（每步的 VOI 值序列）
   - 计算每步 max VOI 的均值 ± SEM

4. F6 数据准备:
   - 从 cost_sweep 的 `results_by_cost` 提取每个 cost 值下的 avg_steps 和 path_accuracy

5. F7 数据准备:
   - 从 Phase 4 的 `metadata.implicit_cost_result` 提取 cost_history 和 steps_history
   - 从 Phase 4 的 `raw_results` 提取步数分布数据

6. 错误处理:
   - 数据不完整时，对应图跳过并打印警告而非崩溃
   - 输出完 prints 汇总: 成功生成几张图，路径列表
</actions>

<acceptance_criteria>
- `grep -c "def main" scripts/3.paper_figures.py` → ≥ 1
- `grep -c "results.dir" scripts/3.paper_figures.py` → ≥ 2
- `grep -c "plot_fig" scripts/3.paper_figures.py` → ≥ 7
- `grep -c "_save_figure" scripts/3.paper_figures.py` → ≥ 2
- `grep -c "DPI.*300" scripts/3.paper_figures.py` → ≥ 1
- `python -c "import scripts.3.paper_figures" 2>/dev/null || python scripts/3.paper_figures.py --help 2>/dev/null | grep -c results-dir` → ≥ 1
</acceptance_criteria>

---

## Task 7.4: 创建 `model/plot_style.py` 和 `model/plotting.py` 的单元测试

<read_first>
- model/plot_style.py — 刚创建的风格模块
- model/plotting.py — 刚创建的绘图函数
- tests/test_model.py — 了解现有测试模式
</read_first>

<actions>
1. 创建 `tests/test_plot_style.py`:
   - `TestPaperRcParams`: 验证 PAPER_RCPARAMS 包含必需键(font.family, font.size, pdf.fonttype, savefig.dpi)
   - `TestColorConstants`: 验证 COLOR_DATA/MODEL/OPTIMAL 为合法 hex 颜色字符串
   - `TestDimensionConstants`: 验证 SINGLE_COL_WIDTH > 0, DOUBLE_COL_WIDTH > SINGLE_COL_WIDTH
   - `TestSetupPaperStyle`: 调用 setup_paper_style()，验证 rcParams 被正确更新
   - 每个测试方法 1-3 个断言

2. 创建 `tests/test_plotting.py`:
   - `TestPlotFig1`: 构造最小合法数据调用 plot_fig1_exploration_length，验证返回 Figure, 含 2 axes
   - `TestPlotFig2`: 构造 14×20 频率矩阵调用 plot_fig2_fixation_heatmap，验证返回 Figure
   - `TestPlotFig3`: 构造 dict 路径频率调用 plot_fig3_path_choice_bars，验证返回 Figure
   - `TestPlotFig4`: 构造 ndarray 均值/SEM 调用 plot_fig4_sigma_trajectory，验证 lines + fill_between
   - `TestPlotFig5`: 构造 VOI 序列调用 plot_fig5_voi_decay，验证返回 Figure
   - `TestPlotFig6`: 构造 cost/steps/accuracy 数据调用 plot_fig6_cost_efficiency，验证返回 Figure
   - `TestPlotFig7`: 构造二分搜索历史数据调用 plot_fig7_implicit_cost，验证返回 Figure
   - `TestEmptyInput`: 验证所有 plot_fig* 在空/None 输入下不 crash
   - 使用 matplotlib agg 后端，不弹窗
   - 每个测试清理 plt.close('all')
</actions>

<acceptance_criteria>
- `grep -c "class Test" tests/test_plot_style.py` → ≥ 1
- `grep -c "class Test" tests/test_plotting.py` → ≥ 1
- `grep -c "plot_fig" tests/test_plotting.py` → ≥ 7
- `python -m unittest tests.test_plot_style tests.test_plotting 2>&1 | grep -c OK` → ≥ 1 (或 0 失败)
</acceptance_criteria>

---

## 验证标准

### 功能验证
1. `python scripts/3.paper_figures.py --results-dir outputs/ --fit-path <path> --data-path <path>` 完整运行，生成 7 张 PDF + 7 张 PNG
2. 所有 PDF 可用 `pdfinfo` 检查页面尺寸符合 240pt/480pt 宽度
3. 所有 PNG DPI=300 可用 `identify` 或 `file` 命令确认

### 风格验证
4. 字体为 Helvetica/Arial 嵌入（pdf.fonttype=42 → 检查 PDF 的 /Subtype /TrueType）
5. 颜色方案: data=黑, model=蓝(#0072B2), optimal=红(#D55E00)
6. SEM 带使用半透明填充（alpha=0.2）

### 测试验证
7. `python -m unittest tests.test_plot_style tests.test_plotting` 全部通过
8. 覆盖: rcParams 键完整性、颜色格式、维度合理性、所有 7 个 plot_fig* 函数空/正常输入

### 数据完整性
9. 每张图的数据可追溯到 Phase 4/6/3 的 joblib 文件
10. 数据缺失时跳过对应图并打印警告，不崩溃

## 依赖关系

```
7.1 (plot_style) ← 7.2 (plotting 依赖 plot_style)
7.2 (plotting)  ← 7.3 (脚本依赖 plotting)
7.4 (tests)     ← 7.1 + 7.2 (测试两个模块)
```

Wave 映射:
- Wave A: 7.1 (无依赖)
- Wave B: 7.2 (依赖 7.1)
- Wave C: 7.3 + 7.4 (依赖 7.1 + 7.2)
