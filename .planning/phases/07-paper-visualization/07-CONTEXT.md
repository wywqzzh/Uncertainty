# Phase 7: 论文级可视化 - Context

**Gathered:** 2026-05-07
**Status:** Ready for planning

<domain>
## Phase Boundary

生成论文级别的 7 张核心图（F1-F7），达到可直接投稿质量。交付 `scripts/3.paper_figures.py` 统一绘图脚本 + `model/plotting.py` 绘图辅助函数 + 统一风格配置。依赖 Phase 4 + Phase 6 的输出数据。不涉及新的分析或统计计算（只读取已有结果）。

</domain>

<decisions>
## Implementation Decisions

### F7 替代方案
- **D-01:** F7 从"参数恢复散点图"改为"隐含探索成本图"——展示二分搜索找到的 cost 值如何使 VOI agent 步数匹配猴子步数，加上不同 cost 下的步数分布
- **D-02:** VIS-03 (原参数恢复散点图) 需求改为"隐含探索成本可视化"

### 绘图风格规范
- **D-03:** Nature/Science 期刊风格：
  - 字体：Helvetica 或 Arial（无衬线），8-10pt 正文，7pt 轴标签
  - 尺寸：单栏 240pt (3.33in) / 双栏 480pt (6.67in)，高度按需
  - DPI：300，输出 PDF + PNG
  - 颜色方案：数据=黑(#000000)，模型=蓝(#0072B2)，最优=红(#D55E00)
  - 统一 rcParams 配置文件 `model/plot_style.py`
  - 半透明填充用于置信区间/SEM

### 数据来源接口
- **D-04:** 统一使用 `--results-dir` 参数，自动扫描 Phase 4/5/6 输出的 joblib 文件
- **D-05:** 额外接受 `--fit-path`（拟合结果）和 `--data-path`（真实数据）
- **D-06:** 脚本内部根据文件名模式自动识别 Phase 来源（compare_agent → P4, behavior_comparison → P6, simulate_monkey → P5）

### 图表清单
- **D-07:** 7 张图最终清单：
  - F1: 探索长度分布（猴子数据 + 模拟 + VOI agent 直方图/ECDF）
  - F2: 注视概率分布（14 节点注视频率热图）
  - F3: 路径选择频率（8 路径三种来源柱状图）
  - F4: Uncertainty 轨迹对比（最优/猴子/数据的 σ 均值 ± SEM）
  - F5: VOI 衰减曲线（最优 vs 猴子每步最大 VOI）
  - F6: 效率-成本权衡曲线（cost_sweep 结果）
  - F7: 隐含探索成本（二分搜索匹配 + 步数分布）

### Claude's Discretion
- 每张图的具体布局细节（子图数量、轴范围、标注位置）
- 是否单个脚本生成所有图 vs 分离脚本
- PDF 输出的字体嵌入处理

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### 数据来源
- Phase 4 输出：`scripts/3.compare_agent.py` 生成的 joblib（uncertainty 轨迹、效率差距、路径正确率、隐含成本）
- Phase 5 输出：`scripts/3.simulate_monkey_batch.py` 生成的 per-seed joblib + _metrics.joblib
- Phase 6 输出：`scripts/3.behavior_comparison.py` 生成的统计检验结果 joblib

### 代码库参考
- `model/comparison.py` — compute_uncertainty_trajectories, find_implicit_cost, compute_efficiency_metrics, compute_path_accuracy
- `model/distribution.py` — compare_exploration_length, compare_fixation_probability, compare_path_choice
- `model/voi.py` — all_node_voi, cost_sweep_configs
- `model/optimal.py` — simulate_voi_trial, simulate_voi_batch
- `model/simulate.py` — simulate_batch
- `model/geometry.py` — LEGAL_PATHS, LEFT_NODE_IDS, RIGHT_NODE_IDS

### Phase 上文
- `.planning/phases/04-optimal-vs-monkey-comparison/04-CONTEXT.md`
- `.planning/phases/06-behavior-comparison-param-recovery/06-CONTEXT.md`

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `model/comparison.py` — 已有对比计算函数，可直接读取结果不重新计算
- `model/distribution.py` — 已有统计检验函数及结果
- `scripts/3.behavior_comparison.py` — 已输出部分 PNG 热图/柱状图（Phase 6 的中间图可作为参考）
- `scripts/3.cost_sweep.py` — Phase 3 成本扫描结果（F6 数据源）

### Established Patterns
- 统一 CLI 接口：(argparse + sys.path.insert)
- 数据格式：.joblib dict
- 输出路径：--output-dir 参数

</code_context>

<specifics>
## Specific Ideas

- 7 张图覆盖论文的核心可视化需求
- F7 改为隐含探索成本图后，仍回答"猴子的探索行为'等价'于什么信息成本"这一核心研究问题
- 所有图应使用统一风格，便于直接拼入论文

</specifics>

<deferred>
## Deferred Ideas

- 参数恢复散点图（原 F7）→ 可在参数恢复实验完成后单独添加

</deferred>

---

*Phase: 07-paper-visualization*
*Context gathered: 2026-05-07*
