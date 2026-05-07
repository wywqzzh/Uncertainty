# Uncertainty — 项目路线图

> 基于 REQUIREMENTS.md 中 23 项需求与 RESEARCH/SUMMARY.md 研究结论，按 v1（最优 Agent）与 v2（仿真验证管道）两个里程碑组织 7 个阶段。

---

## 阶段总览

| 阶段 | 名称 | 里程碑 | 核心交付物 | 依赖阶段 |
|------|------|--------|-----------|----------|
| P1 | VOI 闭式计算 | v1 | `model/voi.py` + 测试 | 无 | ✓ 完成 2026-05-07 |
| P2 | 最优 Agent 策略与仿真 | v1 | `model/optimal.py` + 测试 | P1 | ✓ 完成 2026-05-07 |
| P3 | 非短视 VOI 与成本参数化 | v1 | 扩展 voi.py + 成本扫描脚本 | P2 | ✓ 完成 2026-05-07 |
| P4 | 最优 vs 猴子对比分析 | v1 | 对比分析脚本 + 效率差距指标 | P3 | ✓ 完成 2026-05-07 |
| P5 | 猴子模型仿真验证 | v2 | 批量仿真脚本 + 多 seed 稳定性 | P2 | ✓ 完成 2026-05-07 |
| P6 | 行为分布对比与参数恢复 | v2 | 统计检验 + 参数恢复实验 | P5 | ✓ 完成 2026-05-07 |
| P7 | 论文级可视化 | v2 | 7 张论文图 (F1-F7) | P4, P6 | ✓ 完成 2026-05-07 |

---

## Phase 1: VOI 闭式计算

**目标**：实现 myopic VOI（1-step 期望信息增益）的闭式解析解，作为最优 agent 的探索决策核心。

**覆盖需求**：VOI-01

**关键约束**：
- VOI 在原始 σ 空间计算，避免 stepwise_zscore 循环依赖（研究 #4.3）
- 必须包含辐射增益——注视节点 j 对所有 14 个节点的信息增益之和（研究 #4.1）
- 全程 log 空间计算，防范高 α_obs 数值灾难（研究 #4.2）
- 通过 `get_update_params(stage="explore")` 获取参数，确保 update_mode 正确（研究 #4.4）

### Plan 1.1: 实现 `model/voi.py` 核心函数

- `single_node_voi(j, mu, sigma, dist_matrix, sigma_min, alpha_obs) -> float`
  - 节点 j 的 EIG = 0.5 × Σ_i log(1 + σ²_obs,i(j) / σ²_i)
  - 先算 σ²_obs,i(j) = σ_min² × exp(α × d²(j, i))，再计算 Σ_i 的信息增益
  - σ_obs/σ_prior > 1e6 时早期跳过（IG ≈ 0）
- `all_node_voi(mu, sigma, dist_matrix, sigma_min, alpha_obs) -> np.ndarray`
  - 批量计算 14 个节点的 VOI
- `voi_argmax(mu, sigma, dist_matrix, sigma_min, alpha_obs) -> int`
  - 返回 VOI 最大的节点索引（1-based，与注视序列一致）

**成功标准**：
1. 单节点 VOI 与高斯-厄米特数值积分误差 < 1e-10（n_quad=20）
2. VOI(j) 随 j 到注视中心距离单调递减（已注视节点 VOI ≈ 0）
3. 高 α_obs（=0.5）下无 NaN/Inf，σ_obs 极端时优雅跳过返回 0.0
4. `all_node_voi` 输出形状 = (14,)，所有值 ≥ 0

### Plan 1.2: 数值稳定性与边界条件处理

- 精度更新公式用 logsumexp 技巧：`-log(1/σ_old² + 1/σ_obs²)`
- σ_i 极小时（< 1e-12）的 log 比值裁剪
- σ_obs² 溢出保护：exp(α × d²) 裁剪到 EXP_CLIP
- 输入校验：mu/sigma 形状、dist_matrix 维度、参数范围

**成功标准**：
1. σ_prior = 1e-10, σ_min = 1e-8, α_obs = 0.5 组合下无数值异常
2. σ_prior = 1e6（极高不确定性）下 VOI 计算有效且为正
3. 全零 mu + 全等 sigma 输入下，VOI 仅由距离决定
4. dist_matrix 含零对角线时，自身距离节点的 VOI 最大

### Plan 1.3: 单元测试 `tests/test_voi.py`

- `TestMyopicVOI`：闭式解 vs 数值积分、距离单调性、边界条件
- `TestAllNodeVOI`：形状校验、非负性、argmax 一致性
- `TestVoiNumerics`：极端参数、溢出/underflow 保护
- `TestVoiUpdateModes`：single/init_sigma/separate 三模式参数传递正确性

**成功标准**：
1. 闭式解 vs 20 点高斯-厄米特积分最大相对误差 < 1e-8
2. 3 种 update_mode 各至少 1 个测试通过
3. 所有测试 `python -m unittest tests.test_voi` 绿色通行
4. 测试覆盖 voi.py 全部 3 个公开函数

---

## Phase 2: 最优 Agent 策略与仿真

**目标**：实现完整的 VOI agent 仿真循环——从初始化到注视选择、停止、路径选择的全链路。

**覆盖需求**：STOP-01, STOP-02, CHOICE-01, CHOICE-02, SIM-01, SIM-02, SIM-03

**关键约束**：
- 命名为 `voi_agent` 而非 `optimal`（研究 #4.6），文件名 `optimal.py` 保留
- 从 `init_belief()` 出发，与猴子共享初始化（研究 #4.5）
- 两种停止策略可切换：VOI 阈值 + D_t 阈值
- 贝叶斯更新必须调用 `core.bayesian_update`，不重复实现（SIM-03）

### Plan 2.1: 停止与选择策略

- `voi_stop_check(max_voi: float, cost_per_fixation: float) -> bool`
  - max_j ΔH_j < cost_per_fixation → 停止
- `dt_stop_check(D_t: float, dt_threshold: float) -> bool`
  - D_t > dt_threshold → 停止
- `voi_choose_path(mu: np.ndarray, sigma: np.ndarray, geom: dict) -> int`
  - 确定性 argmax：选择 μ_p 最大的路径（1-based）
- `voi_path_probs(mu: np.ndarray, sigma: np.ndarray, geom: dict, beta_choice: float = 1.0) -> np.ndarray`
  - 可选：输出 8 条路径的 softmax 概率（CHOICE-02），用于对比分析

**成功标准**：
1. `voi_stop_check(max_voi=0.01, cost=0.05)` 返回 True；`cost=0.001` 返回 False
2. `dt_stop_check(D_t=0.95, threshold=0.9)` 返回 True；`threshold=0.99` 返回 False
3. `voi_choose_path` 对已知 reward 配置选择数学上最大 μ 的路径
4. `voi_path_probs` 输出和为 1.0，argmax 与 `voi_choose_path` 一致

### Plan 2.2: 单试次与批量仿真

- `simulate_voi_trial(node_rewards, geom, model_spec, sigma_min, alpha_obs, sigma_prior, cost_per_fixation, stop_mode, dt_threshold, max_steps) -> dict`
  - 完整循环：init_belief → 循环（all_node_voi → argmax 注视 → bayesian_update → 停止检查）→ 选择路径
  - 返回：fixation_seq, chosen_path, belief_traj, D_t_seq, voi_seq
- `simulate_voi_batch(trial_configs, ..., n_repeats, seed) -> list[dict]`
  - 批量仿真：多 reward 配置 × 多次重复
  - seed 管理保证可重复性

**成功标准**：
1. 单试次输出包含 `fixation_seq`、`chosen_path`、`mu_traj`、`sigma_traj`、`D_t_seq`、`voi_seq` 全部字段
2. 仿真结束条件：either VOI 停止 or D_t 停止 or max_steps 强制停止，三选一
3. belief 轨迹与猴子模型 `run_trial_forward_raw` 在相同注视序列下完全一致（SIM-03 验证）
4. 批量仿真 n_repeats=100 在 < 5 秒内完成
5. `cost_per_fixation=0.0` 时不提前停止（纯信息驱动）；`cost_per_fixation=1e6` 时仅探索 1 步

### Plan 2.3: 共享核心验证

- 交叉验证：用猴子模型相同参数生成注视序列，用 `run_trial_forward_raw` 和 `simulate_voi_trial` 分别计算 belief 轨迹 → 逐元素差 < 1e-12
- 验证 `obs_noise_sq` 与 `bayesian_update` 在 voi.py/optimal.py 中被调用且无重实现
- `__init__.py` 添加 voi/optimal 模块导出

**成功标准**：
1. 10 个随机 reward 配置下，两种路径的 belief 轨迹最大差 < 1e-12
2. `from model import single_node_voi, simulate_voi_trial` 成功
3. voi.py 中无 `obs_noise_sq` 或 `bayesian_update` 的重实现，全部调用 `from .core import ...`

### Plan 2.4: 单元测试 `tests/test_optimal.py`

- `TestVoiStopCheck`：边界值、cost=0、cost→∞
- `TestDtStopCheck`：阈值边界
- `TestVoiChoosePath`：已知 reward、平局打破
- `TestSimulateVoiTrial`：完整循环、强制停止、belief 一致性
- `TestSimulateVoiBatch`：批量输出、seed 可重复性

**成功标准**：
1. 全部 5 个测试类绿色通行
2. 覆盖 `stop_mode="voi"` 和 `stop_mode="dt"` 两种模式
3. seed=42 两次运行产出完全一致的 fixation_seq 和 chosen_path

---

## Phase 3: 非短视 VOI 与成本参数化

**目标**：实现 2-step 前瞻 VOI 作为 myopic 偏差的上界参考，以及 cost_per_fixation 参数扫描框架。

**覆盖需求**：VOI-02, VOI-03

**关键约束**：
- 非短视 VOI 为可选增强，代码复杂度 > myopic 但仅用于对比（研究 #2 Differentiators）
- 2-step 前瞻在 14 节点搜索空间下复杂度 O(14²) ≈ 196 个分支，可接受
- cost 扫描输出用于论文"效率-准确率权衡曲线"

### Plan 3.1: 非短视 VOI（2-step 前瞻）

- `two_step_voi(mu, sigma, dist_matrix, sigma_min, alpha_obs) -> np.ndarray`
  - 对每个候选第一步注视 j，枚举所有第二步注视 k，计算 E[ΔH_j + ΔH_k|j]
  - 由于 σ_new 不依赖观测值（共轭性质），第二步 VOI 可解析计算
  - 返回 14 个第一步的 2-step 累积 EIG
- `voi_depth_argmax(mu, sigma, dist_matrix, sigma_min, alpha_obs, depth=1) -> int`
  - depth=1 走 myopic，depth=2 走 2-step

**成功标准**：
1. 2-step VOI 值 ≥ 对应 1-step VOI 值（信息量只增不减）
2. 2-step 最优节点可以与 1-step 不同（存在 myopic 偏差）
3. 14 节点 2-step 计算耗时 < 100ms
4. depth=1 退化为 myopic 行为，结果与 `all_node_voi` + argmax 完全一致

### Plan 3.2: 成本参数扫描框架

- `cost_sweep_configs() -> list[float]`：生成 cost 值列表（0.0, 0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, ∞）
- `scripts/3.cost_sweep.py`：对多种 cost 值批量运行 `simulate_voi_batch`
- 输出每个 cost 值下：平均探索步数、路径正确率、最终 D_t 均值、剩余 VOI
- 支持多 model_spec 变体

**成功标准**：
1. cost=0.0 时探索步数最多（信息耗尽才停止）
2. cost→∞ 时探索步数 = 1（初始化后立即停止）
3. 探索步数随 cost 单调递减
4. 9 个 cost 值 × 100 试次 × 1 配置在 < 30 秒内完成

### Plan 3.3: 扫描结果集成测试

- 端到端验证：cost 扫描 → 输出 → 指标一致性
- 2-step vs 1-step 偏差量化：至少在 1 个配置下检测到差异
- 输出文件格式：`.joblib` 字典，包含 cost × 指标矩阵

**成功标准**：
1. `python scripts/3.cost_sweep.py` 完整运行无报错
2. 输出 joblib 包含全部 9 个 cost 值的结果
3. myopic 偏差指标（2-step - 1-step VOI 差值）至少 1 个 > 0

---

## Phase 4: 最优 vs 猴子对比分析

**目标**：量化 VOI agent 与猴子模型的行为差距，产出论文核心对比数据。

**覆盖需求**：COMP-01, COMP-02, COMP-03

**关键约束**：
- 对比条件必须公平：共享 σ_min/α_obs/σ_prior、共享 init_belief（研究 #4.5）
- 选用与猴子平均探索步数匹配的 cost_per_fixation 作为主对比点
- global_scaling 模式需单独处理（研究 #4.8）

### Plan 4.1: Uncertainty 轨迹上下界（COMP-01）

- `scripts/3.compare_uncertainty.py`：运行 VOI agent + 猴子模型仿真 → 收集 σ 轨迹
- 计算每步 14 节点的平均 σ（均值 ± SEM）：最优上界 vs 猴子实际 vs 真实数据
- 输出：轨迹数据 `.joblib` + 中间图 `.png`

**成功标准**：
1. VOI agent 的 σ 轨迹始终 ≤ 猴子模型的 σ 轨迹（每步平均）
2. 输出形状 = (max_steps, 3) × (mean, sem)，分别对应最优/猴子/数据
3. 最优 agent 在等步数条件下 σ 更低（信息获取效率更高）
4. 轨迹数据可被后续 VIS-02 消费

### Plan 4.2: 效率差距量化（COMP-02）

- 对比 VOI agent 的最少探索步数 vs 猴子实际步数
- 指标：平均步数差、步数分布 KS 距离、等步数下的信息增益差
- "隐含探索成本"反推：找到 cost_per_fixation 使 VOI agent 平均步数 ≈ 猴子步数
- 分离偏置贡献：无偏置猴子 vs 最优 agent → 偏置成本 vs 策略成本

**成功标准**：
1. 输出 "隐含探索成本" 数值（cost 值）
2. 效率差距指标（步数差、信息增益差）全部可量化
3. KS 检验 p 值报告，标记显著性
4. 偏置贡献分解：偏置 + softmax 策略 vs 纯策略差异

### Plan 4.3: 路径正确率对比（COMP-03）

- VOI agent 路径正确率（选到真实最大奖励路径的比例）
- 猴子路径正确率（从数据中统计）
- 猴子模型模拟路径正确率
- 按 cost_per_fixation 生成正确率曲线

**成功标准**：
1. VOI agent 正确率 ≥ 猴子正确率（cost 合理时）
2. 输出正确率 × cost 的完整曲线数据
3. 三种来源（最优/猴子模拟/真实数据）的正确率均有数值
4. 正确率差异的 95% CI 计算

---

## Phase 5: 猴子模型仿真验证

**目标**：基于已拟合的猴子模型参数，批量生成合成行为数据，验证模型可重现自身行为统计特征。

**覆盖需求**：VAL-01, VAL-02, VAL-03

**关键约束**：
- 使用现有 `simulate_batch` / `simulate_trial`，不重写仿真核心
- 多 seed 稳定性检验防止单一随机种子误导（研究 #11）
- model_spec 全变体兼容验证

### Plan 5.1: 批量猴子模型仿真脚本（VAL-01, VAL-02）

- `scripts/3.simulate_monkey_batch.py`：读取拟合参数 joblib → 调用 `simulate_batch`
- 支持 `--n-repeats` 控制每个 trial 配置的重复次数（默认 500）
- 支持 `--seeds` 指定 ≥10 个随机种子，每个 seed 独立仿真
- 输出：每 seed 一份 `.joblib`，包含完整仿真 trial 列表

**成功标准**：
1. n_repeats=500 × 单个 subject 仿真在 < 60 秒内完成
2. 10 个 seed 的探索步数均值变异系数 (CV) < 0.05
3. 输出包含 fixation_seq, chosen_path, forced_stop 等字段
4. seed 重复运行结果完全一致

### Plan 5.2: model_spec 全变体兼容验证（VAL-03）

- 对 single/init_sigma/separate × raw/global_scaling/stepwise_zscore × 偏置子集 做笛卡尔积测试
- 每种变体生成 ≥10 个试次，检查输出完整性
- global_scaling 模式需提供 normalization_stats

**成功标准**：
1. 3 × 3 × 4 = 36 种 model_spec 变体全部可运行无报错
2. 每种变体输出的 chosen_path ∈ LEGAL_PATHS
3. global_scaling 模式无 normalization_stats 时报清晰的 ValueError
4. 各变体输出字段格式一致

### Plan 5.3: 破坏性对照（研究 #4.7 仿真循环论证）

- 随机打乱拟合参数（如将 σ_min 设为 0.01 或 100），仿真行为应与数据显著偏离
- 验证模型-数据拟合非 tautology：错误参数 → 错误行为

**成功标准**：
1. 打乱参数的探索步数分布与真实数据 KS 检验 p < 0.05
2. 打乱参数的路径选择分布与真实数据 χ² 检验 p < 0.05
3. 正确参数的上述检验 p > 0.05（不显著偏离）

---

## Phase 6: 行为分布对比与参数恢复

**目标**：统计层面对比猴子模型仿真与真实数据的行为分布，并做参数恢复验证。

**覆盖需求**：DIST-01, DIST-02, DIST-03, PARAM-01, PARAM-02

**关键约束**：
- 预注册分析指标（研究 #4.6 决策 #7），看到数据前确定
- BH-FDR 多重检验校正（研究 #4.6 决策 #9）
- 参数恢复实验需要完整拟合流水线

### Plan 6.1: 行为分布对比（DIST-01, DIST-02, DIST-03）

- `scripts/3.behavior_comparison.py`：读取仿真数据 + 真实数据 → 统计检验
- 探索长度：KS 检验 + Wasserstein 距离 + ECDF 图
- 注视概率：14 × n_steps 注视频率矩阵 → χ² 检验 + 热图
- 路径选择：8 条路径频率 → χ² 检验 + 柱状图
- BH-FDR 校正 p 值

**成功标准**：
1. 三种分布指标全部输出（KS/Wasserstein/χ²）及对应 p 值
2. 正确参数下 KS p > 0.05，χ² p > 0.05（模型-数据无显著差异）
3. 效果量（Cohen's d 或 Cramér's V）报告
4. BH-FDR 校正后 p 值标注

### Plan 6.2: 参数恢复实验（PARAM-01, PARAM-02）

- 用已知参数 θ* 仿真 → 重新拟合 → 得到 θ̂
- 评估：参数偏差 |θ̂ - θ*|、相关系数 r(θ*, θ̂)、95% CI 覆盖率
- 对 σ_min, α_obs, β_v, β_u, β_d 各参数独立评估
- 至少 20 组不同参数配置的恢复实验

**成功标准**：
1. 相关矩阵：所有参数 r > 0.8
2. 偏差 < 各参数搜索范围的 10%
3. 95% CI 覆盖率在 0.85-0.98 范围内
4. 输出包含 (θ*, θ̂, CI) 的完整 CSV

### Plan 6.3: 多 seed 与 robustness 总报告

- 汇总 10+ seed 的行为分布对比结果
- 报告指标随 seed 的变异性
- 生成综合验证报告

**成功标准**：
1. 所有 seed 下模型-数据拟合结论一致（p > 0.05 或 p < 0.05 不翻转）
2. seed 间指标变异性 < 参数估计标准误
3. 输出汇总报告 `.joblib`

---

## Phase 7: 论文级可视化

**目标**：生成论文级别的 5 张核心图 + 参数恢复散点图，达到可直接投稿质量。

**覆盖需求**：VIS-01, VIS-02, VIS-03

**关键约束**：
- 统一绘图风格（matplotlib rcParams 配置）
- 字体 / 颜色 / 尺寸符合论文要求
- 所有图数据来源可追溯（Phase 4 + Phase 6 产出）

### Plan 7.1: 拟合诊断图集（VIS-01）

- F1: 探索长度分布 —— 猴子数据 + 模拟 + VOI agent 直方图/ECDF
- F2: 注视概率分布 —— 14 节点注视频率热图
- F3: 路径选择频率 —— 8 路径三种来源柱状图
- 颜色方案：数据=黑，模型=蓝，最优=红

**成功标准**：
1. 三张图分别输出为 DPI ≥ 300 的 PDF/PNG
2. 图例、轴标签、统计指标标注完整
3. 人类可读的文件命名（如 `fig1_exploration_length.pdf`）

### Plan 7.2: 最优 vs 猴子对比图（VIS-02）

- F4: Uncertainty 轨迹对比 —— 最优/猴子/数据的 σ 均值 ± SEM
- F5: VOI 衰减曲线 —— 最优 vs 猴子每步最大 VOI
- F6: 效率-成本权衡曲线 —— cost_per_fixation sweep 结果

**成功标准**：
1. σ 轨迹图有阴影区（SEM）和清晰的图例
2. VOI 衰减图标注最优停止点（竖虚线）
3. 效率曲线有置信带
4. 所有图尺寸适配单栏/双栏论文排版

### Plan 7.3: 参数恢复散点图（VIS-03）

- F7: 生成参数 vs 恢复参数散点图（6 个子图，每个核心参数一个）
- 对角线 y=x 参考线
- 每点标注 95% CI 误差棒
- 相关系数 + 偏差注释

**成功标准**：
1. 6 个子图各含 y=x 线、r 值、偏差值
2. 误差棒可视化
3. 布局 2×3 或 3×2，符合论文排版
4. 图尺度对参数实际范围合理

---

## 里程碑与需求覆盖矩阵

### v1: 最优 Agent（Phase 1-4）

| 需求 ID | Phase | 核心函数/产出 |
|---------|-------|-------------|
| VOI-01 | P1 | `single_node_voi`, `all_node_voi` |
| VOI-02 | P3 | `two_step_voi` |
| VOI-03 | P3 | `cost_sweep_configs`, `scripts/3.cost_sweep.py` |
| STOP-01 | P2 | `voi_stop_check` |
| STOP-02 | P2 | `dt_stop_check` |
| CHOICE-01 | P2 | `voi_choose_path` |
| CHOICE-02 | P2 | `voi_path_probs` |
| SIM-01 | P2 | `simulate_voi_trial` |
| SIM-02 | P2 | `simulate_voi_batch` |
| SIM-03 | P2 | 共享核心验证测试 |
| COMP-01 | P4 | `scripts/3.compare_uncertainty.py` |
| COMP-02 | P4 | 效率差距指标 + 隐含成本 |
| COMP-03 | P4 | 路径正确率对比 |

### v2: 仿真验证管道（Phase 5-7）

| 需求 ID | Phase | 核心函数/产出 |
|---------|-------|-------------|
| VAL-01 | P5 | `scripts/3.simulate_monkey_batch.py` |
| VAL-02 | P5 | 多 seed 稳定性验证 |
| VAL-03 | P5 | model_spec 笛卡尔积测试 |
| DIST-01 | P6 | KS + Wasserstein + ECDF |
| DIST-02 | P6 | χ² + 热图 |
| DIST-03 | P6 | χ² + 柱状图 |
| PARAM-01 | P6 | 参数恢复实验 |
| PARAM-02 | P6 | 恢复质量指标 |
| VIS-01 | P7 | 诊断图集 (F1-F3) |
| VIS-02 | P7 | 对比图集 (F4-F6) |
| VIS-03 | P7 | 参数恢复图 (F7) |

### 覆盖率验证

- v1 需求 13 项 → P1-P4 全覆盖 ✓
- v2 需求 10 项 → P5-P7 全覆盖 ✓
- Out of Scope 保持不变 ✓
- 总计 23/23 需求有唯一 Phase 归属 ✓

---

## 技术风险与缓解

| 风险 | 影响阶段 | 缓解措施 |
|------|---------|---------|
| stepwise_zscore 循环依赖 | P1 | VOI 在 raw σ 空间计算 |
| 高 α_obs 数值溢出 | P1 | log 空间 + 早期跳过 |
| myopic 偏差不可测 | P3 | 2-step 前瞻量化偏差 |
| global_scaling 语义断裂 | P4/P5 | VOI agent 用 raw/stepwise_zscore |
| 仿真循环 tautology | P5 | 破坏性对照验证 |
| 多重检验膨胀 | P6 | BH-FDR 校正 |

---

*路线图版本: 1.0*
*创建日期: 2026-05-06*
