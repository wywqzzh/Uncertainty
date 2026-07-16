# 基于 Value 与 Uncertainty 的猴子探索—选择模型

本仓库实现了一个基于贝叶斯信念更新与主动信息采样的计算模型，用于描述恒河猴（*Macaca mulatta*）在树状结构化决策任务（14 节点、8 条合法路径）中的自由探索行为与路径选择。模型将眼动序列建模为信念引导的主动采样过程，并通过三阶段独立拟合（exploration / stopping / choice）从真实数据中恢复 subject 级参数。

---

## 项目结构

```text
data/
  explorationEyeTrackDemo_merged.csv          # 原始合并数据
  explorationEyeTrackDemo_clean.joblib        # 预处理后的 DataFrame
  simulation/                                 # 仿真数据输出目录

docs/
  model_updated.md                            # 理论模型文档（推荐）
  task.md                                     # 行为任务描述
  procedural_design_updated.md                # 代码实现设计文档

src/uncertainty/
  model/                                      # 贝叶斯更新、descriptive model、fitting、planning、simulation
  data/                                       # trial 级数据加载与校验
  analysis/                                   # 行为/信念指标
  plotting/                                   # 可复用基础绘图函数

scripts/
  data/preprocess_data.py                     # Step 1: CSV → joblib 预处理
  data/process_and_export_data.m              # MATLAB 侧数据导出
  descriptive/fit_subject_stages.py           # Step 2: 单 subject / 网格拟合入口
  descriptive/fit_model_grid.py               # Step 3: 跨数据集模型族网格拟合
  descriptive/plot_diagnostics.py             # 真实数据综合诊断图
  simulation/simulate_model_grid.py           # Step 4a: 仿真数据生成
  simulation/fit_simulation_grid.py           # Step 4b: 仿真数据回拟合
  simulation/plot_diagnostics.py              # 仿真综合诊断图
  optimal_agent/run_optimal_agent.py          # 最优 agent 运行入口
  optimal_agent/plot_diagnostics.py           # 最优 agent 诊断图
  regression/                                 # 黄金基线验证工具

tests/
  test_model.py                               # 模型核心单元测试
  test_fit_script.py                          # 脚本级集成测试

outputs/                                      # 拟合结果输出目录（不入库）
```

---

## 理论摘要

### 任务

被试面对一棵由 14 个节点构成的对称树（边长 l=1.0），每个节点显示 1 种几何图形（共 6 种，奖励 1–6）。通过自由探索阶段眼动扫描各节点，最终按层级选择一条 3 节点路径（8 条合法路径），获得路径上 3 节点奖励之和。

### 核心建模假设

1. **Belief 表征**：模型对每个节点 i 维护独立高斯价值分布 Vᵢ ~ N(μᵢ, σᵢ²)。μᵢ 是价值估计，σᵢ 是内部不确定性（标准差）。
2. **信念初始化**：trial 初始以先验 N(3.5, σ²_prior) 对所有节点做一次中央注视的距离衰减贝叶斯更新。
3. **信念更新**：每次注视后，14 个节点同步进行贝叶斯更新。观测噪声 σ²_obs ∝ σ²_min·exp(α·d²)，使被注视节点更新最强，远处节点更新较弱。
4. **探索策略**：注视概率 = softmax(β_v·μ̃ + β_u·σ̃ − β_d·d̃ + 离散偏置)。特征经 z-score 归一化后进入线性打分，β 解释为"相对权重"。
5. **停止规则**：每步以 sigmoid 概率判断是否停止探索，由领先路径与次优路径的决策确定度 D_t 驱动。
6. **最终选择**：从 8 条路径的末时刻 belief 中按 softmax 选择最终路径。
7. **三阶段独立拟合**：先拟合 exploration，再以 exploration 输出的信念轨迹分别拟合 stopping 和 choice。

### 模型族

通过 `model_spec` 控制四个维度切换：`update_mode`（初始化/探索参数分离程度）、`normalization`（特征归一化方式）、`enabled_biases`（离散偏置开关）、`sigma_prior_mode`（σ_prior 自由/固定）。

---

## 快速开始

```bash
# 1. 创建并激活 conda 环境
conda create -n uncertainty python=3.10 -y
conda activate uncertainty

# 2. 安装依赖
python -m pip install numpy pandas scipy joblib matplotlib numba

# 3. 可选：安装 CMA-ES 优化器
python -m pip install cma
```

---

## 数据流水线

### Step 1 — 数据预处理

将原始 CSV 数据清洗、解析 JSON 列、过滤无效注视，保存为 joblib 格式。

```bash
python scripts/data/preprocess_data.py
```

**输入**：`data/explorationEyeTrackDemo_merged.csv`
**输出**：`data/explorationEyeTrackDemo_clean.joblib`

---

### Step 2 — 单 Subject 分阶段拟合

对单个 subject 拟合 exploration 和 choice 参数（stopping 保留为可单独调用的函数）。

```bash
python scripts/descriptive/fit_subject_stages.py \
    --joblib-paths data/explorationEyeTrackDemo_clean.joblib \
    --output-dir outputs/subject_fit \
    --update-mode separate \
    --normalization stepwise_zscore \
    --biases side,switch,class \
    --optimizer de_lbfgsb \
    --n-global-restarts 10 \
    --global-restart-workers 10 \
    --observation-mode sampled_mean \
    --observation-samples 1 \
    --seed 0 \
    --l 1.0
```

**关键参数**：

| 参数 | 含义 | 默认值 |
|---|---|---|
| `--joblib-paths` | 输入 joblib 文件路径 | 必填 |
| `--output-dir` | 输出根目录 | `outputs/subject_fit` |
| `--update-mode` | 初始化/探索参数分离模式 | `separate` |
| `--normalization` | 特征归一化模式 | `stepwise_zscore` |
| `--biases` | 离散偏置配置 (分号分隔多组) | `side,switch,class` |
| `--optimizer` | 优化策略 | `de_lbfgsb` |
| `--n-restarts` | 仅用于纯 L-BFGS-B 的局部多重启次数 | 3 |
| `--n-global-restarts` | DE / DE+L-BFGS-B 的独立全局搜索次数 | 10 |
| `--global-restart-workers` | 全局重启的并行进程数 | 10 |
| `--observation-mode` | fixation 触发的观测模式 | `expected`（单 subject 脚本）|
| `--observation-samples` | 每个 fixation 的真实观测次数 | 1 |
| `--seed` | 随机种子 | 0 |
| `--l` | 图边长 | 1.0 |
| `--trial-filter` | 试次过滤 `all` / `correct_only` | `all` |
| `--sigma-prior-mode` | σ_prior 是否自由 `learn` / `fixed` / `both` | `learn` |

`fit_model_grid.py` 的主拟合口径默认使用 `sampled_mean` 且每个有效 fixation 只产生一次观测（M=1）。全局多重启先在 exploration 内选择最低 NLL，只用该参数生成一份 belief，然后在同一 belief 上对 choice 独立多重启。

**输出**：

```
outputs/subject_fit/<model_spec_suffix>/
    explorationEyeTrackDemo_yy250402_de_lbfgsb_exploration_params.joblib
    explorationEyeTrackDemo_yy250402_de_lbfgsb_choice_params.joblib
```

---

### Step 3 — 跨数据集模型族网格拟合

对多个数据集并行运行所有模型族组合（update_mode × normalization × sigma_prior_mode），内部调用 `fit_subject_stages.py` 作为子进程。

```bash
python scripts/descriptive/fit_model_grid.py \
    --datasets Yaya_mask,eyeMovement_Yaya_20sessions,Xixi \
    --data-dir data \
    --output-dir outputs/subject_fit \
    --update-modes single,init_sigma,separate \
    --normalizations raw,stepwise_zscore \
    --sigma-prior-mode fixed \
    --sigma-prior 10.0 \
    --optimizer de_lbfgsb \
    --n-restarts 3 \
    --max-workers 4 \
    --skip-existing
```

**关键参数**：

| 参数 | 含义 |
|---|---|
| `--datasets` | 逗号分隔的数据集前缀列表 |
| `--update-modes` | 逗号分隔的 update_mode 列表 |
| `--normalizations` | 逗号分隔的 normalization 列表 |
| `--max-workers` | 并行 worker 数 |
| `--skip-existing` | 跳过已有输出结果的组合 |

**输出**：`outputs/subject_fit/model_grid_summary.csv` + 各组合子目录。

---

### Step 4 — 仿真与恢复分析

#### Step 4a — 仿真数据生成

从真实数据集中提取节点奖励分布，用指定模型参数生成合成 trial 数据集。

```bash
python scripts/simulation/simulate_model_grid.py \
    --datasets Yaya_mask,eyeMovement_Yaya_20sessions,Xixi \
    --update-modes single,init_sigma,separate \
    --normalizations raw,stepwise_zscore \
    --biases side,switch,class \
    --exploration-lengths 20,20,20 \
    --seed 0
```

**输出**：`data/simulation/<dataset>_sim_clean.joblib` + `_sim_metadata.joblib`

#### Step 4b — 仿真数据回拟合

对仿真数据以所有 model_spec 组合进行拟合，评估参数恢复质量。

```bash
python scripts/simulation/fit_simulation_grid.py \
    --datasets Yaya_mask,eyeMovement_Yaya_20sessions,Xixi \
    --fit-update-modes single,init_sigma,separate \
    --fit-normalizations raw,stepwise_zscore \
    --fit-biases side,switch,class \
    --sigma-prior-mode fixed \
    --sigma-prior 10.0 \
    --optimizer de_lbfgsb \
    --n-restarts 5 \
    --max-workers 8 \
    --skip-existing
```

**输出**：`outputs/simulation_fit/<model_spec_suffix>/` + `simulation_grid_summary.csv`

---

### Step 5 — 诊断绘图

#### 5a — 真实数据综合诊断图

对每个 fitted subject 生成 exploration NLL、choice NLL 和选择概率对比图。

```bash
python scripts/descriptive/plot_diagnostics.py \
    --file-prefixes Yaya_mask,eyeMovement_Yaya_20sessions,Xixi \
    --update-modes single,init_sigma,separate \
    --normalizations raw,stepwise_zscore \
    --biases side,switch,class \
    --sigma-prior-mode fixed \
    --sigma-prior 10.0 \
    --max-workers 4 \
    --skip-existing
```

**输出**：`outputs/figures/descriptive/<model_spec_suffix>/<prefix>__combined_diagnostics.png`

#### 5b — 仿真数据综合诊断图

```bash
python scripts/simulation/plot_diagnostics.py \
    --datasets Yaya_mask,eyeMovement_Yaya_20sessions,Xixi \
    --update-modes single,init_sigma,separate \
    --normalizations raw,stepwise_zscore \
    --biases side,switch,class \
    --sigma-prior-mode fixed \
    --sigma-prior 10.0 \
    --max-workers 4 \
    --skip-existing
```

**输出**：`outputs/figures/simulation/<model_spec_suffix>/<prefix>__simulation_combined_diagnostics.png`

#### 5c — 最优 Agent 诊断图

对 `run_optimal_agent.py` 生成的 payload 绘制 batch summary 和单 trial 机制解释图。

```bash
python scripts/optimal_agent/plot_diagnostics.py \
    --payload-path outputs/optimal_agent/<config_suffix>/Yaya_mask_optimal_agent_results.joblib \
    --plot both \
    --trial-index 0
```

**输出**：`<payload-dir>/figures/*_optimal_agent_batch_diagnostics.png` 与 `*_optimal_agent_diagnostics.png`

单图入口已经移除；单个 panel 的基础绘图函数保留在 `src/uncertainty/plotting/`，由综合诊断脚本统一调用。

---

## 模型配置（model_spec）

`model_spec` 是一个字典，控制模型族的四个维度。所有脚本通过 CLI 参数映射：

### update_mode — 参数分离程度

控制初始化和探索使用的观测噪声参数是共享还是独立。

| 值 | 初始化参数 | 探索参数 | 参数数 |
|---|---|---|---|
| `separate`（默认） | σ_min_init, α_init | σ_min_explore, α_explore | 4 |
| `init_sigma` | σ_min_init, α_obs | σ_min_explore, α_obs | 3（α 共享） |
| `single` | σ_min, α_obs | σ_min, α_obs | 2（完全共用） |

### normalization — 特征归一化方式

控制连续特征 (μ, σ, d) 在进入线性打分前的归一化。

| 值 | 含义 | β 参数解释 |
|---|---|---|
| `stepwise_zscore`（默认） | 每步在候选集内独立 z-score | 相对权重（"比其他候选高几个标准差"） |
| `raw` | 不做归一化 | 原始物理尺度上的权重 |

### enabled_biases — 离散偏置开关

控制探索打分中激活的离散偏置项，可组合使用。

| 偏置 | 参数 | 语义 |
|---|---|---|
| `side` | β_side | 左侧节点位置偏好 |
| `switch` | β_switch | 左右侧切换偏好 （中央注视时该项为 0） |
| `class` | β_class1/2/3 | 四类空间位置偏好（class 4 为隐式基线） |

### sigma_prior_mode — σ_prior 配置

| 值 | 含义 |
|---|---|
| `learn`（默认） | σ_prior 作为自由参数进入优化器 |
| `fixed` | σ_prior 固定为用户指定值（`--sigma-prior`）|

当 `sigma_prior_mode=fixed` 且 `--sigma-prior 10.0` 时，目录前缀为 `spf-10.000000-`。

---

## 输出目录结构

```
outputs/
  subject_fit/                                   # 真实数据拟合结果
    logs/                                        # 拟合日志文件
      <dataset>__<update>__<norm>__<sigma>.log
    <model_spec_suffix>/                         # 各 model_spec 组合的结果
      <dataset>_de_lbfgsb_exploration_params.joblib   # exploration 拟合参数
      <dataset>_de_lbfgsb_choice_params.joblib        # choice 拟合参数
    model_grid_summary.csv                       # 网格拟合汇总表
    fit_subject_stages_summary.csv               # 单 subject 拟合汇总表

  simulation_fit/                                # 仿真回拟合结果
    logs/
    <model_spec_suffix>/
      <dataset>_sim_clean_de_lbfgsb_exploration_params.joblib
      <dataset>_sim_clean_de_lbfgsb_choice_params.joblib
    simulation_grid_summary.csv

data/
  simulation/                                    # 仿真数据
    <dataset>_sim_clean.joblib                   # 仿真 trial 数据
    <dataset>_sim_metadata.joblib                # 仿真元数据（含 model_spec）

scripts/
  figs/                                          # 真实数据诊断图
  simulation_figs/                               # 仿真数据诊断图
```

每个 `.joblib` 参数文件包含一个 dict：
```python
{
    "params": {"beta_v": 2.1, ...},
    "ll": -1234.5,
    "metadata": {"n_trials": 200, "model_spec": {...}, ...},
    "elapsed_seconds": 45.2
}
```

---

## 运行测试

```bash
# 使用 Python 标准库 unittest
python -m unittest discover -s tests -p "test_*.py"

# 或使用 pytest（如已安装）
python -m pytest tests -v
```

---

## 依赖

| 包 | 用途 |
|---|---|
| `numpy` | 数值计算核心 |
| `scipy` | 优化器（L-BFGS-B、differential_evolution） |
| `pandas` | DataFrame 读写与数据清洗 |
| `joblib` | 序列化保存拟合结果与信念轨迹 |
| `matplotlib` | 诊断绘图 |
| `numba` | JIT 编译批量 NLL 计算内核 |
| `cma`（可选） | CMA-ES 优化器 |

安装命令：

```bash
python -m pip install numpy pandas scipy joblib matplotlib numba
# 可选
python -m pip install cma
```

---

## Python API 快速示例

```python
from uncertainty.model import build_geometry, fit_subject, get_default_explore_params

# 构建几何常量
geom = build_geometry(l=1.0)

# 准备 trial 数据
trials = [
    {
        "trial_id": 1,
        "node_rewards": [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1, 2],
        "fixation_seq": [1, 3, 8, 14],
        "chosen_path": (1, 3, 8),
    },
    # ...
]

model_spec = {
    "update_mode": "separate",
    "normalization": "stepwise_zscore",
    "enabled_biases": ("side", "switch", "class"),
    "sigma_prior_mode": "learn",
    "sigma_prior_value": 10.0,
}

init_params = {
    **get_default_explore_params(model_spec),
    "theta_stop": 1.5,
    "beta_s": 3.0,
    "beta_choice_v": 1.0,
    "beta_choice_u": -0.5,
}

result = fit_subject(trials, geom, init_params, model_spec=model_spec, optimizer="de_lbfgsb")
print(result["explore"]["params"])   # 拟合后的 exploration 参数
print(result["choice"]["params"])    # 拟合后的 choice 参数
```
