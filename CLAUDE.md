# CLAUDE.md

本文件为 Claude Code (claude.ai/code) 在本仓库中工作时提供指导。

## 核心开发理念

### 简洁至上
恪守 KISS 原则。优先选择最直接、最清晰、最易维护的实现；避免过度工程化、过早抽象和不必要的防御性设计。

### 深度分析
在动手实现前，基于第一性原理理解问题。分析必须服务于当前任务本身，不脱离文档进行无边界扩展。

### 事实为本
以文档、现有代码、可验证结果和数值行为为准。若发现用户表述、代码实现或自身理解存在错误，必须明确指出并给出依据，不得迎合或模糊处理。

### 高效协作
当任务可被清晰拆分为相对独立的子任务时，优先采用多 agent 并行协作以提高效率。分工必须明确，避免重复劳动和职责混乱。所有子任务结果由主 agent 统一整合，确保术语、接口、实现风格和代码质量一致。若任务本身较小或依赖紧密，则由单一 agent 完成。

## 工作规则

1. 始终使用中文与用户交流。
2. 所有文档必须使用中文。
3. 所有代码必须写上详细的中文注释。
4. 修改代码前先说明计划和会影响的文件。
5. 优先采用最小改动方案，除非用户明确指出需要重构。
6. 执行命令前先说明命令目的。
7. 修改完成后总结改动内容、测试结果和潜在风险。

## 项目概述

三阶段贝叶斯信念更新模型，用于描述猕猴在 14 节点树状任务中的探索与决策行为。Python 3.10，过程式风格（纯函数，无类），约 18K 行代码，分布在 model/（核心数学）、scripts/（入口脚本与绘图）、tests/（测试）中。

## 常用命令

```bash
conda activate uncertainty

# 运行全部测试
python -m unittest discover -s tests -p "test_*.py"

# 运行单个测试模块
python -m unittest tests.test_model
python -m unittest tests.test_fit_script

# 单 subject 拟合
python scripts/2.fit_subject_stages.py \
    --joblib-paths data/explorationEyeTrackDemo_clean.joblib \
    --output-dir outputs/subject_fit \
    --update-mode separate --normalization stepwise_zscore \
    --biases side,switch,class --optimizer de_lbfgsb --n-restarts 10 --seed 0

# 模型族网格拟合（多数据集 × 多模型规格）
python scripts/2.fit_model_grid.py \
    --datasets Yaya_mask,Xixi --data-dir data \
    --update-modes single,separate --normalizations raw,stepwise_zscore \
    --max-workers 4 --skip-existing

# 数据预处理
python scripts/1.preprocess_data.py

# 仿真数据生成
python scripts/1.simulate_model_grid.py \
    --datasets Yaya_mask --update-modes separate --normalization stepwise_zscore \
    --biases side,switch,class --seed 0
```

## 架构

### model_spec 系统（4 个维度，控制模型族变体）

`model_spec` 字典驱动参数数量、特征归一化和偏置项。任何做归一化或参数选择的函数都必须接受并使用它。

| 维度 | 键 | 取值 | 默认值 |
|---|---|---|---|
| 参数分离模式 | `update_mode` | `single`（2 个 σ 参数）、`init_sigma`（3 个）、`separate`（4 个） | `separate` |
| 归一化方式 | `normalization` | `raw`、`global_scaling`、`stepwise_zscore` | `stepwise_zscore` |
| 离散偏置 | `enabled_biases` | `("side","switch","class")` 的子集 | 三个全开 |
| 先验模式 | `sigma_prior_mode` | `learn`、`fixed` | `learn` |

关键函数：`normalize_model_spec()`、`model_spec_suffix()`、`exploration_param_keys()`。

### 三阶段拟合流水线

1. **Exploration（探索）** — 从注视序列拟合贝叶斯更新参数（σ_min, α_obs）+ softmax 权重（β_v, β_u, β_d），产出信念轨迹。
2. **Stopping（停止，可选）** — 从信念轨迹通过决策确定度 D_t 拟合 θ_stop、β_s。
3. **Choice（选择）** — 从最终信念状态在 8 条合法路径上拟合 β_choice_v、β_choice_u。

Stage 1 完成后，Stopping 和 Choice 相互独立，都消费 Stage 1 的信念输出。入口函数：`fit_subject()`、`fit_exploration()`、`fit_stopping()`、`fit_choice()`。

### 核心模块依赖

```
constants.py  →  geometry.py  →  core.py  →  forward.py  →  batch.py  →  fit.py  →  simulate.py
                  ↘              ↘            ↘
                   utils.py       utils.py     utils.py
```

- **constants.py** — 唯一事实来源。所有边界、计数（NODE_COUNT=14, PATH_COUNT=8, DIST_MATRIX_DIM=15）、稳定性常量（EPS, LOG_EPS, EXP_CLIP）、优化器选项。修改任何固定值时先改这里。
- **geometry.py** — `build_geometry(l)` 返回全部几何信息：坐标、距离、合法路径。节点 0 = 中央 O，节点 1-14 = 任务节点。
- **core.py** — 贝叶斯更新：`σ_obs² = σ_min² · exp(α·d²)`，每次注视后 14 个节点同步更新。探索打分：`S_i = β_v·μ̃ + β_u·σ̃ − β_d·d̃ + bias`。
- **batch.py** — Numba JIT（`@numba.njit`）内核计算批量 NLL。大数据集使用 joblib 并行分块。
- **forward.py** — 试次重放生成信念轨迹。`global_scaling` 模式需两趟：第一趟计算全局均值/标准差，第二趟归一化。
- **__init__.py** — 聚合所有公共符号；内部模块结构是实现细节。

## 关键约定

**节点索引：** 外部（试次数据）为 1-Based（节点 1-14），中央 O 为 0。内部数组为 0-Based（索引 0 = O，1-14 = 任务节点）。使用 `node_to_internal()` / `node_to_external()` 进行转换。试次的 `fixation_seq` 和 `chosen_path` 仅使用 1-Based，中央 O 不出现在 fixation_seq 中。

**参数边界：** 全部定义在 `constants.py` 中：`EXPLORE_BOUNDS_BASE`、`STOP_BOUNDS`、`CHOICE_BOUNDS`。实际使用的子集由 `exploration_param_keys(model_spec)` 动态筛选。

**数值稳定性：** 始终使用 `utils.py` 中的 `safe_log`、`safe_softmax` 和裁剪。不要对模型输出直接调用 `np.log` 或 `np.exp` 而不加保护。

**输出文件：** `.joblib` 字典包含键 `params`、`ll`、`metadata`、`elapsed_seconds`。`metadata["model_spec"]` 记录使用的模型规格。`global_scaling` 模式还会在 payload 中保存 scaler。

## 代码风格

- 过程式纯函数 — 不使用类，无隐式状态，无副作用
- 所有新函数签名必须加类型标注
- 函数入口处校验输入（形状、范围、有限性）
- 所有随机性通过 `seed` 参数暴露
- 文件系统操作统一使用 `pathlib.Path`
- 注释解释"为什么"，而非"是什么"
- 核心逻辑放 `model/`，I/O 和 CLI 放 `scripts/`，验证放 `tests/`

## 禁止事项

- 不要硬编码数组维度 — 使用 `NODE_COUNT`、`PATH_COUNT` 等常量
- 不要混淆 0-Based 和 1-Based 索引而不做显式转换
- 不要在做归一化或参数选择的函数中省略 `model_spec`
- 不要静默捕获异常 — 校验错误必须显式报告
- 不要修改 `data/` 下的文件，除非明确要求
- 不要提交 `__pycache__/`、`.pytest_cache/` 或 `outputs/`
- 不要更改 `LEGAL_PATHS` 顺序、距离定义或节点编号语义
- 不要在不确认对齐实现的情况下重写现有中文文档
- 不要在测试中复制脚本逻辑 — 测试应调用公共 API 函数
