# 结构文档

## 1. 目录树

```
Uncertainty/
├── model/                     # 核心数学库（纯函数，无类）
│   ├── __init__.py            # 公共 API 聚合导出
│   ├── constants.py           # 全局编译时常量（唯一事实来源）
│   ├── geometry.py            # 任务几何常量与坐标构建
│   ├── utils.py               # 数值稳定性工具 + 模型族配置管理
│   ├── core.py                # 核心数学：贝叶斯更新、概率计算
│   ├── forward.py             # 前向回放：信念轨迹生成
│   ├── batch.py               # 批量 NLL 计算（Numba JIT + joblib 并行）
│   ├── fit.py                 # 三阶段拟合管线
│   └── simulate.py            # 生成式仿真
│
├── scripts/                   # 入口脚本与绘图
│   ├── _common.py             # 脚本层公共工具
│   ├── 1.preprocess_data.py   # 数据预处理
│   ├── 1.simulate_model_grid.py # 仿真数据网格生成
│   ├── 2.fit_subject_stages.py # 单 subject 分阶段拟合
│   ├── 2.fit_model_grid.py    # 模型族网格调度器（多数据集×多规格）
│   ├── 2.fit_simulation_grid.py # 仿真数据网格拟合
│   ├── 3.1.plot_model_summary.py # 模型拟合结果汇总图
│   ├── 3.2.plot_obs_sigma.py  # 观测噪声参数可视化
│   ├── 3.3.plot_belief_over_time.py # 信念轨迹随时间变化图
│   ├── 3.4.analyze_exploration_left_right_ratio.py # 左右探索比例分析
│   ├── 3.5.plot_combined_diagnostics.py # 综合诊断图
│   └── 3.6.plot_simulation_combined_diagnostics.py # 仿真综合诊断图
│
├── tests/                     # 单元测试
│   ├── test_model.py          # 核心模型 API 集成测试
│   ├── test_core_math.py      # core.py 数学函数测试
│   ├── test_batch.py          # batch.py 批量 NLL 测试
│   ├── test_forward_scaling.py # forward.py 归一化模式测试
│   ├── test_fit_script.py     # fit_subject_stages.py 脚本测试
│   ├── test_fit_model_grid.py # fit_model_grid.py 调度测试
│   ├── test_fit_simulation_grid.py # 仿真网格拟合测试
│   ├── test_fit_optimizer.py  # 优化器策略测试
│   ├── test_simulate_model_grid.py # 仿真网格生成测试
│   ├── test_plot_model_summary.py # 绘图脚本测试
│   ├── test_plot_obs_sigma.py # 观测噪声绘图测试
│   ├── test_plot_uncertainty_over_time.py # 不确定性时序图测试
│   ├── test_plot_combined_diagnostics.py # 综合诊断绘图测试
│   ├── test_plot_simulation_combined_diagnostics.py # 仿真诊断绘图测试
│   ├── test_plot_t0_belief_quality.py # t0 信念质量测试（占位）
│   ├── test_analyze_exploration_left_right_ratio.py # 左右比例分析测试
│   └── test_preprocess_data.py # 预处理脚本测试
│
├── data/                      # 原始与预处理数据（只读）
│   ├── *.mat                  # MATLAB 原始数据
│   ├── *_merged.csv           # 合并后的 CSV 数据
│   ├── *_clean.joblib         # 预处理后的 Python 格式数据
│   ├── mask/                  # 掩码条件数据子目录
│   └── simulation/           # 仿真生成数据子目录
│
├── outputs/                   # 拟合结果输出
├── docs/                      # 文档
├── figs/                      # 生成图表输出
├── environment.yaml           # Conda 环境配置
├── CLAUDE.md                  # Claude Code 项目指令
├── AGENTS.md                  # Agent 协作指令
└── README.md                  # 项目说明
```

## 2. 模块逐文件详解

### 2.1 model/constants.py（119 行）

**职责**：全局编译时常量的唯一定义源。不导入任何 model 子模块。

| 常量/定义 | 类型 | 说明 |
|-----------|------|------|
| `NODE_COUNT` | int=14 | 任务节点数量 |
| `PATH_COUNT` | int=8 | 合法路径数量 |
| `DIST_MATRIX_DIM` | int=15 | 距离矩阵维度（14 节点 + 中央 O） |
| `EXPLORE_FIXED_MU_PRIOR` | float=3.5 | 先验均值（六种奖励 1-6 的算术平均） |
| `EXPLORE_FIXED_PARAMS` | dict | 固定参数字典 `{"mu_prior": 3.5}` |
| `DEFAULT_MODEL_SPEC` | dict | 默认模型族配置（4 个维度） |
| `VALID_UPDATE_MODES` | set | update_mode 合法取值集合 |
| `VALID_NORMALIZATION_MODES` | set | normalization 合法取值集合 |
| `VALID_BIASES` | set | enabled_biases 合法取值集合 |
| `EPS / LOG_EPS / EXP_CLIP / ZSCORE_EPS` | float | 数值稳定性保护阈值 |
| `EXPLORE_BOUNDS_BASE` | dict | 探索参数完整边界字典（13 个键） |
| `STOP_BOUNDS` | dict | 停止参数边界（theta_stop, beta_s） |
| `CHOICE_BOUNDS` | dict | 选择参数边界（beta_choice_v, beta_choice_u） |
| `OPTIMIZER_CHOICES` | tuple | 优化器选项 |
| `DEFAULT_PARALLEL_BACKEND` | str="loky" | joblib 默认并行后端 |

### 2.2 model/geometry.py（165 行）

**职责**：定义任务几何常量和构建几何信息的函数。

| 符号 | 类型 | 说明 |
|------|------|------|
| `LEGAL_PATHS` | list[tuple] | 8 条合法 3 节点路径（1-based，固定顺序） |
| `LEFT_NODE_IDS` | tuple | 左侧 7 个节点 ID |
| `RIGHT_NODE_IDS` | tuple | 右侧 7 个节点 ID |
| `POSITION_CLASS_IDS` | tuple[tuple] | 4 类空间位置节点分组 |
| `build_geometry(l)` | → dict | 构建坐标、距离矩阵、路径索引、掩码等 |

**导入**：`constants`（NODE_COUNT, PATH_COUNT, DIST_MATRIX_DIM）

### 2.3 model/utils.py（518 行）

**职责**：数值稳定性工具、输入校验、模型族配置管理。

| 函数 | 签名 | 说明 |
|------|------|------|
| `as_float64_vector(values, size, name)` | → ndarray(size,) | 校验 shape 和有限性 |
| `as_fixation_list(fixation_seq)` | → list[int] | 校验注视序列节点 [1,14] |
| `node_to_internal(external_node)` | → int | 1-based → 0-based |
| `node_to_external(internal_index)` | → int | 0-based → 1-based |
| `normalize_path(path)` | → tuple[int,int,int] | 规范化路径对象 |
| `validate_fixation_node(fixation_node)` | → int | 校验 [0,14] |
| `softmax(x)` | → ndarray | 数值稳定 softmax |
| `sigmoid(x)` | → float/ndarray | 数值稳定 sigmoid |
| `safe_log(x)` | → float/ndarray | 裁剪到 1e-300 后 log |
| `zscore_vector(values)` | → ndarray | 稳定 z-score（零方差保护） |
| `zscore_matrix_columns(values)` | → (z, mean, std) | 列级 z-score + 返回 scaler |
| `apply_column_scaler(values, mean, std)` | → ndarray | 应用预拟合 scaler |
| `normalize_model_spec(model_spec)` | → dict | 规范化 model_spec（填充默认值+校验） |
| `bias_flags_from_spec(model_spec)` | → (bool, bool, bool) | 提取偏置激活标志 |
| `model_spec_suffix(model_spec)` | → str | 生成输出目录后缀 |
| `exploration_param_keys(model_spec)` | → list[str] | 动态生成参数键列表 |
| `expand_sigma_prior_model_specs(...)` | → list[dict] | 展开为 learn/fixed 变体 |

**导入**：`constants`

### 2.4 model/core.py（729 行）

**职责**：核心数学函数——观测噪声、贝叶斯更新、路径统计、特征构建、概率计算。

| 函数 | 签名 | 说明 |
|------|------|------|
| `obs_noise_sq(fixation_node, dist_matrix, sigma_min, alpha_obs)` | → ndarray(14,) | 距离衰减观测噪声方差 |
| `bayesian_update(mu, sigma, fixation_node, ...)` | → (mu_new, sigma_new) | 高斯贝叶斯更新 |
| `compute_path_stats(mu, sigma, path_indices)` | → (mu_path, sigma_path) | 节点→路径信念聚合 |
| `build_exploration_continuous_regressors(mu, sigma, current_fixation, dist_matrix)` | → ndarray(14,3) | 探索 raw 特征 |
| `build_choice_continuous_regressors(mu_path, sigma_path)` | → ndarray(8,2) | 选择 raw 特征 |
| `build_exploration_bias_vector(current_fixation, ...)` | → ndarray(14,) | 离散偏置向量 |
| `normalize_exploration_continuous(continuous, normalization, ...)` | → ndarray(14,3) | 探索特征归一化 |
| `normalize_choice_continuous(continuous, normalization, ...)` | → ndarray(8,2) | 选择特征归一化 |
| `fixation_scores_from_regressors(continuous, bias, β_v, β_u, β_d)` | → ndarray(14,) | 探索 logit 计算 |
| `fixation_prob_from_features(continuous, bias, β_v, β_u, β_d)` | → ndarray(14,) | 注视概率 |
| `fixation_scores(mu, sigma, ...)` | → ndarray(14,) | 高层 API：端到端 logit |
| `fixation_prob(mu, sigma, ...)` | → ndarray(14,) | 高层 API：端到端概率 |
| `decision_certainty(mu_path, sigma_path)` | → float | 决策确定度 D_t |
| `stop_probability(D_t, theta_stop, beta_s)` | → float | 停止概率 sigmoid |
| `choice_logits_from_regressors(continuous, β_v, β_u)` | → ndarray(8,) | 路径 logit |
| `choice_prob(mu_path, sigma_path, β_v, β_u, ...)` | → ndarray(8,) | 路径选择概率 |

**导入**：`constants`, `utils`

### 2.5 model/forward.py（499 行）

**职责**：基于给定参数对真实 trial 进行 teacher-forcing 前向回放，生成信念轨迹。

| 函数 | 签名 | 说明 |
|------|------|------|
| `get_update_params(explore_params, stage, model_spec)` | → (sigma_min, alpha_obs) | 按 model_spec 返回阶段参数 |
| `init_belief(node_rewards, dist_matrix, explore_params, model_spec)` | → (mu0, sigma0) | 初始化信念（先验+中央注视更新） |
| `run_trial_forward_raw(explore_params, node_rewards, fixation_seq, geom, ...)` | → dict | 单 trial raw 前向（第一趟） |
| `finalize_trial_fix_prob_seq(raw_forward, explore_params, geom, ...)` | → list[ndarray] | 生成注视概率（第二趟） |
| `run_trials_forward(explore_params, trials, geom, ...)` | → (belief_trajs, global_scaler) | 批量前向（含两趟策略） |
| `compute_D_seq(mu_path_traj, sigma_path_traj)` | → ndarray | 计算 stopping D_t 序列 |
| `save_belief_trajs(belief_trajs, path)` | → None | 序列化保存 |
| `load_belief_trajs(path)` | → list[dict] | 加载信念轨迹 |

**内部函数**：`_compute_global_scaler_from_trials()`

**导入**：`constants`, `core`, `utils`

### 2.6 model/batch.py（1457 行，最大模块）

**职责**：批量 NLL 计算——Numba JIT 内核 + joblib 并行分块。这是优化器直接调用的性能关键模块。

| 函数/符号 | 类型 | 说明 |
|-----------|------|------|
| `_negll_exploration_batch_numba_kernel(full, ...)` | @njit | Exploration 内核（一次前向扫描） |
| `_negll_stopping_batch_numba_kernel(theta_stop, ...)` | @njit | Stopping 内核（二分类交叉熵） |
| `_negll_choice_batch_numba_kernel(β_v, β_u, ...)` | @njit | Choice 内核（softmax 交叉熵） |
| `_compute_mean_std_1d_numba(values)` | @njit | Numba 兼容 mean/std |
| `_compute_mean_std_all_numba(values)` | @njit | 2D 全局 mean/std |
| `_sigmoid_numba(x)` | @njit | Numba 兼容 sigmoid |
| `prepare_exploration_data(trials, geom, ...)` | → dict | Trial → 批量数组 |
| `prepare_stopping_data(belief_trajs)` | → dict | D_t 序列 → padding + mask |
| `prepare_choice_data(trials, belief_trajs, geom, ...)` | → dict | 最终路径信念矩阵 |
| `negll_exploration_batch_numba(param_array, prepared)` | → float | Numba 批量 exploration NLL |
| `negll_stopping_batch_numba(param_array, prepared)` | → float | Numba 批量 stopping NLL |
| `negll_choice_batch_numba(param_array, prepared)` | → float | Numba 批量 choice NLL |
| `negll_exploration_batch(param_array, prepared, ...)` | → float | 并行入口：exploration |
| `negll_stopping_batch(param_array, prepared, ...)` | → float | 并行入口：stopping |
| `negll_choice_batch(param_array, prepared, ...)` | → float | 并行入口：choice |
| `negll_exploration_trial_wrapper(...)` | → float | 兼容层：单 trial exploration |
| `negll_stopping_trial_wrapper(...)` | → float | 兼容层：单 trial stopping |
| `negll_choice_trial_wrapper(...)` | → float | 兼容层：单 trial choice |

**导入**：`constants`, `forward`, `geometry`, `utils` + `numba`, `joblib`

### 2.7 model/fit.py（775 行）

**职责**：三阶段拟合管线——优化器策略、参数组装、管线编排。

| 函数/符号 | 类型 | 说明 |
|-----------|------|------|
| `EXPLORE_KEYS` | list[str] | 默认 exploration 参数键 |
| `EXPLORE_BOUNDS` | dict | 默认 exploration 边界 |
| `STOP_KEYS` | list[str] | 固定 stopping 参数键 |
| `CHOICE_KEYS` | list[str] | 固定 choice 参数键 |
| `get_explore_keys(model_spec)` | → list[str] | 动态参数键生成 |
| `get_default_explore_params(model_spec)` | → dict | 默认探索参数 |
| `_pack(params, keys)` | → ndarray | dict → 向量 |
| `_unpack(x, keys)` | → dict | 向量 → dict |
| `_bounds_list(bounds_dict, keys)` | → list[tuple] | 边界列表 |
| `_jittered_start(x0, bounds, rng, restart_idx)` | → ndarray | 多起点抖动 |
| `_run_lbfgsb(objective, x0, bounds, ...)` | → (x, val) | L-BFGS-B 多起点 |
| `_run_de(objective, bounds, ...)` | → (x, val) | 差分演化 |
| `_run_cmaes(objective, x0, bounds, ...)` | → (x, val) | CMA-ES |
| `_optimize_with_strategy(...)` | → (x, val) | 统一优化入口 |
| `fit_exploration(trials, geom, ...)` | → (params, ll) | Exploration 拟合 |
| `compute_belief_trajectories(explore_params, trials, geom, ...)` | → (trajs, scaler) | 信念轨迹计算 |
| `fit_stopping(belief_trajs, ...)` | → (params, ll) | Stopping 拟合 |
| `fit_choice(trials, belief_trajs, geom, ...)` | → (params, ll) | Choice 拟合 |
| `fit_subject(trials, geom, init_params, ...)` | → dict | 完整三阶段拟合 |
| `fit_subject_from_saved(trials, geom, ...)` | → dict | 从已保存信念重拟合 |

**导入**：`batch`, `constants`, `forward`, `utils` + `scipy.optimize`

### 2.8 model/simulate.py（207 行）

**职责**：从已拟合参数生成合成 trial 数据。

| 函数 | 签名 | 说明 |
|------|------|------|
| `simulate_trial(explore_params, stop_params, choice_params, ...)` | → dict | 单 trial 仿真循环 |
| `simulate_batch(explore_params, stop_params, choice_params, ...)` | → list[dict] | 批量仿真 |

**导入**：`constants`, `core`, `forward`, `utils`

### 2.9 model/__init__.py（231 行）

**职责**：聚合导出所有子模块的公共符号。外部使用者只需 `from model import ...`。

导出分组（6 组）：Constants(14) → Geometry(4) → Utilities(16) → Core Math(12) → Forward(7) → Batch NLL(12) → Fitting(13) → Simulation(2)。总计 88 个公共符号。

### 2.10 scripts/_common.py（133 行）

**职责**：脚本层公共工具，消除跨脚本的代码重复。

| 符号 | 说明 |
|------|------|
| `THREAD_LIMIT_ENV` | 限制底层线程数的环境变量 |
| `_limited_env()` | 构造限制线程的 env dict |
| `parse_biases(text)` | 解析逗号分隔偏置字符串 |
| `result_prefix(path, optimizer)` | 生成结果文件前缀 |
| `expected_output_paths(joblib_path, output_dir, optimizer, model_spec)` | 生成输出文件路径 |

### 2.11 scripts/ 脚本层概览

| 文件 | 行数 | 职责 |
|------|------|------|
| `1.preprocess_data.py` | 387 | MATLAB .mat → Python .joblib 数据格式转换 |
| `1.simulate_model_grid.py` | 1146 | 仿真数据网格生成（多数据集×多规格） |
| `2.fit_subject_stages.py` | 1173 | 单 subject 分阶段拟合入口 + 网格批处理 |
| `2.fit_model_grid.py` | 606 | 模型族网格调度器（调度 2.fit_subject_stages.py） |
| `2.fit_simulation_grid.py` | 676 | 仿真数据网格拟合 |
| `3.1.plot_model_summary.py` | 1240 | 模型拟合结果汇总图 |
| `3.2.plot_obs_sigma.py` | 868 | 观测噪声参数可视化 |
| `3.3.plot_belief_over_time.py` | 968 | 信念轨迹随时间变化图 |
| `3.4.analyze_exploration_left_right_ratio.py` | 204 | 左右探索比例分析 |
| `3.5.plot_combined_diagnostics.py` | 1076 | 综合诊断图 |
| `3.6.plot_simulation_combined_diagnostics.py` | 932 | 仿真综合诊断图 |

**命名约定**：数字前缀 `1.`/`2.`/`3.` 表示流水线阶段（预处理→拟合→分析绘图）。

## 3. Import 关系图

### model/ 内部依赖

```
constants.py ← (无内部依赖)
     ↑
geometry.py ← constants
     ↑
utils.py    ← constants
     ↑
core.py     ← constants, utils
     ↑
forward.py  ← constants, core, utils
     ↑
batch.py    ← constants, forward, geometry, utils
     ↑          (+ 外部: numba, joblib)
fit.py      ← batch, constants, forward, utils
     ↑          (+ 外部: scipy.optimize)
simulate.py ← constants, core, forward, utils
     ↑
__init__.py ← 所有子模块
```

### scripts/ 对 model/ 的依赖

| 脚本 | 导入的 model 模块 |
|------|------------------|
| `1.preprocess_data.py` | 无（纯数据处理） |
| `1.simulate_model_grid.py` | `model.simulate`, `model.fit`, `model.forward`, `model.utils`, `model.geometry` |
| `2.fit_subject_stages.py` | `model.fit`, `model.geometry`, `model.utils` |
| `2.fit_model_grid.py` | `model.utils` |
| `2.fit_simulation_grid.py` | `model.fit`, `model.utils`, `model.geometry` |
| `3.1.plot_model_summary.py` | `model.fit`, `model.forward`, `model.utils`, `model.geometry` |
| `3.2.plot_obs_sigma.py` | `model.core`, `model.forward`, `model.utils`, `model.geometry` |
| `3.3.plot_belief_over_time.py` | `model.core`, `model.forward`, `model.utils`, `model.geometry` |
| `3.4.*` | `model`（少量） |
| `3.5.*` | `model.fit`, `model.forward`, `model.utils`, `model.geometry` |
| `3.6.*` | `model.fit`, `model.simulate`, `model.forward`, `model.utils`, `model.geometry` |

### 外部依赖

| 包 | 用途 | 使用模块 |
|----|------|---------|
| numpy | 数组计算 | 全部 |
| scipy | 距离矩阵、优化器 | geometry, fit |
| joblib | 并行计算、序列化 | batch, forward, scripts |
| numba | JIT 编译加速 | batch |
| pandas | 数据处理 | scripts |
| matplotlib | 绘图 | scripts/3.* |
| cma (可选) | CMA-ES 优化器 | fit |

## 4. 文件行数统计

### model/ 核心模块

| 文件 | 行数 | 说明 |
|------|------|------|
| batch.py | 1457 | 最大模块，含 Numba 内核 + 并行框架 |
| fit.py | 775 | 三阶段拟合管线 + 4 种优化器策略 |
| core.py | 729 | 核心数学（贝叶斯更新、概率计算） |
| utils.py | 518 | 数值稳定性 + 配置管理 |
| forward.py | 499 | 前向回放 + 信念轨迹 |
| __init__.py | 231 | 公共 API 聚合 |
| simulate.py | 207 | 生成式仿真 |
| geometry.py | 165 | 几何常量与构建 |
| constants.py | 119 | 全局常量定义 |
| **model/ 总计** | **4700** | |

### scripts/

| 文件 | 行数 |
|------|------|
| 3.1.plot_model_summary.py | 1240 |
| 2.fit_subject_stages.py | 1173 |
| 1.simulate_model_grid.py | 1146 |
| 3.5.plot_combined_diagnostics.py | 1076 |
| 3.3.plot_belief_over_time.py | 968 |
| 3.6.plot_simulation_combined_diagnostics.py | 932 |
| 3.2.plot_obs_sigma.py | 868 |
| 2.fit_simulation_grid.py | 676 |
| 2.fit_model_grid.py | 606 |
| 1.preprocess_data.py | 387 |
| 3.4.analyze_exploration_left_right_ratio.py | 204 |
| _common.py | 133 |
| **scripts/ 总计** | **8814** | 

### tests/

| 文件 | 行数 |
|------|------|
| test_core_math.py | 477 |
| test_model.py | 444 |
| test_plot_obs_sigma.py | 347 |
| test_forward_scaling.py | 294 |
| test_batch.py | 272 |
| test_fit_model_grid.py | 280 |
| test_fit_script.py | 214 |
| test_fit_simulation_grid.py | 198 |
| test_simulate_model_grid.py | 198 |
| test_plot_uncertainty_over_time.py | 154 |
| test_plot_simulation_combined_diagnostics.py | 155 |
| test_fit_optimizer.py | 84 |
| test_preprocess_data.py | 97 |
| test_plot_combined_diagnostics.py | 111 |
| test_plot_model_summary.py | 210 |
| test_analyze_exploration_left_right_ratio.py | 51 |
| test_plot_t0_belief_quality.py | 5 |
| **tests/ 总计** | **3690** |

**项目总计**：约 17700 行 Python 代码

## 5. 命名约定

### 文件命名

| 位置 | 规则 | 示例 |
|------|------|------|
| model/ | 小写单词.py，单职责 | `constants.py`, `forward.py`, `batch.py` |
| scripts/ | `{阶段}.{功能描述}.py` | `2.fit_subject_stages.py` |
| scripts/ 公共 | 下划线前缀 | `_common.py` |
| tests/ | `test_{被测模块}.py` | `test_core_math.py`, `test_batch.py` |

### 函数命名

| 类别 | 规则 | 示例 |
|------|------|------|
| 公共 API | 小写下划线 | `fit_exploration()`, `bayesian_update()` |
| 私有内部 | 下划线前缀 | `_pack()`, `_jittered_start()`, `_run_lbfgsb()` |
| Numba 内核 | 双下划线前缀+后缀 | `_negll_exploration_batch_numba_kernel()` |
| Numba 工具 | 单下划线+后缀 | `_compute_mean_std_1d_numba()` |
| 数据准备 | `prepare_*_data` | `prepare_exploration_data()` |
| 兼容层 | `*_trial_wrapper` | `negll_exploration_trial_wrapper()` |
| 高层 API | 端到端函数 | `fixation_prob()`, `fixation_scores()` |
| 底层 API | `*_from_features` / `*_from_regressors` | `fixation_prob_from_features()` |

### 参数命名

| 前缀 | 含义 | 示例 |
|------|------|------|
| `beta_` | softmax 权重/温度 | `beta_v`, `beta_u`, `beta_d`, `beta_s` |
| `beta_choice_` | choice 阶段权重 | `beta_choice_v`, `beta_choice_u` |
| `beta_class` | 类别偏置 | `beta_class1`, `beta_class2`, `beta_class3` |
| `sigma_` | 标准差/噪声参数 | `sigma_min`, `sigma_prior`, `sigma_min_init` |
| `alpha_` | 增长率参数 | `alpha_obs`, `alpha_obs_init` |
| `theta_` | 阈值参数 | `theta_stop` |
| `_sq` 后缀 | 方差（square） | `obs_noise_sq`, `prior_sq` |
| `_traj` 后缀 | 轨迹数组 | `mu_traj`, `sigma_traj` |
| `_padded` 后缀 | padding 后数组 | `fix_padded`, `d_padded` |
