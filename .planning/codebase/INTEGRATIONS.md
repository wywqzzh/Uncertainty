# INTEGRATIONS.md — 外部系统集成文档

## 数据文件格式

### 输入格式

| 格式 | 扩展名 | 用途 | 读取方式 | 位置 |
|------|--------|------|----------|------|
| MATLAB | `.mat` | 原始实验数据（眼动追踪 + 行为） | MATLAB 脚本 `process_and_export_data.m` 读取 | `data/` |
| CSV | `_merged.csv` | MATLAB 导出的中间格式 | Python `pandas.read_csv` 读取 | `data/` |
| joblib | `_clean.joblib` | 预处理后的清洗数据（pandas DataFrame） | Python `joblib.load` 读取 | `data/` |

### 输出格式

| 格式 | 扩展名 | 内容 | 写入方式 | 位置 |
|------|--------|------|----------|------|
| joblib | `_exploration_params.joblib` | exploration 阶段拟合参数 + 对数似然 + 元数据 | `joblib.dump(compress=3)` | `outputs/subject_fit/<model_spec_suffix>/` |
| joblib | `_exploration_belief.joblib` | belief 轨迹 + 最终信念 + exploration_scaler | `joblib.dump(compress=3)` | `outputs/subject_fit/<model_spec_suffix>/` |
| joblib | `_stopping_params.joblib` | stopping 阶段拟合参数 + 对数似然 | `joblib.dump(compress=3)` | `outputs/subject_fit/<model_spec_suffix>/` |
| joblib | `_choice_params.joblib` | choice 阶段拟合参数 + 对数似然 + choice_scaler | `joblib.dump(compress=3)` | `outputs/subject_fit/<model_spec_suffix>/` |
| joblib | `_sim_clean.joblib` | 仿真生成的合成 DataFrame | `joblib.dump(compress=3)` | `data/simulation/<model_spec_suffix>/` |
| joblib | `_sim_metadata.joblib` | 仿真元信息 | `joblib.dump(compress=3)` | `data/simulation/<model_spec_suffix>/` |
| CSV | `model_grid_summary.csv` | 网格拟合任务执行汇总表 | Python `csv.DictWriter` | `outputs/subject_fit/` |
| CSV | `fit_subject_stages_summary.csv` | 单 subject 网格任务执行汇总 | Python `csv.DictWriter` | `outputs/subject_fit/` |
| CSV | `simulation_summary.csv` | 仿真网格执行汇总 | Python `csv.DictWriter` | `data/simulation/` |
| PNG/PDF | — | 可视化图表 | `matplotlib.savefig` | `scripts/figs/` |

### joblib 输出字典结构

拟合结果 `.joblib` 文件包含以下标准化键：

```python
# exploration_params.joblib
{
    "stage": "exploration",
    "params": {...},             # 最优参数字典
    "ll": float,                  # 对数似然值
    "elapsed_seconds": float,    # 运行耗时
    "metadata": {...},           # 元数据（含 model_spec、n_trials 等）
    "exploration_scaler": ...,   # global_scaling 模式的归一化统计量
}

# choice_params.joblib
{
    "stage": "choice",
    "params": {...},
    "ll": float,
    "elapsed_seconds": float,
    "metadata": {...},
    "choice_scaler": ...,        # global_scaling 模式的 choice 阶段归一化统计量
}
```

## CLI 入口点与参数模式

### 1. `scripts/1.preprocess_data.py` — 数据预处理

**输入**：`data/<dataset>_merged.csv`
**输出**：`data/<dataset>_clean.joblib`

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| （硬编码路径） | — | `data/Yaya_mask_merged.csv` | 当前脚本内硬编码输入路径 |

- 读取 CSV → 解析 JSON 列 → 清洗注视序列 → 过滤非法 `chosen_path` → 保存 joblib
- 无命令行参数；直接运行即处理默认数据集

### 2. `scripts/2.fit_subject_stages.py` — 单 subject 分阶段拟合

**输入**：`data/<dataset>_clean.joblib`
**输出**：`outputs/subject_fit/<model_spec_suffix>/<prefix>_{exploration,choice}_*.joblib`

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--joblib-path` / `--joblib-paths` | str | `data/Xixi_clean.joblib` | 支持逗号分隔多个路径 |
| `--output-dir` | Path | `outputs/subject_fit` | 输出根目录 |
| `--trial-filter` | choice | `all` | `all` 或 `correct_only` |
| `--n-restarts` | int | 3 | L-BFGS-B 多起点数 |
| `--seed` | int | 0 | 随机种子 |
| `--l` | float | 1.0 | 几何缩放（固定为 1.0） |
| `--backend` | choice | `numba` | NLL 后端（当前仅支持 numba） |
| `--optimizer` | choice | `de_lbfgsb` | `lbfgsb` / `de` / `de_lbfgsb` / `cmaes` |
| `--n-jobs` | int | CPU 核数 | 批量 NLL 的并行进程数 |
| `--update-mode` | str | `single` | `single` / `init_sigma` / `separate` |
| `--normalization` | str | `raw` | `raw` / `global_scaling` / `stepwise_zscore` |
| `--biases` | str | `side,switch,class` | 逗号分隔的偏置项子集 |
| `--sigma-prior-mode` | choice | `learn` | `learn` / `fixed` / `both` |
| `--sigma-prior` | float | None | fixed 模式下的 σ_prior 值 |
| `--verbose` | flag | False | 打印优化器迭代日志 |
| `--max-workers` | int | None | 网格模式最大并行任务数 |
| `--dry-run` | flag | False | 仅打印命令不执行 |
| `--summary-path` | Path | None | 自定义汇总 CSV 路径 |

**网格模式**：当检测到多个 joblib 路径或多种模型规格组合时，自动进入子进程并行网格模式，每个组合启动一个独立子进程执行拟合。

### 3. `scripts/2.fit_model_grid.py` — 模型族网格调度器

**输入**：多个 `data/<dataset>_clean.joblib`
**输出**：调用 `2.fit_subject_stages.py` 的子进程结果 + `model_grid_summary.csv`

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--datasets` | str | `Yaya_mask,eyeMovement_Yaya_20sessions,Xixi` | 逗号分隔的数据集前缀 |
| `--update-modes` | str | `single,init_sigma,separate` | 逗号分隔的更新模式 |
| `--normalizations` | str | `raw,global_scaling,stepwise_zscore` | 逗号分隔的归一化模式 |
| `--data-dir` | Path | `data/` | 数据文件目录 |
| `--fit-script` | Path | `scripts/2.fit_subject_stages.py` | 实际拟合脚本 |
| `--output-dir` | Path | `outputs/subject_fit` | 输出根目录 |
| `--max-workers` | int | None | 最大并行任务数 |
| `--trial-filter` | choice | `all` | `all` / `correct_only` |
| `--optimizer` | choice | `de_lbfgsb` | 优化器选择 |
| `--backend` | choice | `numba` | NLL 后端 |
| `--n-restarts` | int | 3 | L-BFGS-B 多起点数 |
| `--seed` | int | 0 | 随机种子 |
| `--l` | float | 1.0 | 几何缩放 |
| `--biases` | str | `side,switch,class` | 偏置项 |
| `--sigma-prior-mode` | str | `fixed` | `learn` / `fixed` / `both` |
| `--sigma-prior` | float | 10 | 固定 σ_prior 值 |
| `--dry-run` | flag | False | 仅预览命令 |
| `--skip-existing` | flag | False | 跳过已有结果的任务 |
| `--summary-path` | Path | None | 自定义汇总路径 |

### 4. `scripts/2.fit_simulation_grid.py` — 仿真数据拟合网格

**输入**：`data/simulation/<model_spec_suffix>/<dataset>_sim_clean.joblib`
**输出**：类似 `2.fit_model_grid.py` 的输出结构

### 5. `scripts/1.simulate_model_grid.py` — 仿真数据生成网格

**输入**：`data/<dataset>_clean.joblib`（获取 `node_rewards`）
**输出**：`data/simulation/<model_spec_suffix>/<dataset>_sim_clean.joblib` + 元信息

### 6. `scripts/3.*.py` — 可视化脚本（共 6 个）

| 脚本 | 功能 |
|------|------|
| `3.1.plot_model_summary.py` | 模型摘要图（探索/选择准确率 + 参数条形图） |
| `3.2.plot_obs_sigma.py` | 观测噪声 σ_obs 与距离的关系图 |
| `3.3.plot_belief_over_time.py` | 信念轨迹随时间变化图 |
| `3.4.analyze_exploration_left_right_ratio.py` | 探索左右侧比率分析 |
| `3.5.plot_combined_diagnostics.py` | 综合诊断图 |
| `3.6.plot_simulation_combined_diagnostics.py` | 仿真数据综合诊断图 |

### 7. `scripts/process_and_export_data.m` — MATLAB 数据预处理

**输入**：`data/<dataset>.mat`（原始 MATLAB 格式眼动追踪数据）
**输出**：`data/<dataset>_merged.mat` + `data/<dataset>_merged.csv`

- 独立于 Python 管线，需在 MATLAB 环境中运行
- 功能：合并原始数据表、添加计算字段（`chosen_path`, `optimal_path`, `is_optimal`）、导出 CSV
- 位于 `scripts/` 目录下，`data/mask/` 中也有一个 `merge_mask_data.m`

## 文件 I/O 模式

### 读取端

| 场景 | 文件 | 模块 | 格式 |
|------|------|------|------|
| 预处理 | `*_merged.csv` | `scripts/1.preprocess_data.py` | pandas CSV |
| 拟合加载 | `*_clean.joblib` | `scripts/2.fit_subject_stages.py` | joblib → DataFrame |
| 信念加载 | `*_exploration_belief.joblib` | `scripts/2.fit_subject_stages.py` | joblib → dict |
| 仿真输入 | `*_clean.joblib` | `scripts/1.simulate_model_grid.py` | joblib → DataFrame |
| 绘图加载 | `*_params.joblib` | `scripts/3.*.py` | joblib → dict |

### 写入端

| 场景 | 文件 | 模块 | 格式 |
|------|------|------|------|
| 预处理输出 | `*_clean.joblib` | `scripts/1.preprocess_data.py` | joblib(compress=3) |
| 拟合参数 | `*_exploration_params.joblib` | `scripts/2.fit_subject_stages.py` | joblib(compress=3) |
| 拟合参数 | `*_stopping_params.joblib` | `scripts/2.fit_subject_stages.py` | joblib(compress=3) |
| 拟合参数 | `*_choice_params.joblib` | `scripts/2.fit_subject_stages.py` | joblib(compress=3) |
| 信念轨迹 | `*_exploration_belief.joblib` | `scripts/2.fit_subject_stages.py` | joblib(compress=3) |
| 仿真输出 | `*_sim_clean.joblib` | `scripts/1.simulate_model_grid.py` | joblib(compress=3) |
| 网格汇总 | `*_summary.csv` | `scripts/2.fit_model_grid.py`, `scripts/2.fit_subject_stages.py` | CSV |
| 可视化 | `*.png` / `*.pdf` | `scripts/3.*.py` | matplotlib |

### 信念轨迹持久化

| 函数 | 位置 | 用途 |
|------|------|------|
| `save_belief_trajs()` | `model/forward.py` | 将 belief 轨迹列表保存为 joblib |
| `load_belief_trajs()` | `model/forward.py` | 从 joblib 加载 belief 轨迹列表 |

## 外部服务依赖

本项目**不依赖**任何在线 API、数据库服务或外部网络服务。所有计算和数据均在本地完成。

### 唯一外部交互：MATLAB

- MATLAB 作为数据前置处理的工具，不参与运行时管线
- `.mat` → `.csv` 的转换是 MATLAB 侧唯一的职责
- Python 管线从 `.csv` 文件开始消费数据

## 数据管道：端到端数据流

```
                    ┌─────────────────────┐
                    │  原始实验数据        │
                    │  *.mat (MATLAB 格式) │
                    └──────┬──────────────┘
                           │ MATLAB 脚本
                           │ process_and_export_data.m
                           ▼
                    ┌─────────────────────┐
                    │  合并导出            │
                    │  *_merged.csv        │
                    │  *_merged.mat        │
                    └──────┬──────────────┘
                           │ Python 预处理
                           │ scripts/1.preprocess_data.py
                           ▼
                    ┌─────────────────────┐
                    │  清洗数据            │
                    │  *_clean.joblib      │
                    │  (pandas DataFrame)  │
                    └──────┬──────────────┘
                           │
              ┌────────────┼────────────┐
              │            │            │
              ▼            ▼            ▼
     ┌──────────┐  ┌──────────┐  ┌──────────┐
     │ 拟合管线  │  │ 仿真生成  │  │ 可视化    │
     │ Stage 1  │  │          │  │          │
     │ scripts/ │  │ scripts/ │  │ scripts/ │
     │ 2.fit_*  │  │ 1.simulate│  │ 3.*.py  │
     └────┬─────┘  │ _model_  │  └──────────┘
          │        │ grid.py   │
          │        └────┬─────┘
          │             │
          │             ▼
          │     ┌──────────────────┐
          │     │ 仿真数据          │
          │     │ *_sim_clean.joblib│
          │     └────┬─────────────┘
          │          │
          │          ▼
          │     ┌──────────────────┐
          │     │ 仿真拟合          │
          │     │ scripts/         │
          │     │ 2.fit_simulation │
          │     │ _grid.py         │
          │     └──────────────────┘
          │
          ▼
   ┌────────────────────────────────────────────┐
   │  三阶段拟合管线                               │
   │                                              │
   │  Stage 1: Exploration                       │
   │    输入: trials[], geom, model_spec           │
   │    输出: explore_params, belief_trajs        │
   │    文件: *_exploration_params.joblib          │
   │          *_exploration_belief.joblib          │
   │          │                                   │
   │          ├──────────┐                        │
   │          ▼          ▼                        │
   │  Stage 2:       Stage 3:                     │
   │  Stopping       Choice                      │
   │    输入:         输入:                        │
   │    belief_trajs  belief_trajs + trials       │
   │    输出:         输出:                        │
   │    stop_params  choice_params                │
   │    文件:         文件:                        │
   │    *_stopping    *_choice                    │
   │    _params.jl    _params.jl                  │
   └────────────────────────────────────────────┘
          │
          ▼
   ┌────────────────────────────────────────────┐
   │  输出目录结构                                │
   │  outputs/subject_fit/                       │
   │    <model_spec_suffix>/                     │
   │      <dataset>_<optimizer>_exploration_     │
   │        params.joblib                        │
   │      <dataset>_<optimizer>_exploration_     │
   │        belief.joblib                        │
   │      <dataset>_<optimizer>_stopping_        │
   │        params.joblib                        │
   │      <dataset>_<optimizer>_choice_          │
   │        params.joblib                        │
   │    logs/                                    │
   │      <task>.log                             │
   │    model_grid_summary.csv                   │
   └────────────────────────────────────────────┘
```

## 子进程通信模式

网格调度脚本（`2.fit_model_grid.py`、`2.fit_subject_stages.py` 网格模式）通过 `subprocess.run` 启动子进程：

- **命令传递**：构造完整的 `sys.executable scripts/2.fit_subject_stages.py --arg1 val1 ...` 命令
- **环境变量注入**：通过 `_limited_env()` 限制子进程中 OMP/MKL/NUMBA 线程数为 1
- **日志**：子进程的 stdout+stderr 合并写入 `logs/<task>.log`
- **并行度**：通过 `ThreadPoolExecutor`（线程池）并发提交子进程，实际计算在子进程中独立执行
- **状态检测**：`--skip-existing` 通过检查目标 `.joblib` 文件是否存在来判断

## model_spec 目录后缀映射

输出目录按 `model_spec_suffix(spec)` 命名，格式为：

```
spf-{value}-upd-{update_mode}_norm-{normalization}_bias-{biases}
```

示例：
- `upd-separate_norm-stepwise_zscore_bias-side-switch-class`
- `spf-10.0-upd-single_norm-raw_bias-side`（`sigma_prior_mode=fixed` 时添加 `spf-` 前缀）

## 数据集命名约定

```
原始文件:  <name>_merged.csv      → MATLAB 导出
清洗文件:  <name>_clean.joblib    → Python 预处理输出
仿真文件:  <name>_sim_clean.joblib → Python 仿真输出
```

`_derive_pipeline_prefix()` 函数负责从文件路径中剥离 `_clean` / `_merged` / `_sim_clean` 后缀，得到统一的"数据集前缀"。
