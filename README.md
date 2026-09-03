# Value-Uncertainty 猴子探索模型

本仓库当前只维护用于拟合猴子行为的 **descriptive model**。早期 optimal-agent 代码、脚本、测试和文档已经归档到：

```text
archived_optimal_agent/20260903_optimal_agent_archive/
```

## 目录结构

```text
data/
  raw/                         # 原始 MATLAB 数据
  interim/                     # MATLAB 合并后生成的 *_merged.mat / *_merged.csv
  processed/                   # Python 预处理生成的 *_clean.joblib

src/uncertainty/
  data/                        # trial 加载与校验
  model/
    primitives.py              # observation noise、belief update、路径统计
    optimization.py            # 通用优化器封装
    descriptive/               # descriptive model 生成、拟合、模拟与参数
  plotting/                    # 可复用绘图计算与 panel
  paths.py                     # 全仓库规范路径
  outputs.py                   # descriptive-fit schema 与文件名
  task/                        # 任务几何、节点编号、合法路径

scripts/
  data/                        # MATLAB 合并、导出及 Python 预处理
  descriptive/core/            # 主拟合与诊断入口
  descriptive/predict_single/  # 当前 predict-single 实验入口
  descriptive/maintenance/     # 实验结果维护脚本
  descriptive/archive/         # 已归档旧网格脚本
  simulation/                  # 模拟、参数恢复及诊断图
  analysis/                    # 当前保留的通用分析脚本
  regression/                  # 数值基线验证

exploration/                   # 当前 exploration 实验结果与图
outputs/                       # 可继续计算的数据结果
figures/                       # 图片；与 outputs/ 分离
tests/
```

## 环境

```bash
conda activate uncertainty
python -m pip install numpy pandas scipy joblib matplotlib numba
```

可选优化器：

```bash
python -m pip install cma
```

## 数据流水线

MATLAB 合并和导出：

```matlab
run('scripts/data/merge_mask_data.m')
run('scripts/data/merge_xixi_new_data.m')
run('scripts/data/process_and_export_data.m')
```

Python 预处理：

```bash
python scripts/data/preprocess_data.py
```

## Descriptive 拟合

当前 exploration 主流程固定为：

```text
single update
center observation initialization
predict first fixation
raw feature scale
expected observation
fixed sigma_prior = 5
```

单数据集分阶段拟合入口：

```bash
python scripts/descriptive/core/fit_subject_stages.py \
  --joblib-path data/processed/Yaya_mask_clean.joblib \
  --output-dir outputs/descriptive \
  --biases distance,switch,class,tree \
  --optimizer de_lbfgsb \
  --n-global-restarts 1 \
  --seed 1234
```

多 seed exploration 拟合入口：

```bash
python scripts/descriptive/core/fit_exploration_multiseed.py \
  --datasets Yaya_mask,eyeMovement_Yaya_20sessions,Xixi,Xixi_new \
  --biases distance,switch,class,tree \
  --n-seeds 200 \
  --max-workers 100
```

当前仍可变的 exploration 选项主要是：

```text
enabled biases: distance, side, switch, class, tree
forgetting: on/off
exploration_policy: direct / lookahead_focal
lookahead_objective: expected_reward / sigma_confidence
fixed_beta_u
fixed_gamma_obs
sigma_max_cap
bound_preset
```

## 诊断图

单个 fit 诊断：

```bash
python scripts/descriptive/core/plot_diagnostics.py \
  --file-prefixes Yaya_mask,eyeMovement_Yaya_20sessions,Xixi,Xixi_new \
  --output-dir outputs/descriptive \
  --figs-dir figures/descriptive \
  --biases distance,switch,class,tree \
  --optimizer de_lbfgsb \
  --fit-seed 1234
```

多 seed 诊断：

```bash
python scripts/descriptive/core/plot_exploration_multiseed_analysis.py
```

## 观测噪声

当前 descriptive model 使用 additive-power endpoint 参数化：

```text
sigma(d) = sigma_min + (sigma_max - sigma_min) * (d / dmax)^gamma
```

内部优化 `log_sigma_min`、`sigma_max_frac` 和 `gamma`，由参数转换保证：

```text
0 < sigma_min <= sigma_max <= sigma_max_cap
```

## 测试

```bash
PYTHONPATH=src python -m unittest discover -s tests -p "test_*.py" -q
```

修改 belief update、参数边界、loss、任务几何或输出 schema 时，必须同步更新数值测试与脚本级 smoke test。
