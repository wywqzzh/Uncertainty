# Value-Uncertainty 猴子探索模型

本仓库当前只维护用于拟合猴子行为的 **descriptive model**。早期 optimal-agent 代码、脚本、测试和文档已经归档到：

```text
archived_optimal_agent/20260903_optimal_agent_archive/
```

## 目录结构

```text
data/
  raw/                         # 原始 MATLAB 数据
  processed/                   # Python 直接生成的 <dataset>.joblib

src/uncertainty/
  model/                       # Gaussian 模型生成、拟合与模拟
  categorical/                 # 六类别 belief 模型生成、拟合与模拟
  plotting/                    # 可复用绘图计算与 panel
  paths.py                     # 全仓库规范路径
  outputs.py                   # descriptive-fit schema 与文件名
  task/                        # 任务几何、节点编号、合法路径

scripts/
  data/process_dataset.py      # MAT 合并、清洗并直接生成 joblib
  descriptive/core/            # 主拟合与诊断入口
  descriptive/predict_single/  # 当前 predict-single 实验入口
  descriptive/categorical/     # categorical 正则拟合、诊断及 gamma 验证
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
python -m pip install numpy pandas scipy h5py joblib matplotlib numba pyyaml
```

可选优化器：

```bash
python -m pip install cma
```

## 数据流水线

```bash
python scripts/data/process_dataset.py all
python scripts/data/process_dataset.py Xixi_mask_8
```

支持的数据集为 `Xixi5`、`Xixi15`、`Yaya20`、`Yaya_mask_3` 和
`Xixi_mask_8`。单文件与多 session 目录使用同一个入口，结果直接写入
`data/processed/<dataset>.joblib`。

## Categorical 主流程

当前 categorical 主配置为 `scripts/descriptive/categorical_exploration.yaml`：
六类别 belief、归一化熵 uncertainty、全部 bias、gamma 范围 `[0.05, 100]`，
正则系数 `gamma_lambda=0.01`。优化目标为 `NLL + 预测数 * gamma_lambda * gamma`。

```bash
python scripts/descriptive/categorical/fit_multiseed.py \
  --datasets Xixi_mask_8_mask-20 --n-seeds 200 --max-workers 200
python scripts/descriptive/categorical/plot_diagnostics.py \
  --datasets Xixi_mask_8_mask-20
```

结果与四张诊断图分别位于 `exploration/categorical_uniform_gamma100_reg001/data/`
和 `exploration/categorical_uniform_gamma100_reg001/figs/`。当前保留200份结果，
绘图按优化目标的首个显著跳跃选择优质 seed。已有匹配结果会跳过，修改配置应
使用独立输出目录。

多 gamma 验证单独保留：`categorical_gamma_profile.yaml` 不加正则，
`fit_gamma_profile.py` 每个 gamma 固定后拟合其余参数，`plot_gamma_profile.py`
与 `plot_gamma_penalty.py` 分别分析 profile 和惩罚敏感性。900份数据与相关图
位于 `exploration/categorical_gamma_profile/`。距离函数分析脚本
`scripts/analysis/plot_categorical_gamma_distances.py` 也输出到该目录的 `figs/`。

数学和配置说明见 [categorical 模型文档](docs/categorical_exploration_model.md)。

## Gaussian Descriptive 拟合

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
python scripts/descriptive/core/fit_multiseed.py \
  --datasets Yaya_mask_3 \
  --n-seeds 1 \
  --max-workers 1
```

多 seed exploration 拟合入口：

```bash
python scripts/descriptive/core/fit_multiseed.py \
  --datasets Xixi5 Xixi15 Yaya20 Yaya_mask_3 Xixi_mask_8 \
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
python scripts/descriptive/core/plot_single_fit_diagnostics.py \
  --file-prefixes Xixi5,Xixi15,Yaya20,Yaya_mask_3,Xixi_mask_8 \
  --output-dir outputs/descriptive \
  --figs-dir figures/descriptive \
  --biases distance,switch,class,tree \
  --optimizer de_lbfgsb \
  --fit-seed 1234
```

多 seed 诊断：

```bash
python scripts/descriptive/core/multiseed_analysis.py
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
