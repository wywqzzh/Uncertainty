# Exploration Bias 结构选择

## 固定模型

本实验只比较 fixation policy 中的 bias 结构。belief 更新及其他设置固定为：

```text
separate + center_observation + predict first
raw + expected + sigma_prior=5
fixed beta_u=70 + forgetting + direct policy
```

候选特征家族为 `side`、`switch`、`class`、`tree` 和几何 `distance`。
`class` 的三个系数作为一个家族共同启用或删除，因此共有 32 个结构。模型 ID
按 `s{0/1}-w{0/1}-c{0/1}-t{0/1}-d{0/1}` 编码。

四个数据集分别拟合参数，但最终选择一套共同结构。本实验使用全部 trial，
不划分训练集与测试集，因此结论是样本内结构比较，不表示样本外泛化性能。

## 优化与 Seed

所有结构共享由 `seed_root=20260717` 生成的 fit seeds。每个 seed 只运行一次
DE+L-BFGS-B，全局拟合进程内部为单线程。seed 只用于寻找优化盆地，不作为
独立行为样本。

正式拟合分三阶段：

1. 所有 32 个结构拟合 30 seeds。
2. aggregate prediction-BIC 差不超过 30、任一数据集差不超过 20、必要的
   tree/distance 配对结构，或 15 到 30 seeds 仍改善超过 2 NLL 的结构扩展到
   100 seeds。
3. aggregate prediction-BIC 差不超过 20、各数据集最优结构、必要配对结构，
   或 50 到 100 seeds 仍改善超过 2 NLL 的结构扩展到 200 seeds。

原 `exploration/01_predict_sep/forget` 结果等价于 `s1-w1-c1-t0-d1`。数值回归
确认中心化前后 probability、NLL 和 belief 轨迹一致后，该结果只读复用。

## BIC

每个结构和数据集使用所有有效 seeds 中最低的 NLL。主指标以每次 fixation
预测为样本单位：

\[
\mathrm{BIC}_{\mathrm{pred}}
=2\,\mathrm{NLL}_{\mathrm{best}}+k\log N_{\mathrm{pred}}
\]

敏感性指标以至少贡献一次 exploration prediction 的 trial 为样本单位：

\[
\mathrm{BIC}_{\mathrm{trial}}
=2\,\mathrm{NLL}_{\mathrm{best}}+k\log N_{\mathrm{informative\ trial}}
\]

统一结构分数是四个数据集 BIC 的和。首个显著 NLL 跳跃之前的 seeds 只用于
参数、accuracy、uncertainty 和 logit contribution 的稳定性分析；其平均 NLL
不是标准 BIC。

## 最终选择

先保留 aggregate prediction-BIC 差不超过 10 的结构。若其中存在 aggregate
trial-BIC 差不超过 10 的结构，再排除 trial-BIC 超出 10 的结构。剩余候选优先
选择自由参数更少者；参数数相同时依次比较 trial-BIC 和 prediction-BIC。

tree 与 distance 另作配对检查。若 admissible 集同时包含 tree-only 与
tree+distance，默认选择 tree-only；只有 tree+distance 在两种 BIC 下都领先
超过 10，才保留额外 distance。

Shapley contribution 使用完整 32 结构计算，正值表示该特征平均降低 BIC。
两两 interaction 是在其余三个特征的所有组合上平均的 BIC synergy。不同量纲
的参数不直接比较大小，稳定性使用 centered logit contribution RMS、跨 seed
标准差、参数边界命中率和相关性。

## 入口

拟合：

```bash
PYTHONPATH=src python scripts/descriptive/fit_bias_selection.py --stage smoke
PYTHONPATH=src python scripts/descriptive/fit_bias_selection.py --stage 30 --peak-rss-gib <measured>
PYTHONPATH=src python scripts/descriptive/fit_bias_selection.py --stage 100 --peak-rss-gib <measured>
PYTHONPATH=src python scripts/descriptive/fit_bias_selection.py --stage 200 --peak-rss-gib <measured>
```

分析：

```bash
PYTHONPATH=src python scripts/descriptive/plot_bias_selection.py --minimum-seeds 30
```

若需要真正的二维 conditional profile likelihood，而不只是多 seed 参数散点：

```bash
PYTHONPATH=src python scripts/descriptive/plot_bias_selection.py \
  --minimum-seeds 30 --profile-grid-size 7 --profile-maxiter 50 --profile-only
```

结果只写 joblib，图片只写 PNG；不生成 CSV、JSON、summary 或日志。

## 当前主模型与扩展边界复核

综合 CPD、BIC、核心数据集表现和参数稳定性后，当前主结构固定为
`s0-w1-c1-t1-d1`，即保留 `switch + class + tree + distance`，删除 `side`。
主模型沿用固定 `beta_u=70` 和 forgetting。

主模型使用同一组 100 个 seeds 重新拟合，并通过 `expanded_main` 仅扩大此前
可能贴边的范围：`sigma_min` 下界降至 0.0005，`gamma_obs` 改为 `[0.01,5]`，
`beta_switch` 改为 `[-10,10]`。运行入口为：

```bash
PYTHONPATH=src python scripts/descriptive/fit_exploration_multiseed.py \
  --datasets Yaya_mask,eyeMovement_Yaya_20sessions,Xixi,Xixi_new \
  --update-mode separate --initialization-mode center_observation \
  --first-fixation-mode predict --forgetting --fixed-beta-u 70 \
  --exploration-policy direct --biases switch,class,tree --distance \
  --bound-preset expanded_main --n-seeds 100 --seed-root 20260717 \
  --max-workers 120 --output-dir exploration/01_predict_sep/main/data
```

主模型诊断写入 `exploration/01_predict_sep/main/figs/`。通用诊断使用：

```bash
PYTHONPATH=src python scripts/descriptive/plot_exploration_multiseed_analysis.py \
  --input-dir exploration/01_predict_sep/main/data \
  --output-dir exploration/01_predict_sep/main/figs \
  --expected-count 100 --top-counts auto
```

旧边界与扩展边界的配对比较使用：

```bash
PYTHONPATH=src python scripts/descriptive/plot_main_model_bounds_analysis.py
```

## Predict-single 宽噪声 Bias 消融

在 `single + center_observation + predict first + raw + expected` 模型中，固定
`sigma_prior=5`、`gamma_obs=1`，使用 `sigma_min>=0.0001`、
`sigma_max<=200`，比较五个 bias 家族：`side`、`switch`、`class`、`tree`、
`distance`。`class` 的三个系数作为一个家族共同启用或删除。

实验包含七个结构：

- `none`：删除全部五个 bias；
- `all5`：启用全部五个 bias；
- `no_side`、`no_switch`、`no_class`、`no_tree`、`no_distance`：分别删除一个家族。
- `no_side_switch`：同时删除 side 与 switch，只保留 class、tree 和 distance。

每个结构在四个数据集上分别拟合相同的 200 个 fit seeds。全部结果统一写入
`exploration/02_predict_single/bias_ablation_gamma1_wide_noise/data/<model_id>/`。
统一入口为：

```bash
PYTHONPATH=src python scripts/descriptive/fit_predict_single_bias_ablation.py \
  --n-seeds 200 --seed-root 20260717 --max-workers 150
```
