# 正式拟合

每个模型有六份拟合。每只猴子的 No mask 和 c=1 分别单独拟合，0.25、0.125、0.0625 三个条件联合拟合，记为 `low`。模型目录下直接按猴子和组别查找，例如 `belief_search/xixi_low/fit.joblib`。

| 路径 | 内容 |
|---|---|
| `tree_history/<猴子>_<组>/fit.joblib` | Tree＋History 的参数、协方差、划分和验证指标 |
| `belief_search/<猴子>_<组>/fit.joblib` | 信念引导搜索模型的最优权重、训练历史、配置、划分和验证指标 |
| `belief_search/<猴子>_<组>/last.pt` | 训练结束时的状态 |
| `belief_search/<猴子>_<组>/training.log` | 训练日志 |
| `belief_search/<猴子>_<组>/validation_<数据集>.joblib` | 各条件的验证预测 |
| `hybrid/<猴子>_<组>/` | 混合基线的最佳权重、完整训练状态、日志和逐条件验证缓存，与主模型同格式 |
| `epoch1000/` | Hybrid 续训前的完整拟合及当时的验证汇总 |
| `validation.csv` | 三模型逐条件验证结果，`hybrid_best_epoch` 与主模型的 `best_epoch` 分别选取 |

主模型训练 1,000 轮，Hybrid 训练 2,000 轮。两者都在各自训练全程内选取验证综合 NLL 最低的权重。

在项目根目录执行 `python scripts/fit_formal.py --verify-only` 可只读核对三模型的训练划分、输入指纹、参数和验证预测。去掉 `--verify-only` 将训练缺失的组并更新汇总。

`tree_transition_*`、`hybrid_transition_*` 和 `belief_search_transition_*` 都从第二眼开始，按实际历史预测下一眼。去重后排除当前位置，在其余 13 个节点上重新归一化。NLL 为每次转移的平均负对数概率。`belief_search_fixation_*` 和 `hybrid_fixation_*` 均包含首眼。主模型保留全部 14 个候选，混合基线从第二眼起排除当前位置。树模型不预测停止和路径选择。

## 其他训练命令

[实验注册表](../../configs/experiments/registry.yaml)记录各模型及历史归档。新训练的模型 1、2、3、4–6 分别写入本目录下的 `baseline/`、`diffusion/`、`posterior/` 和 `standard/`。模型 7–16 中，信念引导搜索模型使用 `belief_search/`，其余使用 `model<编号>/<猴子>_<组>/`。自定义输出目录沿用原有层级，以便续训。

通用验证和模拟命令默认读取原有归档。示例命令读取本目录下的信念引导搜索模型（实验编号 15）。

```bash
python scripts/evaluate.py --model-id 15 --input data/fits
```

独立模拟默认写入 `simulation/<编号>/<数据集>/`。本目录只将说明文档纳入 Git。
