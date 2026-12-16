# 正式拟合

除逐条件拟合的 History STOP 外，以下模型各有六份拟合。每只猴子的 No mask 和 c=1 分别单独拟合，0.25、0.125、0.0625 三个条件联合拟合，记为 `low`。模型目录下直接按猴子和组别查找，例如 `belief_search/xixi_low/fit.joblib`。

| 路径 | 内容 |
|---|---|
| `tree_history/<猴子>_<组>/fit.joblib` | Tree＋History 的参数、协方差、划分和验证指标 |
| `belief_search/<猴子>_<组>/fit.joblib` | 信念引导搜索模型的最优权重、训练历史、配置、划分和验证指标 |
| `belief_search/<猴子>_<组>/last.pt` | 训练结束时的状态 |
| `belief_search/<猴子>_<组>/training.log` | 训练日志 |
| `belief_search/<猴子>_<组>/validation_<数据集>.joblib` | 各条件的验证预测 |
| `hybrid/<猴子>_<组>/` | 混合基线的最佳权重、完整训练状态、日志和逐条件验证缓存，与主模型同格式 |
| `history_choice/<猴子>_<组>/fit.joblib` | 单独拟合选择的注视历史基线，含六个参数、各初值结果、划分、指纹和验证集逐试次预测 |
| `history_stop/<数据集>/fit.joblib` | 每个条件独立拟合的六参数停止基线、验证集逐状态预测、划分和输入指纹 |
| `epoch1000/` | Hybrid 续训前的完整拟合及当时的验证汇总 |
| `validation.csv` | 三模型逐条件验证结果，`hybrid_best_epoch` 与主模型的 `best_epoch` 分别选取 |

主模型训练 1,000 轮，Hybrid 训练 2,000 轮。两者都在各自训练全程内选取验证综合 NLL 最低的权重。

在项目根目录执行 `python scripts/fit_formal.py --verify-only` 可只读核对三模型的训练划分、输入指纹、参数和验证预测。去掉 `--verify-only` 将训练缺失的组并更新汇总。

`tree_transition_*`、`hybrid_transition_*` 和 `belief_search_transition_*` 都从第二眼开始，按实际历史预测下一眼。去重后排除当前位置，在其余 13 个节点上重新归一化。NLL 为每次转移的平均负对数概率。`belief_search_fixation_*` 和 `hybrid_fixation_*` 均包含首眼。主模型保留全部 14 个候选，混合基线从第二眼起排除当前位置。树模型不预测停止和路径选择。

## 仅用注视历史预测选择

在实际停止时刻 \(T\)，令 \(M_{0,j}=0\)，按注视步更新
\(M_{t,j}=\lambda_{d(j)}M_{t-1,j}+\mathbf 1(f_t=j)\)。
八条路径的得分为 \(S_p=\sum_{d=1}^3 w_d M_{T,j_d}\)，用 softmax 计算选择概率。
预测只用真实注视序列和树结构。未访问节点的贡献为零，零注视试次八条路径等概率。
三个保持系数的数值范围为 \([10^{-8},1-10^{-8}]\)，三个权重可正可负，无路径偏置。

使用 L-BFGS-B 和解析梯度，八组初值中按训练集 Choice NLL 最小选解。单条件内试次等权，低对比度组三个条件的平均损失等权。
Top 1、Top 2 沿用正式路径编号稳定排序。`random_tie_top*` 给出并列时等概率打破平局的期望命中率。
比较表的 `limit_*` 将达到上界的保持系数替换为精确的 1，固定其他参数，核查微小折扣对并列的影响。

```bash
python scripts/fit_history_choice.py
python scripts/fit_history_choice.py --verify-only
PYTHONPATH=src:. python -m analysis.comparison.history_choice
```

前两个命令分别拟合缺失组和只读核对。参数表与验证表在 `history_choice/` 下。第三个命令与冻结的三阶段主模型核对同一批试次，生成 `history_choice/comparison.csv` 和 `figures/history_choice/validation.{png,pdf}`。此对照没有重新拟合主模型的选择参数。

## 仅用注视历史预测停止

History STOP 在两只猴子各五个条件下分别拟合，共 10 份结果。每个决策点只读取已完成的注视前缀，不使用奖励信息。

\[
\mathrm{logit}\,P_t(\mathrm{stop}) =
b+\beta_t t+\beta_K K_t+\beta_L L_t+\beta_M M_t+\beta_{LR}L_tR_t,
\qquad \beta_t,\beta_K,\beta_M\ge 0.
\]

\(t\) 为已完成的注视次数，\(K_t\) 为三个节点均已访问的路径数，不要求顺序或连续访问。\(L_t\) 表示当前位于第一层，\(L_t R_t\) 表示正在回访第一层节点。\(M_t=\max(0,\max_j n_{t,j}-1)\) 为各节点的最大回访次数，访问新节点不会重置。初始状态只有截距。

每个试次在终点前标为继续，在终点标为停止，零注视试次只有起始停止。训练最小化逐试次平均的完整停止时刻 NLL，加上按原始特征尺度计算的 \(10^{-4}\sum_{k\ne b}\beta_k^2/2\)。验证指标不含惩罚。Xixi No mask 存在准完全分离，正则项使数值解有限，解释单个系数时需谨慎。

~~~bash
python scripts/fit_history_stop.py
python scripts/fit_history_stop.py --verify-only
PYTHONPATH=src:. python -m analysis.comparison.history_stop
~~~

第一个命令只拟合缺失的条件，第二个命令只读核对拟合与数据。参数和验证指标保存在 `data/fits/history_stop/{parameters,validation}.csv`。第三个命令将同一批验证试次与信念模型配对，输出 `comparison.csv` 和 `figures/history_stop/validation.{png,pdf}`。NLL 差为历史模型减主模型，逐条件 95% 区间基于 10,000 次配对 session 重采样，Xixi No mask 按 trial 重采样。

ROC-AUC 比较全部有效停止和继续状态。I/D AUC（数据字段 `same_step_auc`）只比较已完成注视次数相同的状态，按可比较的样本对数加权，并列计半分。图 3b 与图 3 的配对检验均读取上述正式拟合。

## 其他训练命令

[实验注册表](../../configs/experiments/registry.yaml)记录各模型及历史归档。新训练的模型 1、2、3、4–6 分别写入本目录下的 `baseline/`、`diffusion/`、`posterior/` 和 `standard/`。模型 7–16 中，信念引导搜索模型使用 `belief_search/`，其余使用 `model<编号>/<猴子>_<组>/`。自定义输出目录沿用原有层级，以便续训。

通用验证和模拟命令默认读取原有归档。示例命令读取本目录下的信念引导搜索模型（实验编号 15）。

```bash
python scripts/evaluate.py --model-id 15 --input data/fits
```

独立模拟默认写入 `simulation/<编号>/<数据集>/`。本目录只将说明文档纳入 Git。
