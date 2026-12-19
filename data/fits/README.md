# 正式拟合

主模型、Hybrid 和 History Choice 各有六份拟合。每只猴子的 No mask 和 c=1 分别单独拟合，0.25、0.125、0.0625 三个条件联合拟合，记为 `low`。模型目录下直接按猴子和组别查找，例如 `belief_search/xixi_low/fit.joblib`。

| 路径 | 内容 |
|---|---|
| `belief_search/<猴子>_<组>/fit.joblib` | 信念引导搜索模型的最优权重、训练历史、配置、划分和验证指标 |
| `belief_search/<猴子>_<组>/last.pt` | 训练结束时的状态 |
| `belief_search/<猴子>_<组>/training.log` | 训练日志 |
| `belief_search/<猴子>_<组>/validation_<数据集>.joblib` | 各条件的验证预测 |
| `hybrid/<猴子>_<组>/` | 混合基线的最佳权重、完整训练状态、日志和逐条件验证缓存，与主模型同格式 |
| `history_choice/<猴子>_<组>/fit.joblib` | 单独拟合选择的注视历史基线，含六个参数、各初值结果、划分、指纹和验证集逐试次预测 |
| `history_stop/<数据集>/fit.joblib` | 每个条件独立拟合的六参数停止基线、验证集逐状态预测、划分和输入指纹 |
| `belief_search_no_stop/<猴子>_<组>/seed_<种子>/fit.joblib` | 无 STOP 补充模型，主种子六份，两个重复种子共八份 |
| `validation.csv` | 既有验证汇总保留历史列。新汇总仅含主模型与 Hybrid，各自独立选轮 |

主模型训练 1,000 轮，Hybrid 训练 2,000 轮。两者都在各自训练全程内选取验证综合 NLL 最低的权重。

在项目根目录执行 `python scripts/fit/step6_verify_model_fits.py --all --replay` 可只读核对主模型和 Hybrid 的训练划分、输入指纹、参数和验证预测。需要写入新汇总时显式加 `--write-summary`。五组拟合命令见[拟合说明](../../scripts/fit/README.md)。

`hybrid_transition_*` 和 `belief_search_transition_*` 都从第二眼开始，按实际历史预测下一眼。去重后排除当前位置，在其余 13 个节点上重新归一化。NLL 为每次转移的平均负对数概率。`belief_search_fixation_*` 和 `hybrid_fixation_*` 均包含首眼。主模型保留全部 14 个候选，混合基线从第二眼起排除当前位置。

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
python scripts/fit/step3_fit_history_choice.py
python scripts/fit/step3_fit_history_choice.py --verify-only
```

两条命令分别拟合缺失组和只读核对。参数表与验证表在 `history_choice/` 下。模型比较使用[图 3](../../docs/图片说明.md#fig3)的配对分析。


## 仅用注视历史预测停止

History STOP 在两只猴子各五个条件下分别拟合，共 10 份结果。每个决策点只读取已完成的注视前缀，不使用奖励信息。

\[
\mathrm{logit}\,P_t(\mathrm{stop}) =
b+\beta_t t+\beta_K K_t+\beta_L L_t+\beta_M M_t+\beta_{LR}L_tR_t,
\qquad \beta_t,\beta_K,\beta_M\ge 0.
\]

\(t\) 为已完成的注视次数，\(K_t\) 为三个节点均已访问的路径数，不要求顺序或连续访问。\(L_t\) 表示当前位于第一层，\(L_t R_t\) 表示正在回访第一层节点。\(M_t=\max(0,\max_j n_{t,j}-1)\) 为各节点的最大回访次数，访问新节点不会重置。初始状态只有截距。

每个试次在终点前标为继续，在终点标为停止，零注视试次只有起始停止。训练最小化逐试次平均的完整停止时刻 NLL，加上按原始特征尺度计算的 \(10^{-4}\sum_{k\ne b}\beta_k^2/2\)。验证指标不含惩罚。

~~~bash
python scripts/fit/step4_fit_history_stop.py
python scripts/fit/step4_fit_history_stop.py --verify-only
~~~

两条命令分别拟合缺失条件和只读核对。参数和验证指标保存在 `history_stop/{parameters,validation}.csv`。

ROC-AUC 比较全部有效停止和继续状态。I/D AUC（数据字段 `same_step_auc`）只比较已完成注视次数相同的状态，按可比较的样本对数加权，并列计半分。图 3b 与图 3 的配对检验均读取上述正式拟合。

## 其他训练命令

模型 1、2、12 通过[统一训练入口](../../scripts/README.md)选择性重拟合。新训练分别写入 `baseline/`、`diffusion/` 和 `model12/`，正式比较不读取这三个目录。本目录只将说明文档纳入 Git。
