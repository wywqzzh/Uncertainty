# 期望更新模型与采样更新模型

两个模型都用路径均值与熵预测选择，并联合拟合注视、停止和选择。名称按信念更新方式区分。两个模型的观测核约束和 STOP 规则也有差异，因此模型间的表现差异不能单独归因于采样。

| 模型与图例 | 信念更新 | Mask 的 STOP 参数 | 完整拟合位置 |
|---|---|---|---|
| 期望更新模型（Expected update） | 按观测概率对各观测对应的后验加权平均 | 共享偏置和两项确定性权重 | `exploration/bayesian_dynamic_decision_choice_confirmation_standard/{xixi,yaya}/{mask,no_mask}/path_entropy/` |
| 采样更新模型（Sampled update） | 每眼为每个节点采样一次观测，用该观测更新后验 | 各条件独立估计偏置、两项确定性权重和注视次数系数 | `exploration/tree_history_search_joint_gaze_stop_choice/k1_m1_stop_history/low_contrast_joint/seed1234/{xixi,yaya}/{no_mask,c1,mask}/` |

代码和数据表中沿用原标识。期望更新模型对应原路径均值−熵模型 `path_entropy`，采样更新模型对应 `A3`。

Xixi 使用四个 BHV 条件和 Xixi5，Yaya 使用四个 MVB 条件和 Yaya20。期望更新模型仍将四个 Mask 条件联合拟合，No mask 单独拟合。采样更新模型对每只猴子保留三份拟合，No mask 和 contrast 1 各自独立，三个低 contrast 联合拟合。Yaya Mask 沿用 `reveal_radius=2.4` 的筛选。采样更新模型复用期望更新模型的训练与验证 trial 划分，从随机初值拟合全部参数。

每个采样更新模型的结果目录包含最优权重和训练历史 `fit.joblib`、末轮状态 `last.pt`、逐 trial 的验证预测 `validation/`。No mask 只有一组 STOP 系数。Yaya No mask 保留最初拟合的原始文件，`a3_state` 在加载时把该文件中的标量参数映射到唯一的条件，磁盘上的值和数据格式保持不变。

## 采样更新模型的观测与注视

每次从中心开始观察，按真实注视历史更新。每眼对每个节点抽取一个六分类观测。
给定节点真实奖励 $v$、注视点与节点的欧氏距离 $d$ 和最大距离 $D$，观测核为

$$
g_c(d)=a_{far}+(1-a_{far})(1-d/D)^{\gamma_c},\qquad
Q_c(o\mid v,d)=g_c(d)\mathbf 1[o=v]+(1-g_c(d))/6.
$$

固定 $q_{near}=1$。四个 mask 条件固定 $a_{far}=0$，各自学习 $\gamma_c$。三个低 contrast 共享记忆保持率 $r$ 和 43→14 读出。
No mask 学习 $a_{far}$。
初始信念是均匀分布 $U$。每次观测后按六个奖励值归一化

$$
b_{t,j}(v)\propto [r b_{t-1,j}(v)+(1-r)U(v)]Q_c(o_{t,j}\mid v,d_{t,j}).
$$

注视读出使用 14 个归一化均值 $(\mu-3.5)/2.5$、14 个归一化节点熵和 15 维当前位置 one-hot，线性映射后用 softmax 预测下一眼。
每眼对每个节点采样一次（$K=1$），每条 trial 训练时使用一条感知链（$M=1$）。验证时用多条链估计预测概率。

## 选择与停止

每条路径的总奖励分布由三个节点的六类概率卷积得到，支持集为 3 到 18。路径均值记为 $\mu_{tp}$，节点熵 $H_{tj}$ 和路径熵 $H_{tp}$ 分别按 $\log 6$ 和 $\log 16$ 归一化。两个模型都由路径均值与熵确定选择概率。采样更新模型使用正系数 $\alpha,\lambda$。

$$
P(p\mid \mathrm{stop},b_t)=\operatorname{softmax}_p\left[
\alpha\frac{\mu_{tp}-10.5}{7.5}-\lambda H_{tp}\right].
$$

令 $\pi_t$ 为当前状态预测的下一眼分布。两项确定性只使用当前 belief 和策略，终点也计算该策略。

$$
C^N_t=\sum_{j=1}^{14}\pi_t(j)(1-H_{tj}),\qquad
C^P_t=1-\min_{p=1,\dots,8}H_{tp}.
$$

采样更新模型以已完成的有效注视次数 $t$ 计算各条件的停止概率。中心观察后 $t=0$。

$$
h_{t,c}=\sigma\left[b_c+\eta_{N,c}(C^N_t-0.5)+\eta_{P,c}(C^P_t-0.5)+\beta_c t\right].
$$

三个低 contrast 共用注视、选择和记忆参数，分别学习 $\gamma_c$ 与四个 STOP 系数。各条件 STOP 初值相同，两个确定性权重为正，时间系数从零开始，符号自由。

| 每只猴子的拟合目录 | 条件 | 自由参数量 |
|---|---|---:|
| `no_mask/` | No mask | 625 |
| `c1/` | 1 | 624 |
| `mask/` | 0.25、0.125、0.0625 联合 | 634 |

每只猴子共有 1,883 个参数。联合部分共享 616 个注视参数、一个记忆保持率和两个选择权重，另有每个条件的 5 个参数。

## 单链训练

STOP 梯度经预测注视概率回传。给定真实注视 $s_{1:T}$ 和选择 $y$，每个 trial 的单链训练损失为

$$
L=-\sum_{t<T}\left[\frac{\log\pi_t(s_{t+1})}{\bar T_c}+\log(1-h_t)\right]
  -\log h_T-\log\pi^{choice}_T(y).
$$

同一状态的两个决策项共享截至该状态的观测得分。对照基线也计入 STOP，用于降低离散采样梯度方差。
零次注视时只计算中心观察后的 STOP 和选择。padding 不贡献损失或梯度。按条件等权平均，不对 STOP 类别加权。

### 验证条件概率

验证通过多条独立回放链积分。各链 $m$ 初始等权，预测 STOP 时仅使用此前实际发生的事件，

$$
w_{tm}\propto\prod_{k<t}(1-h_{km})\,\pi_{km}(s_{k+1}),\qquad \sum_m w_{tm}=1.
$$

这里使用未按注视次数缩放的似然。当前停止概率为 $\sum_m w_{tm}h_{tm}$。
给定 Continue，按 $w_{tm}(1-h_{tm})$ 重新归一化混合下一眼概率。
给定 STOP，按 $w_{Tm}h_{Tm}$ 重新归一化混合终点选择概率。真实下一眼和选择均不参与各自的预测权重。

第 1 轮和每 5 轮用固定的 64 条链验证，按条件等权的注视 NLL/注视、
完整停止时刻 NLL/trial、选择 NLL/trial 三项之和选轮。最终用另外两组各 1,024 条链合并复核，保留验证预测与末轮可恢复状态。
整体 STOP 准确率覆盖所有 $T+1$ 个有效决策点，终点 STOP 准确率只统计 $t=T$。

## 采样更新模型的结果与复核

两只猴子的六份拟合统一保存在 `exploration/tree_history_search_joint_gaze_stop_choice/k1_m1_stop_history/low_contrast_joint/seed1234/`。每份拟合的 `validation/{dataset}/` 存放验证预测 `predictions.joblib` 与注视次数模拟 `counts.npz`。训练日志在 `logs/`，其中 `xixi.jsonl` 和 `yaya.jsonl` 对应低 contrast 联合拟合。

- `summary/validation.csv` 保存十个条件的验证指标和权重路径。三个低 contrast 引用同一只猴子的同一份权重。每个条件的分数为每次注视 NLL、每条 trial 的停止时刻 NLL 和选择 NLL 之和。
- `summary/parameters.csv` 保存观测、记忆、选择和停止参数。`q1` 是相距一条树枝时正确观测奖励的概率。`summary/fixation_readout.csv` 中每个候选注视点对应一个偏置和 43 个输入权重。低 contrast 的共享权重按条件列出，在 `fixation_weights` 图里只显示一次。
- `summary/` 的 `accuracy`、`fixation_counts`、`observation_qd` 和 `fixation_weights` 只展示当前采样更新模型。注视次数分布还包含真实行为，每条验证任务模拟 128 次，seed 1234，最多注视 30 次。图中合并右尾，`count_tv` 以未合并的完整分布计算。
- `summary_xixi/` 和 `summary_yaya/` 用同一批验证任务比较期望更新模型和当前采样更新模型。`*_counts.npz` 保存期望更新模型的模拟。条件停止概率的分母是所有到达当前注视次数的 trial。`paired_stop.csv` 为采样更新模型减去期望更新模型的停止时刻 NLL，按条件内 trial 配对重采样 10,000 次得到描述性 95% 区间。Mask 平均对四个条件等权。

在项目根目录运行以下命令可直接从验证表重画。移除 `--plot-only` 可在 CUDA 上逐条核对验证预测和闭环模拟，不执行训练、不读取 TEST。

```bash
export PYTHONPATH=src:.
python -m scripts.descriptive.tree_history_search.report_low_joint --plot-only
python -m unittest discover -s scripts/descriptive/tree_history_search -p 'test_*.py'
```

训练入口为 `python -m scripts.descriptive.tree_history_search.fit_stop_a3`。使用 `--monkey xixi` 或 `--monkey yaya`，按表内顺序选择 `--scope no_mask`、`--scope mask --contrast 1` 或 `--scope mask --low-joint`。默认拒绝覆盖已有结果。seed 1234 从头随机初始化，低 contrast 按原顺序抽取四个衰减初值并保留后三个。每次更新每个条件取 128 条训练 trial，等权合并梯度。每 25 轮保存断点，1,000 轮中按本组条件的等权平均验证分数选择同一轮权重。

### 从 1,000 轮继续至 2,000 轮

原目录 `seed1234/` 保持不变。续训结果放在同级的 `seed1234_epoch2000/`，沿用同样的三组划分。每组从原 `last.pt` 的第 1,000 轮末态继承参数、Adam 动量和步数、批次与观测随机数状态。历史、验证最优分数和对应权重一起保留，在第 1 到 2,000 轮的所有验证点中选轮。新增日志只记录恢复位置和后续验证点，完整历史保存在 `fit.joblib`。Yaya No mask 的旧标量次数权重及两个 Adam 动量转换为长度 1 的向量。

以下为一组续训和六组完成后的汇总命令。其他组沿用上面的猴子和分组参数。中断时以 `--resume` 替代 `--extend-from` 及其路径，从新输出目录的 `progress.pt` 继续。

```bash
export PYTHONPATH=src:.
base=exploration/tree_history_search_joint_gaze_stop_choice/k1_m1_stop_history/low_contrast_joint
python -m scripts.descriptive.tree_history_search.fit_stop_a3 --monkey xixi --scope mask --low-joint --epochs 2000 --extend-from "$base/seed1234" --output "$base/seed1234_epoch2000"
python -m scripts.descriptive.tree_history_search.report_low_joint --fits "$base/seed1234_epoch2000"
```

## B＋History

每个条件分别拟合 `B[i,j] + beta @ history[t,j]`。当前节点外有 13 个候选，
每行固定编号最大的可选节点分数为零。168 个 B 参数和四个历史系数一起优化。
训练时对 B 的每个允许转移加 0.5 个伪计数，以平滑的节点对矩阵初始化 B，历史系数从零开始。

| 历史项 | 定义 |
| --- | --- |
| unvisited | 当前前缀尚未访问候选节点 |
| frontier | 候选未访问且其父节点已访问，中心 0 不计为已访问 |
| recency | 已访问候选为距最后一次访问的眼数倒数，未访问候选为 0 |
| coverage_switch | 候选在对侧时，取当前侧已访问的不同节点数除以 7，否则为 0 |

历史系数的标准误计入同时估计的 B。用包含 B 伪计数贡献的 Hessian 计算 session 聚类 sandwich 协方差，
再乘以 G/(G-1)。单 session 时以 trial 聚类。报告自由度 G-1 的双侧 Wald t 近似、未校正 95% 区间，
对十个条件的四项系数做 Holm 校正。联合 Wald F 检验对十个条件单独校正。
覆盖系数对应当前侧覆盖从 0 到 1，其他分数给定时每多覆盖一个节点使跨侧相对同侧的赔率乘以 exp(coefficient/7)。

`exploration/tree_history_search_pairwise/tables/fits.json` 保存十个条件的拟合参数和协方差。
历史项估计及联合检验见 `coefficients.csv` 和 `joint_tests.csv`，对应图为 `figures/history_coefficients`。
