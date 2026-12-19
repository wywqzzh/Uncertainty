# 图 2　信念如何引导树搜索

[完整图 PNG](../../figures/paper/figure2/figure2.png) · [矢量 PDF](../../figures/paper/figure2/figure2.pdf) · [可编辑 SVG](../../figures/paper/figure2/figure2.svg)

**同一组节点奖励信念能否预测猴子下一眼看哪里、何时停止和选哪条路径？** 图 a 展示搜索循环，b、c 说明观测如何改变信念，d 用真实测试试次检验行为预测。

## 英文图注草稿

**Figure 2 | A belief-guided model of visual search during planning.**
**a**, Observations update reward distributions over the 14 nodes. The model either continues by sampling a fixation or stops and selects a path.
**b**, Fitted probability of observing the correct reward category as a function of distance from gaze, divided by the maximum distance in the tree. The grey dashed line marks chance (1/6).
**c**, Model beliefs inferred from Xixi’s observed gaze on one trial at contrast 0.25. Rings mark gaze, shading indicates certainty (one minus normalized entropy), and numbers identify the three nodes on the chosen path. Histograms track the reward distribution at node 14.
**d**, Test performance given the observed fixation histories of Xixi (top) and Yaya (bottom). Left and right, top-1 (solid) and top-2 (dashed) accuracy for predicting the next fixation among 13 alternatives from the second fixation onwards and the final choice among eight paths, respectively. Middle, pooled ROC-AUC (solid) and integrated incident/dynamic AUC (I/D AUC, dashed) for stopping. The latter compares trials that stopped at each fixation count with those that continued at that count, weighting counts by the number of eligible pairs. Grey lines indicate chance (k/13 for fixations, 0.5 for both AUCs and k/8 for paths). Error bars denote pointwise 95% bootstrap intervals across sessions, or across trials for Xixi’s single-session no-mask data.

## 各 panel 的读法

| 图 | 内容 | 数据 |
|---|---|---|
| [a](../../figures/paper/figure2/a_model.png) | 注视、更新、继续或停止、选择路径。示意图中的柱形取自 c 的第二眼，紫色标出最终所选路径。 | [模型 15](../../configs/experiments/registry.yaml) |
| [b](../../figures/paper/figure2/b_observation.png) | 两只猴子各五条拟合曲线。低对比度条件高度重叠，线上标记沿横轴交错放置，保留原始函数值。 | [观测曲线](../../data/paper/figure2/b_observation.csv) |
| [c](../../figures/paper/figure2/c_belief_updates.png) | 从中心观察到第四次注视。每棵树表示 14 个节点的模型确定性，下方始终追踪同一个节点 14。 | [全部节点的六类分布](../../data/paper/figure2/c_node_beliefs.csv) |
| [d](../../figures/paper/figure2/d_test.png) | 上排为 Xixi，下排为 Yaya。左右两列显示下一眼和路径选择准确率，中列显示停止决策的 ROC-AUC 和 I/D AUC。灰线为随机水平。两排共用上排图例。 | [预测指标、样本对数和区间](../../data/paper/figure2/d_test.csv) |

### 模型与示例

采用[正式拟合](../../data/fits/README.md)中的模型 15。两只猴子分别拟合，No mask 与 c＝1 各自独立，另外三个低对比度条件联合拟合。更新前的遗忘将上一时刻的信念向均匀分布拉回。模型按观测概率对可能的贝叶斯后验求期望，再计算价值和熵。

- **观测**。设最大节点距离为 \(D\)，图 b 画的是 \(P(o=v\mid d,c)=[1+5(1-d/D)^{\gamma_c}]/6\)。固定端点使直接注视处的识别概率为 1。该曲线来自模型估计，未单独测量视觉识别率。
- **示例**。图 c 选用 Xixi 在 c＝0.25 的验证试次 2680。中心观察后依次注视 2、6、14、2，最后选择 2–6–14。该试次的[逐步决策概率](../../data/paper/figure2/c_trial_decisions.csv)保留供核查。

### 供 Methods 使用的决策公式

各项都取自第 \(t\) 次注视后的状态。令 \(v_j=(\mu_j-3.5)/2.5\) 为节点价值，\(H_j\) 为节点奖励熵除以 \(\log 6\)。三个节点的奖励分布卷积得到路径总奖励分布，其熵除以 \(\log 16\) 得到 \(H_p\)。

1. **探索**。中心与 14 个节点组成 15 维位置编码。将位置编码、14 个节点价值和 14 个节点熵拼成 \(x_t\)，经无偏置线性映射得到 \(\pi=\mathrm{softmax}(W x_t)\)，其中 \(W\) 为 \(14\times43\) 矩阵。若继续，按 \(\pi\) 抽取下一眼。
2. **停止**。\(C_N=\sum_j\pi_j(1-H_j)\) 使用预测分布，计算时尚未抽取下一眼。\(C_P=\max_p(1-H_p)\) 取八条路径中最高的确定性。停止概率为 \(\sigma[b_c+\eta_{N,c}(C_N-0.5)+\eta_{P,c}(C_P-0.5)+\beta_c t]\)，其中 \(t\) 是已完成的探索注视次数。
3. **选择**。路径 \(p\) 在第 \(d\) 层的节点为 \(j_d\)。令 \(S_p=\sum_{d=1}^3(\alpha_d v_{j_d}-\lambda_d H_{j_d})\)。同一深度的节点共享一对正权重。对八条完整路径的分数做一次 softmax，得到停止后的条件选择概率。

### 图 d 的预测指标与复现

图 d 使用 7,545 个真实测试试次。模型根据截至当前的真实注视历史作预测。左右两列中，实线表示猴子实际选择的选项在模型预测中排第一的比例，虚线表示该选项排在前两位的比例。验证集用于选择训练轮次，测试集用于报告预测表现。

- **下一眼**。从第二眼起，在排除当前位置后的 13 个节点中预测下一眼。分母为所有有效转移数。随机 Top 1 和 Top 2 分别为 1/13 和 2/13。
- **停止**。用 STOP 对数几率排序。ROC-AUC 汇集所有有效决策点，包括初始状态和真实终点。I/D AUC 为按注视次数整合的 incident/dynamic AUC。每个 \(t\) 只比较 \(T_i=t\) 与 \(T_j>t\) 的试次，两个分数都取自第 \(t\) 次注视后的状态。按 \(n_{T=t}n_{T>t}\) 加权各步 AUC，没有可比较样本对的步数权重为零。两种指标均对同分样本对计半分，随机水平为 0.5。模型仍可使用时间，匹配的是注视次数，实际经过的毫秒数可能不同。
- **路径选择**。在每个试次实际停止时，按模型的选择概率对八条路径排序，核对猴子实际所选路径的排名。即使模型在该步预测继续，仍计入路径预测。

路径预测以猴子实际选择的单条路径为目标，随机 Top 1 和 Top 2 分别为 1/8 和 2/8，奖励并列不影响该基线。

每个条件按 session 有放回重采样 10,000 次，Xixi No mask 按试次重采样。误差条为逐点 95% bootstrap 区间，固定模型参数。随机水平为理论值，不计算误差条。

在项目根目录的 BayesianBrain 环境中运行

~~~bash
PYTHONPATH=src:. python -m scripts.figure2.panels
~~~

[统计脚本](../../scripts/figure2/measurements.py)核对正式参数、示例试次及[冻结测试结果](../../data/paper/figure2/d_test.csv)中的权重轮次和数据指纹。重绘不重新运行测试评估。[停止指标](../../scripts/shared/stop_auc.py)与图 3b 共用。[绘图脚本](../../scripts/figure2/panels.py)输出合图和 a–d 单图，分别提供 PDF、SVG 和 PNG。

版式参考 [Nature 研究图规范](https://research-figure-guide.nature.com/figures/preparing-figures-our-specifications/) 和 [van Opheusden 等人的任务与模型示意图](https://ionatankuperwajs.github.io/documents/2023_vanOpheusden_Ma.pdf#page=2)。所有图形均由本项目的任务几何和模型结果绘制。
