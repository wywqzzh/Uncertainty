# 路径置信阈值模型

这是独立候选 `PathConfidenceModel`，不替换现有非DDM、F8-8或A/B/C结果。它是贝叶斯置信阈值模型，不含Brownian扩散，也不向路径概率添加高斯噪声。

## 1. 精确路径概率

保留当前观测核和节点belief更新。对路径 (p=(a,b,c))，累计奖励为

\[
R_p=V_a+V_b+V_c\in\{3,\ldots,18\}.
\]

三个节点belief卷积得到16维路径奖励分布。决策使用的置信度为

\[
q_{t,p}=P(R_p\ge R_j\text{ for all }j\ne p\mid b_t).
\]

并列最优计入每条相关路径，所以一般有 \(\sum_pq_{t,p}\ge1\)，不能把它误当成已经归一化的路径选择分布。所有节点价值确定且八条路径奖励相同时，八个 \(q\) 都为1。

八条路径共享节点，不能把它们的奖励边缘分布相乘。实现先计算每个分支和左右两棵子树的最大累计奖励分布。给定当前路径的三个节点价值，竞争者分为互不重叠的三组：同一中间节点的另一叶子、同侧另一分支、对侧整棵子树。于是

\[
q_p=\sum_{i,j,k=1}^{6}
b_a(i)b_b(j)b_c(k)
F_{c'}(k)\,F_{Y}(j+k)\,F_{Z}(i+j+k),
\]

其中 \(Y\) 为同侧另一分支的最佳后续奖励，\(Z\) 为对侧子树的最佳完整路径奖励。路径与同侧竞争者共享的上游奖励在比较中抵消。

最大值的概率质量使用不相交事件计算：

\[
P(\max(X,Y)=k)=p_X(k)F_Y(k)+p_Y(k)F_X(k-1).
\]

这保留并列结果，避免相邻CDF相减的数值消减。仅对独立的子树应用该式。

## 2. STOP与choice

不对 \(Z\) 采样，直接取 \(Z_{t,p}=q_{t,p}\)。共享置信度产生两个读出：

\[
h_t=P(\mathrm{STOP}\mid b_t)
=\sigma\!\left(\frac{\max_pq_{t,p}-\theta}{\tau_s}\right),
\qquad
c_{t,p}=P(p\mid\mathrm{STOP},b_t)
=\operatorname{softmax}\!\left(\frac{q_t}{\tau_c}\right)_p.
\]

\(c\) 是对置信度进行读出的行为策略，不是精确贝叶斯最优路径后验。特别地，不把包含并列概率的 \(q\) 直接作为categorical参数。

\[
P(\mathrm{continue})=1-h_t,
\qquad P(\mathrm{STOP},p)=h_tc_{t,p},
\qquad (1-h_t)+\sum_ph_tc_{t,p}=1.
\]

阈值 \(\theta=\sigma(\mathrm{raw\_threshold})\)，两个温度分别为softplus(raw)。初值为0.8、0.1、0.1，均参与优化；跨trial、时刻、路径及联合拟合的contrast共享。温度控制读出的平滑程度，不是加在概率上的标准差。数值计算中使用logits及log-softmax，不先算概率再取log。

注视保持43→14线性。没有独立STOP/choice网络、时间项、DDM边界或额外证据累积器。历史信息保存在belief内；有遗忘时沿用观测前的 \(rb+(1-r)\mathrm{prior}\)。

## 3. 训练与模拟

真实trial在完成 \(T_i\) 次注视后停止、选择 \(y_i\)，其loss为

\[
\mathcal L=
-\frac{\sum_i\sum_{t<T_i}\log P(f_{i,t+1}\mid b_{i,t})}{M\bar T_{\mathrm{TRAIN}}}
-\frac1M\sum_i\left[
\sum_{t<T_i}\log(1-h_{i,t})+\log h_{i,T_i}+\log c_{i,T_i,y_i}
\right]
+0.01\operatorname{mean}(\gamma).
\]

保持完整停止时刻似然，不做类别平衡或margin。观测、遗忘、注视和置信度读出参数联合优化。只计算 \(t\le T_i\) 的路径置信度；padding不计入loss；零注视trial仍有初始STOP和choice项。

单数据集有遗忘623参数、无遗忘622；五条件联合有遗忘627、无遗忘626。联合拟合只让五个gamma按条件变化，其他参数共享，沿用五条件等权梯度和各自TRAIN平均注视次数。

`forward()`返回fixation、STOP、terminal choice logits及belief，形状与原模型相同。`decision_logits()`可直接用于现有 `simulate_trial()`。随机策略按STOP和choice概率采样；确定性策略取各categorical分布的argmax，STOP概率恰为0.5时沿用原模拟器的continue优先约定。达到 `max_fixations` 时强制choice，标记为上限截断，不冒充自主停止。

## 4. 入口与结果保护

入口目录为 `scripts/descriptive/bayesian_dynamic_decision/path_confidence/`。默认有遗忘；`--no-forgetting`可关闭。单数据集与五contrast联合拟合共用已有的等权训练循环，不调用扩散求解器。

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/path_confidence/fit.py --dataset Xixi_mask_bhv-c0.0625_dedup --device cuda --smoke-test
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/path_confidence/fit.py --group xixi_bhv --device cuda
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/path_confidence/benchmark.py --device cuda --group xixi_bhv
```

结果根目录独立为 `exploration/bayesian_dynamic_decision_path_confidence/`；内部按数据集/猴子和有无遗忘组织。schema为 `bayesian-dynamic-decision-path-confidence-v1`。旧结果仅提供配置与trial划分，新参数从头初始化；禁止将旧参数改名后当作新模型。正式拟合只加载TRAIN/VALIDATION，保存验证最佳参数与可恢复训练状态；不自动打开TEST。smoke仅使用每条件TRAIN/VALIDATION各8个trial、两轮训练，不保存结果。模型加载统一使用 `load_fitted_model()`，按schema及kind检查。

## 5. 正确性与效率

`tests/test_path_confidence.py`用每节点任意两个支持值的 \(2^{14}=16,384\) 个联合配置穷举，核对八条路径的置信度和16维奖励分布，并检查确定价值、并列、路径顺序、梯度、padding、零注视、手算loss、模拟回放和checkpoint往返。

计算无需遍历 \(6^{14}\) 配置：先在6/11/16类支持上卷积与递推最大值，再并行计算八条路径各216个三节点组合。常量索引、卷积矩阵和CDF矩阵作为buffer随模型移动。固定三角矩阵乘法替代CUDA上不支持确定性模式的cumsum；不用随机采样或原子scatter相加。路径奖励边缘分布仅在显式请求时计算，训练不重复构造。

测速使用float64，CPU单线程；GPU计时显式同步。`benchmark.py`可单独测128个belief state的前向/反向，以及五条件各128个TRAIN trial的完整前向/反向。估计epoch耗时不包括优化器、验证、存盘，不能当作完整拟合的实测耗时。

本次RTX4090测速：128个state前向/反向约3–6毫秒；Xixi五条件各128个trial的一次联合前向/反向约0.15–0.20秒，最近一次峰值已分配显存209MiB。估计每epoch纯训练4–6秒，未包含验证和存盘。70项相关测试通过，CPU/GPU五条件两轮smoke一致；临时目录中还验证了单条件保存、续训、加载及闭环模拟。smoke不打开真实TEST或留下正式拟合输出。

## 6. 与F8-8的同batch测速

`compare.py`固定Xixi c0.0625的128个TRAIN trial，包含869次有效注视、997个belief state；输入保持原TRAIN张量补齐后的19列宽度。两模型共用原DDM拟合后的belief及注视参数，先检查输出完全相同。新模型的阈值和温度仍为初值，此处仅比较计算效率。

使用RTX4090、float64、单CPU线程；每项预热5次，交替模型执行顺序，测量30次，每次前后同步GPU。表中为一次完整batch的中位数，包含belief更新、三个行为输出及loss。

| 模型 | 前向＋loss | 前向＋loss＋反向 |
| --- | ---: | ---: |
| 路径置信阈值 | 19.72 ms | 69.61 ms |
| F8-8训练网格193/48 | 90.03 ms | 219.00 ms |
| F8-8最终评估网格385/96 | 111.02 ms | 238.40 ms |

前向＋反向口径下，新模型分别快3.15倍、3.42倍；其四分位区间为64.98–80.85 ms，两个DDM分别为203.20–228.81、228.35–253.72 ms。增量峰值显存分别约160、1154、3983 MiB。这不包括数据读取、CPU→GPU传输、zero_grad及优化器step，不代表端到端完整拟合恰好按此比例加速。

未重新拟合、未读取TEST trial、未修改旧checkpoint；前后校验原checkpoint哈希。完整样本耗时、trial ID、环境、网格和哈希保存在新结果根目录的 `benchmarks/Xixi_mask_bhv-c0.0625_dedup_same_batch.json`。

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/path_confidence/compare.py --group xixi_bhv --device cuda --batch-size 128 --warmup 5 --repeats 30
```

## 7. Xixi五条件联合实验

用户已授权在Xixi5、c1、c0.25、c0.125、c0.0625上联合拟合、评估和画图。默认有遗忘，627参数；只按条件分别学习gamma，其余共享。seed1234，沿用原trial划分，batch128、Adam学习率0.001、最多1500轮、patience100，每5轮用全VALIDATION选模。该实验已完成。

`analyze.py`先在所有条件的VALIDATION检查概率归一化、直接公式与模型输出一致，以及batch128/64回放一致。通过后才评估TEST，缓存预测；后续重画直接复用预测，不重新选模。原DDM仅在TEST完成后作为对照读取，检查双方trial划分一致。

模拟使用全部合法配对任务，每个任务、每个seed生成一次完整序列。seed为1234、1235、1236，batch256、最多30次注视；三个seed不是三次拟合。`simulate_batch()`与原单trial接口采用相同belief和决策公式；同seed、输入顺序及batch大小可复现。达到上限强制choice，并单独记录truncated；次数分布保留截断质量，不删除难拟合的trial。模拟字段沿用处理后的DataFrame，替换注视、路径及奖励结果，不生成连续眼动轨迹或时长。

输出位于 `exploration/bayesian_dynamic_decision_path_confidence/xixi_bhv/forgetting/`：

- `joint_seed-1234.joblib`、`training_state.pt`和`fit.log`：最终选中参数、可恢复训练状态与日志。
- `data/<dataset>/`：TEST预测、路径置信度、三seed模拟DataFrame与截断标记、次数分布CSV。
- `figs/<dataset>/`：1.1预测与三类confusion、1.2 STOP概率/终点准确率、3.1次数分布、4.1六个真实历史的路径置信轨迹。
- `figs/summary/`：1.1训练曲线、1.2与原DDM的测试准确率、2.1五条件观测函数、3.1五条件真实/模拟次数分布。

轨迹只画每个trial实际存在的state，不在终止后延长或强行到达阈值。次数分布阴影表示三个模拟seed的最小至最大值，不是SEM或置信区间。模拟分布与真实分布各以本条件合法trial数为分母；不把三个seed当作三倍独立真实样本。

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/path_confidence/fit.py --group xixi_bhv --device cuda --max-epochs 1500 --patience 100
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/path_confidence/analyze.py --group xixi_bhv --device cuda --batch-size 256 --max-fixations 30 --seeds 1234 1235 1236
```

实验运行至1500轮上限，没有触发patience；选中1480轮，拟合耗时134.1分钟。五条件VALIDATION审查全部通过，最大概率误差4.44e-16；随后评估TEST，完成三seed共66,684条配对模拟及24张PNG。70项相关测试通过，原DDM checkpoint hash未变。

| 条件 | TEST注视top1 | 整体STOP top1 | 终点STOP top1 | choice top1 |
| --- | ---: | ---: | ---: | ---: |
| reference（Xixi5） | 62.48% | 74.45% | 8.48% | 83.26% |
| 1 | 58.25% | 85.63% | 3.70% | 41.54% |
| 0.25 | 58.67% | 86.66% | 4.17% | 35.19% |
| 0.125 | 59.01% | 86.77% | 4.44% | 26.94% |
| 0.0625 | 61.78% | 86.87% | 4.28% | 30.08% |

五条件等权平均为60.04%、84.07%、5.02%、43.40%，预测NLL为5.07550。新模型reference选择准确率高于原DDM，但四个mask条件的选择和全部条件终点STOP明显更差；不能依据计算速度替换原DDM。完整对照见 `test_metrics.csv`。

最终theta=0.97918，tau_s=0.14443，tau_c=0.45318，r=1，q_near=0.99999991，a_far=0.53764。gamma依reference/c1/c0.25/c0.125/c0.0625为0.52369、3.23908、4.70005、4.95815、4.96373。默认允许遗忘，但本次点估计落在r=1边界，不能将其描述为学到了明显遗忘。

模拟均值接近真实，但形状偏宽：五条件次数Wasserstein为0.95–1.21。以c0.0625为例，真实/模拟均值6.60/6.71，标准差2.27/3.51，>=10次注视的比例约9.90%/19.99%。各条件各seed的截断比例均低于0.04%；分布差异不能归因于30次上限。详见 `simulation_counts.csv` 与 `figs/summary/3.1_fixation_counts.png`。
