# 最高路径期望奖励与停止

在正式 Belief Search 的 STOP logit 上增加一项。每个条件有一个独立的非负系数，初值为 0，每步 Adam 更新后投影到非负区间。这样可检验“存在高价值选项时更愿意停止”的单向假设，不能检验反方向。

$$
V_t=\frac{\max_{p=1,\ldots,8}\sum_{j\in p}\sum_{r=1}^6 r b_{t,j}(r)-10.5}{7.5},
\qquad
\operatorname{logit}P_t(\mathrm{STOP})=b+\eta_N(C_N-.5)+\eta_P(C_P-.5)+\beta t+\eta_V V_t.
$$

每步重新选取期望值最大的路径，包括中心观察后的第 0 步。没有使用最终选择、客观最优路径、未来注视及真实终点作为模型输入。全参数联合训练，保留期望更新、三层权重 Choice、单位损失权重、seed 1234、原训练/验证划分、每 5 轮验证和 1,000 轮上限。每只猴子分 No mask、c=1 和三个低对比度联合组。结果独立保存在 exploration/value_stop/。

## 复现

在项目根目录、BayesianBrain 环境中执行。已有结果受覆盖保护，只有完整的中断记录可用 --resume。三进程并行。

```bash
export PYTHONPATH=src:. MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
printf '%s\n' 'yaya low' 'xixi low' 'yaya no_mask' 'xixi c1' 'yaya c1' 'xixi no_mask' |
  xargs -P 3 -n 2 python -m scripts.legacy.value_stop.fit
python -m analysis.value_stop.compare
python -m analysis.value_stop.plot
# 先检查验证结果，再运行机制分析
python -m analysis.value_stop.diagnose
```

## 口径

- comparison/validation.csv 包含两个模型的逐条件验证结果。transition 排除首眼并对合法目标重归一化，fixation 包含首眼。综合分数由每眼的 fixation NLL、每 trial 的完整停止时刻 NLL、每 trial 的选择 NLL 相加得到。比较时 10 个条件等权。changes.csv 为新减原。
- paired_nll_intervals.csv 用相同任务做 5,000 次配对 bootstrap。同一猴子的 mask 条件一起重采样 session。No mask 单独重采样，Xixi 只有一个 session 标识，改用 trial。区间以已选中的两个模型为条件，不包含重新训练和选轮的不确定性。
- crossings.csv 将每个真实前缀的 STOP 概率与 0.5 比较。early 指真实停止前至少一次越界，below 指真实停止时未达阈值，两者可以重叠。at_stop 指首次越界正好发生在终点。内部是概率决策，并不强制首次越界。跨 trial 汇总按 trial 数加权，区别于验证准确率表。
- terminal_by_length.csv 和 length_effect.csv 复现先前的长度诊断。合并训练与验证，按每个确切长度统计终点平均 log odds。图和斜率保留至少 50 条且长度大于 0 的组，按 trial 数加权。斜率仅描述不同长度组的差别。
- closed_loop.csv 与正式模拟对齐验证任务和随机种子，每个任务自主模拟 128 次，最多 128 眼。TV 是注视次数经验分布的总变差距离。全部输出均限训练和验证，不使用 TEST。
