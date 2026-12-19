# 最高期望路径的价值与不确定性

这项对照检验能否用路径信息替代 STOP 中的策略加权节点确定性。探索和选择沿用 Belief Search 的 43→14 读出和三层价值、熵权重。三个阶段的参数一起重新拟合。STOP 不读预测眼动策略或实际下一眼。

每个决策时刻（含第 0 步），按当前节点信念计算八条路径的期望奖励与总奖励分布。令 μ* 为期望奖励最大值，H* 为该路径奖励分布的熵除以 log(16)。并列最高时对所有与最大期望相差不超过 1e−10 的路径平均熵。令 Hmin 为八条路径中最小的归一化熵。这两项可以来自不同路径。

    logit P(STOP) = b + β t + η_P (0.5 − Hmin) + η_best (0.5 − H*) + η_V (μ* − 10.5) / 7.5

β ≥ 1e−6，两项熵权重取正，η_V 从 0 开始并投影到非负范围。最高期望路径身份按当前信念直接确定，对路径排名不做平滑。排序变化时熵项可能跳变。最高期望覆盖所有路径，包括未完整看过的路径。只使用真实前缀，不使用最终选择或未来注视。

每只猴子 No mask 和 c=1 分别拟合，三个低 contrast 联合拟合，STOP 参数按条件独立。沿用 seed 1234、原始训练和验证划分、单位损失权重、每 5 轮及首轮验证、每组训练 1,000 轮，按验证集综合 NLL 选轮。与 value_stop 使用相同初始数值，原节点项的初始权重用于最高期望路径的熵项。没有从其他模型的最优拟合热启动。

## 运行

在 BayesianBrain 环境和仓库根目录下执行。已有结果受到覆盖保护。中断的单个任务可按原参数追加 --resume。

```bash
export PYTHONPATH=src:. MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest tests.training.test_best_path_stop
python -m scripts.legacy.best_path_stop.fit xixi low --smoke-test
printf '%s\n' 'xixi low' 'yaya low' 'yaya no_mask' 'xixi c1' 'yaya c1' 'xixi no_mask' |
  xargs -P 3 -n 2 python -m scripts.legacy.best_path_stop.fit
python -m analysis.best_path_stop.compare
python -m analysis.best_path_stop.plot
```

## 验证结果

输出位于 exploration/best_path_stop/，各组拟合保存在 fits/。comparison/ 下的 validation.csv 列出三个版本的逐条件结果，summary.csv 对条件等权平均，weights.csv 保存新模型的各项系数。original 为正式主模型，value_stop 增加最高路径期望价值，best_path_stop 在后者中将策略加权节点项换成最高期望路径的熵。后两种模型参数数量相同。

验证前核对权重、数据指纹、划分和选轮记录，使用 PyTorch 回放新模型。fixation_top1 包括第一眼，transition_top1 排除首眼且只计合法转移。停止时刻 NLL 包含每个 trial 从第 0 步至终点的完整序列。I/D AUC 只比较相同步数的停止与继续，按可比对数加权。闭环模拟使用相同验证任务和种子，每个任务独立生成 128 条轨迹，记录平均注视次数与分布总变差距离 TV。两组参照的模拟统计取自 exploration/value_stop/comparison/closed_loop.csv。

paired_nll_intervals.csv 报告新模型减参照模型的差值区间，正数表示新模型损失更高。按猴子、Mask 与 No mask 分组做 5,000 次配对重采样，同一只猴子的四个 Mask 条件按 session 一起抽样。只有一个 session 标识的 No mask 按 trial 抽样。区间不包含随机初始化或选轮不确定性。未评估 TEST。
