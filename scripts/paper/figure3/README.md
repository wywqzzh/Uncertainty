# Fig.3：非DDM基准与联合F8-8的条件预测

比较原非DDM基准、joint F8-8无遗忘和有遗忘三个已有模型。十份数据使用完全相同的7545个合法TEST任务和原划分，Yaya mask限制reveal_radius=2.4。只回放固定参数，不拟合、不重新生成模拟、不修改阈值或选模。

```bash
conda activate BayesianBrain
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/paper/figure3/analyze.py
PYTHONPATH=src:. python scripts/paper/figure3/plot.py
PYTHONPATH=src:. python -m unittest discover -s tests -p 'test_paper_figure3.py'
```

| Panel | 布局和内容 |
|---|---|
| a | 2×2：列Xixi/Yaya，上行两个DDM，下行非DDM；第1–10次注视的Top1，至少20个trial，均匀参考1/14 |
| b | 2×1：上DDM、下非DDM；每轴两猴，五条件的整体STOP/continue准确率 |
| c | 2×1：上DDM、下非DDM；每轴两猴，以猴子实际所选路径为目标的Top1，参考1/8 |
| d | 4×1：DDM Xixi、DDM Yaya、非DDM Xixi、非DDM Yaya；第2–10次注视相对图2一阶模型的配对准确率增益 |
| e | 2×2：行Xixi/Yaya，左DDM、右非DDM；各条件实际距离上的观测函数q(d) |

主图183×270mm，仍只有a–e五个panel。条件颜色统一为灰No mask、蓝1、绿0.25、橙0.125、紫0.0625；圆Xixi、方Yaya。无遗忘DDM实线/实心，有遗忘DDM虚线/空心，非DDM点线/实心。图例在坐标内部，panel字母后不加图名。

## 数据与计算

- 两DDM直接读取原TEST回放。非DDM读取`data/bayesian_dynamic_decision/<dataset>/<dataset>_seed-1234.joblib`，从原参数在CPU回放同一TEST历史，逐项核对原总体和逐trial NLL、命中数及每步指标。原checkpoint不写入。
- 注视只统计实际存在的target，不计padding；零注视trial仅贡献一个终点STOP和choice。b的分母是所有有效state数sum(T+1)，不是balanced准确率或逐trial准确率的平均。
- c是对猴子实际选择的预测，不是最优路径选择率；后者属于图4e。阈值固定0.5，不在TEST上搜索。
- d只使用真实target第2–10次，真实上一节点相同。每trial差值为I(agent正确)−I(转移正确)，跨trial平均后乘100表示百分点；区间来自配对差值本身。图2转移checkpoint仅由TRAIN拟合，0.5伪计数、划分、TRAIN UID及逐trial事件/命中数均核对，不再次拟合。
- 预测区间为2000次session聚类bootstrap的95%百分位区间，seed1234；单存储session按trial重采样。同一trial/访问数的风险集、重复事件及不同模型身份保持不变，参数不确定性不在区间内。
- e使用各checkpoint的真实BHV距离，q(d)=1/6+(q_near−1/6)[a_far+(1−a_far)(1−d/d_max)^gamma]。不是belief、行为准确率、视觉角度或reveal_radius。y范围0–1.1，刻度止于1；只画参数点估计。DDM共享q_near/a_far且gamma按条件变化；非DDM三项观测参数均按条件独立拟合。

## 输出与范围

源表在`data/paper/figure3/`：`prediction_metrics.csv`、`prediction_trials.csv`、`fixation_steps.csv`、`fixation_gain.csv`、`fixation_gain_events.csv`及`observation.csv`含三个模型，`prediction_sources.json`记录输入hash与计算口径。原DDM均值/区间数值保持一致。

主图`figures/paper/figure3/figure3_model_and_prediction.{png,pdf,svg}`，单独panel位于`panels/`。Supplementary predictive_loss加入非DDM；deferred_panels中的架构、共享参数示意和历史trial示例仍只描述DDM，不当成非DDM架构。完整图注由`figures2_6/captions.py`同步生成。

非DDM按条件独立拟合；DDM跨五条件联合拟合，因此不能把结果差异全部归因于扩散机制。TEST已在此前开发中查看，只作探索性内部验证。原始数据、processed、拟合参数、完整自由模拟及图2/5/6不改。
