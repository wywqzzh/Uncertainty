# Fig.4：真实行为与三个模型的完整自由模拟

比较原非DDM基准与joint F8-8无遗忘/有遗忘。模型自行决定首眼、后续注视、STOP和选择；不向策略提供真实长度、注视历史或选择。只复用已有随机模拟，不拟合或重新采样。

```bash
conda activate BayesianBrain
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/paper/figure4/analyze.py
PYTHONPATH=src:. python scripts/paper/figure4/plot.py
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 python scripts/paper/figure4/analyze.py --reward-residuals-only
PYTHONPATH=src:. python scripts/paper/figure4/plot.py --reward-residuals-only
PYTHONPATH=src:. python -m unittest discover -s tests -p 'test_paper_figure4.py'
```

| Panel | 内容 |
|---|---|
| a | 2×5次数PMF：行是猴子，列是No mask和四contrast；包含零次、完整尾部及截断 |
| b | 两猴各一轴，第1–15次注视的不同节点覆盖数，各source使用自身风险集 |
| c | 2×3：两猴的根下钻、中层下钻和跨侧概率，横轴六档当前节点奖励 |
| d | 两猴各一轴，完整访问路径的最高奖励与STOP概率，三档3–7、8–10、11–18 |
| e | 两猴各一轴，Top1和Top2保持叠加，横轴五条件，深/浅灰分别表示Top1/Top2 |

所有panel均显示三个模型：非DDM点线、无遗忘DDM实线、有遗忘DDM虚线，真实用散点。a–d五色依次灰No mask、蓝1、绿0.25、橙0.125、紫0.0625；圆Xixi、方Yaya。e不用颜色重复标contrast，保留同样模型线型。图例均在坐标内部，只有panel字母，图面不写方法说明。d和e各占整行，整图183×300mm，不拆Top1/Top2，不增加panel。

## 任务配对与分母

只使用原7545个合法TEST任务，Yaya mask为MVB且reveal_radius=2.4。非DDM沿用seed1234，每个DDM沿用1234/1235/1236，共52815条模型记录。同一模型每任务总权重1：非DDM每条1，DDM每条1/3。三次随机模拟不当成三倍独立生物trial。逐项核对原划分、UID和奖励一致。

原非DDM模拟位于`data/bayesian_dynamic_decision/<dataset>/simulation/`；DDM模拟位于原joint结果目录。上限均为30次，已有一条DDM模拟截断，非DDM TEST中没有达到上限的任务。截断保留在次数和选择质量统计中，不把上限强制终止当作自主STOP。

b各source按自身T>=k形成风险集；终点实际第k次访问仍贡献，不在停止后延伸。至少20个任务才显示。e按真实八路径奖励排名计算，包含所有并列：Top1为chosen_reward=max，Top2为chosen_reward>=第二大值，Top2包含Top1。不是预测猴子选择的准确率。

## 共同支持和误差

c的四类source×六奖励在同一stratum出现，匹配精确k、当前节点、首次/再次访问、当前侧覆盖。d的四类source×三奖励档共同匹配k、完整路径数、当前节点；只统计已有完整路径且k<30的状态。路径完整不要求连续或按顺序访问，也不等于准确获知。

目标权重只取真实state。加入非DDM后为四类source重新计算共同支持，因此c/d的真实和DDM条件均值可与旧版不同；这不是参数或模拟改变。共同支持以外不插值、不补0；至少20个匹配任务才画。Xixi No mask的d仍因无支持缺失。

误差为2000次配对session聚类bootstrap的95%百分位区间；只有一个保存session时按task抽样。重复seed和state保留原task/session身份；每次重采样重新共同剔除无支持stratum并归一化真实权重。原始表保留任务数、有效事件数、支持比例及有效bootstrap次数；不包含参数重拟合不确定性。

## c的补充差值图

`supplementary/reward_guidance_residuals`为同样2×3布局，显示真实−各模型的概率差（百分点），三种线型同主图。区间在同一组2000次配对bootstrap中先相减再求百分位，不能相减两模型的区间端点。

用总100000次相同重采样估计双侧百分位区间反演P值，最初2000次继续用于主图和补图区间：p=min(1,2*(1+min[次数(delta*<=0),次数(delta*>=0)])/(B_valid+1))。两尾包含0并列，+1修正避免P=0。

两猴×五条件×三指标×六奖励×三模型共540个候选，显示所需的n>=20且P有效的537项组成一个Holm家族。当前原始P<0.05共75项，校正后7项（无遗忘6、有遗忘1、非DDM0）。星号检验残差为0，不是模型间或奖励水平间的差异；无星不说明等价。

五个紧凑彩色星号行对应五条件；同一奖励从左到右为非DDM、无遗忘、有遗忘，左右偏移0.16，遗忘星空心。线和星的模型图例放在图内。区间未校正且bootstrap次数较少，带不跨0也可能无星。少session、有限尾部精度和固定参数限制解释。

统计在`freerun_reward_residuals.csv`，完整公式、输入hash、支持与家族范围在`freerun_reward_residuals_inference.json`。单独更新补图用上述`--reward-residuals-only`，不拟合或改变主表。

## 输出与解释边界

`data/paper/figure4/freerun_*.csv`保存四类source的统计、逐trial、逐state、支持和审计，`freerun_sources.json`记录输入SHA256和各模型seed。主图为`figures/paper/figure4/figure4_generative_behavior.{png,pdf,svg}`，单独panel在`panels/`。旧预测图保留在`supplementary/historical_prediction/`，不纳入当前主图。

非DDM每条件独立拟合，DDM共享五条件参数；结果差异不能单独归因于扩散机制。既有TEST已在开发中查看，本图是探索性内部检验；次数或覆盖相似不能证明完整机制。图内没有belief/DDM证据指标，也不与图2固定长度一阶模型直接排名。
