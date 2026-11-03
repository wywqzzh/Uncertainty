# Fig.4：真实行为与完整自由模拟

读取已有joint F8-8无遗忘/有遗忘结果。模型自行生成首眼、后续注视、STOP和选择；不把真实长度或选择输入模拟。
不重新拟合、不重新生成模拟、不改变TEST；图内没有belief或DDM证据指标。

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
| a | 2×5次数PMF：行是猴子、列是No mask与四个contrast，保留零次和完整尾部 |
| b | 前15次注视的不同节点覆盖数；每个source按自身T≥k组成风险集，不强制匹配真实长度 |
| c | 六奖励水平对应根→直接子节点、中层→直接子节点、跨侧概率；2×3轴 |
| d | 已完整访问路径的最高奖励3–7/8–10/11–18与STOP率；仅已完成至少一条路径的状态 |
| e | 每猴一轴，同图叠加Top1/Top2选择率，包含并列；横轴五条件，不再按contrast着色；深灰Top1、浅灰Top2 |

只使用相同7545个合法TEST任务，Yaya masked MVB要求r=2.4。每模型每任务三seed，共45270次模拟。
三seed以任务为单位汇总，不能当作三倍独立trial。No mask与四个contrast同列展示，不与c1合并。
1条模拟在30次处截断：a和e保留；截断终点不算自主STOP。真实/模拟任务顺序、奖励、UID逐项核对。

c各source×六奖励水平必须在同一stratum出现，匹配精确k、当前节点、首次/再次访问、当前侧覆盖数。
d各source×三档路径奖励共同匹配k、完整路径数及当前节点。所有目标权重只来自真实数据。
共同支持之外不插值，不补0；Xixi No mask的d没有共同支持，保留缺失。每点至少20个匹配task才画。
六奖励c的少数No mask中层点不足20个也不画。完整路径定义不要求连续或顺序访问，不等于准确获知。

误差为2000次session聚类bootstrap的95%百分位区间；单一存储session条件以task抽样。
重复seed和重复状态保留原task/session身份；条件曲线各次重采样共同剔除无支持stratum，重算真实权重。
原始表保留每点样本量、有效事件数、共同支持比例及bootstrap数量，不做显著性选图。
次数/覆盖相似不代表整个行为机制被证实，选择质量和条件行为的偏差同样保留。

## c的补充差值图

`supplementary/reward_guidance_residuals`采用与图2补充差值图相同的2×3布局、六奖励横轴及百分点纵轴。
各点为同一共同支持上真实概率减去无遗忘/有遗忘模型概率；实线/实心为无遗忘，虚线/空心为有遗忘，颜色仍是五条件。
阴影为2000次配对session聚类bootstrap中直接相减得到的差值95%区间，单存储session按task重采样。
不能相减两个source各自的置信区间；真实与模拟状态不强制一一对应，配对单位为原任务/session。
每个点要求真实和被比较模型各至少20个匹配任务；缺失保持缺失。0参考线表示没有平均概率差，不代表机制等价。
显著性采用双侧百分位bootstrap区间反演，不移植图2的trial t检验；按[Geyer的bootstrap区间反演说明](https://www.stat.umn.edu/geyer/f07/5601/examp/tests.html)计算。
另用100000次相同配对cluster重采样计算P值，最初2000次继续用于原95%区间，均值和区间保持不变。令B为有限重复数：

\[
p=\min\left(1,\frac{2\{1+\min[\#(\Delta_b^*\le0),\#(\Delta_b^*\ge0)]\}}{B+1}\right).
\]

两尾都计入0并列，采用+1尾计数修正以避免P=0；最小分辨率约2×10⁻⁵。
两猴×五条件×三指标×六奖励×两模型共360个候选，两个No mask中层点n<20；其余358项组成一个Holm家族。
原始P<0.05共64项；Holm P<0.05共9项（无遗忘7、有遗忘2），仅这些点标单星。
每个坐标区图内顶部五行依次No mask、1、0.25、0.125、0.0625，颜色对应条件。实心星为无遗忘，空心星为有遗忘；同reward的两模型向左右各偏移0.11，避免星号重叠。
95%带未经多重校正且只用2000次，因此带不跨0不一定有星。星号检验各条件残差为0，不是高低奖励或两个模型之间的差异。
方法条件于共同支持及拟合参数，少session下近似性有限；不显著不能证明等价。仍是自由模拟，不与图2长度条件模拟直接排名。
只补此图可运行上述`--reward-residuals-only`两条命令，仅读论文state CSV；原参数、模拟、主图和主表均不变。
统计保存在`freerun_reward_residuals.csv`，含P、Holm P、included及significant；源hash、检验公式及家族范围在`freerun_reward_residuals_inference.json`。

输出`data/paper/figure4/freerun_*.csv`及输入SHA256清单；逐trial、逐state可复核。
主图`figures/paper/figure4/figure4_generative_behavior.{png,pdf,svg}`，独立panel在`panels/`。
183×255mm、450dpi，共用图1–3的字体；a–d五色为条件，e以深/浅灰区分Top1/Top2且各猴一轴同图；圆Xixi、方Yaya，真实点、无遗忘实线、有遗忘虚线。
仅panel字母，图例位于坐标内，图面不写方法说明。旧Fig.4预测图移至`supplementary/historical_prediction/`。
统一绘图入口`figures2_6/plot.py --figures 4`调用本图；旧data/paper/figure4预测CSV保持原位。
