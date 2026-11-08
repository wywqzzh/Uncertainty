# 论文 Fig.2–6：分析、单独 panels 与组图

## 当前论文展示口径（2026-11-08）

只展示Non-DDM和DDM；DDM默认使用有遗忘F8-8，r保留学习结果，不再把有/无遗忘列为两个可视化模型。Non-DDM仍是原独立条件拟合的基准，不修改其结构。Non-DDM接替原无遗忘DDM的实线/实心样式，DDM为虚线/空心；图例仅Non-DDM/DDM。图6另保留Transition和Observed。
图3两模型合并在原panel内，不保留额外Non-DDM行列；图4删去第三模型曲线；图5只画DDM并压缩空行；图6主图/补图同样只保留两种完整模型。旧数值表及全部拟合、模拟保留；此次只改展示，不重算共同支持、区间或Holm校正。
图5a继续使用停止后退出的活动trial口径；当前详细定义和布局以各figure目录README为准。

这组脚本读取当前十份真实行为数据、正式非 DDM 的 TEST 指标、联合 F8-8 无遗忘/有遗忘的 TEST 预测、三 seed 自由模拟与证据缓存。**不训练或改动六个主模型，不重新生成其模拟，不改变其选模或原结果。** Fig.2拟合独立的一阶转移统计模型(固定0.5先验)，生成TEST长度匹配序列；VALIDATION只报告预测，不再选择二阶模型。 ABC 是候选模型，未混入这五张主图。

## 运行

在项目根目录、BayesianBrain 环境下：

```bash
PYTHONPATH=src:. python scripts/paper/figures2_6/analyze.py
PYTHONPATH=src:. python scripts/paper/figure3/analyze.py
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 python scripts/paper/figure4/analyze.py
PYTHONPATH=src:. python scripts/paper/figures2_6/plot.py
PYTHONPATH=src:. python -m unittest discover -s tests -p 'test_paper*.py'
```

`analyze.py --overwrite` 只重建 `data/paper/` 中的论文分析缓存。修改统计代码后应使用该选项。
`--dataset Xixi_mask_bhv-c0.0625_dedup` 用于单数据 smoke check；它只导出这一数据的表，随后需不带此参数运行以恢复完整表。
`plot.py --figures 2 3 4 5 6`调用各图当前独立绘图入口。Fig.5使用`figure5/`的平均证据与漂移分析；
Fig.6使用`figure6/`的一阶转移、非DDM及两种DDM探索策略比较。各图先运行自己的analyze.py，绘图不重新分析或拟合。
本目录旧analyze及下文legacy Fig.5/6口径仅作历史材料，不生成当前两图；旧图6已归档，旧CSV原位保留。

## 输出

- `data/paper/figure2/` 至 `figure6/`：可检查的 CSV 源数据；不覆盖旧分析。
- `data/paper/figures2_6_sources.json`：读取的原始输入、checkpoint、预测、模拟和缓存 SHA-256。
- `data/paper/figures2_6_cache/`：按数据集保存的可重建论文统计缓存。
- `figures/paper/figureN/`：整张图的 PNG、PDF、SVG，以及 `figureN_caption.md`。
- `figures/paper/figureN/panels/`：每个 panel 的独立 PNG、PDF、SVG；另有分布统计表；原reference专用图已合并回主图。

组图统一双栏宽度183 mm；根据密度，高210–240 mm。字体 Liberation Sans（Arial 的度量兼容字体），正文约6–7 pt，panel 字母8 pt。PNG 450 dpi；PDF嵌入TrueType字体；SVG保留可编辑文字。版式参考 [Nature Research Figure Guide](https://research-figure-guide.nature.com/figures/building-and-exporting-figure-panels/)。图形均由源数据绘制，不用生成式图像替代数据。

## 旧版布局记录（当前布局见上方及各图README）

| 图 | Panels |
|---|---|
| Fig.2 | a TRAIN一阶模型热图（2×5）；b 覆盖差与跨侧概率差及显著性；c 六奖励水平下钻/跨侧的真实点与一阶预测虚线，绝对概率；旧c差值及星号移补充；d 六类模式差值与trial检验。详见figure2/README.md |
| Fig.3 | 非DDM与两joint DDM：a–c上DDM/下非DDM；d增益为DDM Xixi/Yaya、非DDM Xixi/Yaya四行；e观测函数为猴子行、DDM/非DDM列，2×2；结构、共享和trial例图仍为历史DDM素材 |
| Fig.4 | 全部panel加入非DDM点线，DDM实线/虚线：a TEST次数PMF；b 节点覆盖；c 六奖励下钻/跨侧；d 完整访问路径奖励与STOP；e叠加Top1/Top2，d/e各占整行；无潜在证据指标 |
| Fig.5 | a 五条件尚未停止trial的所选/其余平均证据，STOP后退出并记录逐时刻样本量；b 首次观测后实际相对漂移；c 前向证据与停止/选择；d 每trial平均漂移；详见figure5/README.md |
| Fig.6 | a 根奖励→下钻；b 中层奖励→下钻；c 当前奖励→跨侧，依次对应图2c三列，比较真实、一阶、非DDM及两DDM；补充图含覆盖条件跨侧、六模式绝对偏差、3×4搜索差值及4×2六模式有符号差；详见figure6/README.md |

新Fig.4比较真实与自由模拟行为，入口`figure4/`；旧预测Fig.4移至`supplementary/historical_prediction/`，旧CSV保留。
当前Fig.5/6均已实施；旧生成Fig.5及旧机制Fig.6保留历史记录，不混入当前主图。

## 样本、分母与不确定性

1. **真实行为**：旧Fig.3补充分析用十份数据所有合法trial；新Fig.2使用原TEST合法trial与其配对转移模拟；Yaya mask只保留 reveal_radius=2.4。两个被试分别分析。No mask与四个masked contrast作为五个条件统一展示；内部reference标识保留，不与masked c=1合并。
2. **预测（新Fig.3，旧Fig.4）**：TEST划分和参数不变。两DDM直接读取原回放；非DDM从固定checkpoint进行CPU回放，核对原TEST总体及逐trial指标。注视分母为有效访问数；停止包含t=0…T，终点每trial一次。`S=fixation NLL/event + stopping-time NLL/trial + choice NLL/trial`；不是未经归一化的trial NLL。图3主图比较三个模型，a/c参考线为均匀预测；d只对注视复用图2的TRAIN一阶模型，按相同TEST事件计算配对增益，不把一阶模型扩展到STOP/choice。
3. **经验基线**：上一节点→下一节点的转移频率、最终路径频率仅用TRAIN估计；TEST只用于评价。没有用TEST优化停止阈值，分类阈值固定0.5。
4. **生成（当前Fig.4）**：从既有全任务模拟中筛选同一批TEST任务。DDM三seed每任务各权重1/3；非DDM现有seed1234每任务权重1，不虚构额外seed。不筛选“模拟成功”trial、不修改序列。按任务/原session聚类，重复模拟不增加独立任务数。包含尾部和截断；条件行为对真实加三个模型重算共同支持，目标权重只取真实state。
5. **机制（Fig.6）**：观测参数为点估计，不画伪造参数CI。漂移读取既有全任务缓存；真实侧是条件于真实历史、T、choice的后验均值，模拟侧为三seed任务内平均。此为描述性机制解释，不标为TEST外推检验。回访后搜索对照也用全任务数据，并另存TEST回访源表。
6. **区间**：Fig.2b/c/d按用户要求以trial为独立单位计算SE和95%t区间，不考虑session；b跨侧按trial聚类，c使用标准化估计量的trial影响量；其他普通均值/比率、预测和生成统计用2,000次session bootstrap；标准化曲线用1,000次。一个保存session的数据用trial bootstrap，并不代表跨session不确定性。种子1234。点区间/阴影均为95%百分位区间，不是trial散布、参数不确定性或Brownian噪声。相同任务模型差使用同一重采样。
7. **条件匹配**：只保留所有待比较奖励组/模型都有数据的共同格子，目标权重只取真实数据。模型不参与定义真实参考分布。bootstrap内对共同支持重新筛选，再按该次真实数据权重归一化；源表保留 `real_coverage`、`strata`、`n`、`events`、有效重采样次数。不能把支持外推到所有trial。
8. **行为不等于因果**：下钻奖励关系控制精确访问次数、当前节点和首次/重复访问；完整路径奖励–STOP控制次数、完整路径数量及末节点；注意–选择控制真实左右最佳奖励差。图3E去除最后两次访问仍不能消除所有选择相关混杂。

## 几个具体定义

- 深度1/2/3对应两根节点、四中间节点、八末端节点。
- 新Fig.2的局部三节点区域只用于同侧换分支定义；跨侧统计使用包括根的七节点子树。新统计在 `data/paper/figure2/transition/`，旧统计仅作历史记录。模型禁止中心及相邻自转移。
- 新Fig.2c的down指直接子节点；b的两棵大子树各含根节点及六个后代。删除旧branch stay，图2模型不包含STOP与choice。
- hazard：`#(T=t)/#(T>=t)`；PMF：`#(T=k)/N`。hazard风险集小于20不画曲线点，源表仍保存。
- 节点奖励分组1–2、3–4、5–6；完整路径奖励分组3–7、8–10、11–18。完整路径表示其三个节点曾被访问，不等于猴子毫无不确定性。
- 路径难度为真实最优与第二优路径奖励差，3及以上并组。随机最优率逐trial计算并列最优条数/8；未出现的gap类别不补数据。
- Fig.3E左右访问差按整数分箱，尾部合并≤−8与≥8；分箱样本少于20不参与共同支持。去最后两次的分析只用T>2。
- Fig.5C注意效应定义为经左右真实最佳奖励差标准化后，偏左与偏右访问trial的 `P(choose left)` 之差；它与前三项一样为概率差，避免把回归系数与百分点混用。
- W1为两条离散CDF绝对差的和，单位为访问次数。尾部预设为T≥12。每个任务先对三seed的直方图贡献取均值。
- Fig.6B的平均漂移包含末段时长；真实侧先对每个停止时间候选算积分/时长再求后验均值。No mask作为同一条件轴上的第一项，不与masked c=1合并。不同猴子或不同模型的绝对漂移不是可直接比较的神经量。
- Fig.6C只连接已有区间端点；真实侧为后验端点和平均停止时间，**不是区间内部完整Brownian路径/bridge**。两个模型使用同一真实任务、同一预定选例规则；每只猴子在c0.0625按真实T接近中位数的trial、seed1234选择。没有按拟合优度挑选。E/B终点到1是条件/生成规则，不能验证神经机制。
- Fig.6D右侧分析“回访之后继续探索时，下一节点是否尚未访问”：lag为2–3、4–6、≥7；同一组匹配中同时控制condition、精确t、深度、当前节点奖励。共同支持与误差可能限制其解释，不能由它独立识别r。

## 范围与局限

非DDM比较对象是每条件独立拟合；DDM共享五条件参数，因而其差异不是单独DDM机制的消融。所有模型仅已有训练seed，没有新参数恢复或共享非DDM对照。TEST曾在前期研究开发中被查看，这些图不能被称为从未使用过的最终确认性验证。两个猴子的结果不支持不加限制地推广到猴子总体。

修改分析口径与输出布局只影响`data/paper/`及`figures/paper/`。其他数据、模型参数、训练记录与旧图保持原位。

## 五条件统一展示（2026-10-29）

全部论文图均将reference显示为No mask，与四个masked contrast采用同一图例、同一条件顺序；图5A统一为两行五列。图4的跨条件均值纳入全部五条件，按目标序号展示时只纳入该格n≥20的条件；其余缺失/共同支持不足均使用相同规则处理，不补成零。遗忘回访检验也不预先排除No mask。旧reference专用图已删除。
