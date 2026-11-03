# Fig.1：任务、contrast与真实行为

对应[论文作图计划](../../../docs/paper_figure_plan.md)的Fig.1 a–e。两个脚本分别计算统计和绘图，不调用模型拟合或模拟，也不修改已有模型结果。

## 运行

在项目根目录、`BayesianBrain`环境执行：

```bash
python scripts/paper/figure1/analyze.py --bootstrap-samples 2000 --seed 1234
python scripts/paper/figure1/plot.py
python -m unittest discover -s tests -p test_paper_figure1.py -v
```

`analyze.py --output-dir`可以指定统计目录；`plot.py --data-dir`读取该目录，`--output-dir`指定图片目录。随机种子仅用于bootstrap和示意trial选取。

## 数据与计算

输入为Xixi BHV四contrast、Yaya MVB四contrast、Xixi5与Yaya20。只取合法路径trial，Yaya mask沿用`reveal_radius=2.4`筛选。全部真实trial均参与，不以训练/测试子集或模型预测正确与否筛选。

- Top1重新从14节点奖励计算八条路径总奖励，所有并列最优均算正确。
- Top2为累计口径：选择的路径奖励不低于八条路径中奖励第二大值；包含Top1，第二名奖励并列的路径均计入。两者分母相同，不是“只选择次优”的比例。
- 访问次数直接取processed `fixation_seq`长度；不是反应时或原始扫视次数。
- 条件均值按trial加权。mask误差条为2,000次session聚类bootstrap的百分位95%区间；四条件共享同一组session抽样。
- 每个呈现条件按自身session结构计算区间：多session使用聚类bootstrap，单session使用trial bootstrap；Xixi5属于后者。这是数据结构限制，不是图中的额外条件分类。
- 与joint已保存的真实`trials.csv`逐trial核对ID、次数、最优与regret，当前十份数据全部一致。因此校验步骤需要当前joint分析文件。

只新增以下文件，不移动旧结果：

| 位置 | 内容 |
|---|---|
| `data/paper/figure1/trials.csv` | 每trial的行为量及dataset/session标识 |
| `sessions.csv`、`summary.csv` | 各session均值、条件均值和区间 |
| `side_choice_trials.csv`、`side_choice_points.csv`、`side_choice_fits.csv` | 正式panel c的逐trial左右奖励差/选择、分箱比例/区间和logistic参数；每只猴子五条件 |
| `side_choice_metadata.json` | panel c的定义、bootstrap单位、输入hash |
| `optimal_by_reward_gap.csv` | 保留的最优–次优奖励差对照统计，不用于正式panel c |
| `contrast_effects.csv` | 各mask条件减c=1的配对session-bootstrap差值；概率差以0–1为单位 |
| `inclusion.csv`、`metadata.json` | 筛选数量、输入hash、统计定义、复现信息和校验结果 |
| `example.json` | 中位访问次数附近、固定seed随机选取的真实奖励布局 |
| `figures/paper/figure1/figure1_task_behavior.*` | 五panel整图，PDF/SVG/450dpi PNG |
| `figures/paper/figure1/panels/` | 五个panel的独立PDF/SVG/PNG |
| `figures/paper/figure1/figure1_caption.md` | 英文图注、中文统计说明、样式来源 |

## 图形语义与版式

a为实际BHV几何与六种价值图形；b为自主探索到选择的流程，并加入No mask及四个contrast的颜色/点形图例。a、b是矢量示意，不是原始屏幕录像或亮度校准结果。

c为左右子树选择心理测量曲线：每只猴子一张子图，灰色No mask加四个masked contrast各一条线；横轴为左侧最佳路径减右侧最佳路径的真实奖励，纵轴为选择左侧任一路径的概率。线为两参数logistic描述性拟合，截距自由估计以允许侧偏；点及误差条是实际分箱比例与2,000次session bootstrap的95%区间。Xixi reference仅有一个存储session标签，其分箱比例使用bin内trial bootstrap。No mask作为五个呈现条件之一展示，沿用原数据标识reference，不与masked c1合并。

正式c显示统一−6至6区间、每格n≥20；所有格子的统计均保留。没有差值为0的trial，曲线在0处是插值，不补造观测点。这个指标表示选择哪一侧，与d的八路径最优率不同。

d同时显示Top1（实心点/实线）与Top2（空心点/虚线），两者都有95% bootstrap区间；e为平均访问次数。浅色小点是session，深色大点为trial加权条件均值。No mask与四个masked contrast采用相同视觉规则、同一横轴和顺序连线，不人为分隔；No mask不与masked c=1合并。

整图上排为a/b，中排为c，底排为d/e。c展示奖励敏感的选择，d展示路径选择质量，足以支撑猴子已掌握任务；e描述探索投入。原f的session均值相关混合了contrast、奖励难度与session差异，不能回答多看是否改善选择，因此已删除绘图函数及独立图片，不新增替代panel。

排版参考[Nature research figure guide](https://research-figure-guide.nature.com/figures/building-and-exporting-figure-panels/)：整图183×170 mm、6–7 pt正文/轴字、8 pt粗体小写panel字母、细轴、可辨别颜色与不同点形、不加装饰框。使用本机的Liberation Sans（Arial兼容字体）与嵌入式TrueType PDF字体，SVG保留文本。PDF/SVG用于编辑，PNG用于预览。

当前分析和图仅描述两只被试及所纳入条件；session点和CI不能替代被试间不确定性。差值表不进行未经控制的因果检验，也不生成显著性星号。

这些图反映任务设置与当前行为表现，没有按训练日期分析，不能称为学习曲线。

## Signed-choice 正式panel（2026-10-29）

当前最优–次优奖励差为1的trial占Xixi 87.8%、Yaya 86.8%，范围只有1–5，gap=5每个条件仅4–10个trial。它可以描述难度与最优率，但不足以覆盖完整的选择转换区间。

左右子树版本已替换正式图1的panel c。完整运行上方analyze.py和plot.py即可复现；单独生成预览可以运行：

```bash
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 python scripts/paper/figure1/side_choice.py
```

横轴是 `max(left path rewards) - max(right path rewards)`；纵轴是选择任一左侧路径的概率。两只猴子各一张子图，No mask和四个masked contrast统一绘制。实际差值范围−12至11；展示统一的−6至6区间（各整数格n≥20），全部原始分箱仍保存在源表。不存在差值0的trial，不给它补造观测点。

曲线用每猴每contrast的两参数logistic描述，保留截距以容许侧偏；拟合使用全部未分箱trial。点与竖线为实际比例和session-bootstrap 95%区间，拟合线未画置信带。这个版本描述子树选择，不能替代完整八路径的最优率。

正式整图：`figures/paper/figure1/figure1_task_behavior.*`；正式独立panel：`panels/c_psychometric_curves.*`；额外预览：`alternatives/c_subtree_psychometric.*`。三者使用同一绘图函数。源数据、参数和输入hash统一保存在`data/paper/figure1/side_choice_*.csv`及`side_choice_metadata.json`。

方法依据：有符号刺激与固定选择概率的logistic画法见[Urai等，2017](https://www.nature.com/articles/ncomms14637)；多选项价值选择中的“固定选项相对其他选项的价值”曲线见[Krajbich & Rangel，2011](https://www.rnl.caltech.edu/publications/pdf/krajbich2011.pdf)。本图的左右最佳路径差是针对当前树结构的描述性定义，文献不直接验证这一特定指标。

Top2在并列第二名时可能有超过两条合格路径，因此其均匀随机选择基线不一定等于25%；逐trial的合格路径数保存在`top2_path_count`列中。

所有论文图统一把内部reference显示为No mask：与其余四条件同列、同图例、按序连线；不再额外单列或输出reference专用图。统计上仍按实际session结构重采样，单session条件不伪造额外session。

当前图1–3共用`scripts/paper/style.py`：灰/蓝/绿/橙/紫表示No mask/1/0.25/0.125/0.0625；圆形Xixi、方形Yaya。仅保留panel字母，图例置于坐标区内，图面不再写方法说明句。
