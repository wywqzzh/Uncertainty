# Fig.3：联合F8-8的三项预测与观测函数

只比较跨contrast联合拟合的F8-8无遗忘和有遗忘，分别读取Xixi BHV与Yaya MVB五条件结果。
不重新拟合、不生成模拟、不改变阈值或TEST划分，不混入独立DDM、非DDM或ABC；只在注视增益panel复用图2的TRAIN-only转移基线。

```bash
conda activate BayesianBrain
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 python scripts/paper/figure3/analyze.py
PYTHONPATH=src:. python scripts/paper/figure3/plot.py
PYTHONPATH=src:. python -m unittest discover -s tests -p 'test_paper_figure3.py'
```

| Panel | 内容 |
|---|---|
| a（原c） | 两张图为Xixi/Yaya；横轴第1–10次注视，纵轴该次Top-1；五色为条件，实线无遗忘、虚线有遗忘；均匀参考1/14 |
| b（原d） | 两猴两模型的整体STOP/continue准确率；五条件；不拆分终点/非终点，不显示NLL |
| c（原e） | 两猴两模型的路径预测Top-1；以猴子实际选择为目标；均匀参考1/8 |
| d | 注视Top1减去图2转移基线，单位百分点；第2–10次；上下为Xixi/Yaya；配对95%区间 |
| e（原f） | 两猴观测函数q(d)；上下为Xixi/Yaya；实际任务距离与正确识别概率；五色为条件，线型为模型 |

主图为原c–f内容，加上注视转移基线增益；不增加混淆矩阵。原模型结构、共享示意及trial示例保留在
`supplementary/deferred_panels/`，待后续主图完成后再确定放置位置，不属于当前主图。
a–c同一行四个坐标轴；下方d在左、e在右，各两行一列，Xixi在上、Yaya在下；d与a对齐。整图183×164mm。
所有panel按五条件着色：灰No mask、蓝1、绿0.25、橙0.125、紫0.0625；圆形Xixi、方形Yaya；实线/实心无遗忘、虚线/空心有遗忘。b/c跨条件连接线统一中性灰，颜色不再表示猴子。
条件顺序为No mask、1、0.25、0.125、0.0625。a的时间是注视序号，不是秒；
每个点只纳入确实到达该次注视的trial，至少20个才显示；尾部样本不同，不外推。
两模型使用相同7545个TEST trial，原始任务与参数只读。逐trial重新汇总并与checkpoint指标逐项核对。
判别固定为hazard≥0.5预测STOP；0次访问trial贡献终点及choice，不贡献注视或continue。
整体STOP准确率=(所有continue正确数+所有terminal正确数)/sum(T_i+1)，不是balanced accuracy，
也不是各trial准确率的平均。终点召回、continue特异度及NLL继续保存在数据表，不在主图展示。

e直接使用checkpoint拟合参数，沿用模型本身的观测函数：
`q(d)=1/6+(q_near−1/6)×[a_far+(1−a_far)×(1−d/d_max)^gamma]`，`0≤d≤d_max`。
`d_max`来自该checkpoint配置的实际BHV几何；横轴是任务坐标距离，不是视角度数或reveal_radius。
这是观测核对角线，即一次观测正确识别价值类别的概率，不是belief、观测权重或行为准确率。
曲线在0处等于共享q_near，最远处为`1/6+(q_near−1/6)×a_far`；点估计不画参数CI。
y轴显示至1.1、刻度到1，灰色点线为六分类均匀概率1/6。不强制gamma或曲线按contrast单调排列。

## d：相对图2一阶转移模型的增益

直接读取`data/paper/figure2/transition/<dataset>/model.joblib`，不重新拟合。
核对原schema、完整split、TRAIN trial UID；逐trial转移次数和命中数必须与图2保存的TEST预测完全相同。
每猴每条件使用自己的TRAIN-only转移表，0.5非对角伪计数；基线固定，不用TEST选择。

真实第k次注视（k=2…10）由真实第k−1个节点所在的转移表行预测，取argmax。
DDM使用同一个真实历史预测同一个目标。逐trial计算`d_i=model_hit−baseline_hit`，
纵轴为`100×mean(d_i)`，单位百分点，保留负值并画0线。第一眼不比较，不能将图2提供的真实首眼算作预测正确。
每点仅纳入真实T≥k的任务，与a同一风险集；不足20个不显示，不补零或跨缺失连线。
95%区间直接bootstrap配对d_i，沿用图3session聚类、单session按trial的口径；
不相减各自的区间，不包含重拟合转移表/DDM的不确定性。两猴使用同一y轴范围。

逐事件审计表`fixation_gain_events.csv`保存trial、session、目标、前一位置、两个预测、各自命中与差值；
`fixation_gain.csv`保存第2–10次的两种准确率、增益、区间和支持量，原始单位为比例。
仅对注视使用此基线，STOP与choice保持原样。增益不能单独归因于某一心理机制。

## 暂存：真实历史上的预测示例（原g）

选择规则在读取预测之前执行：每猴固定c0.0625，取非空TEST序列的长度中位数，
选距离该长度最近的trial；平分时取最小trial_uid。两模型使用同一trial，不看预测好坏挑选。
每个TEST候选及是否被选中都保存到`example_selection.csv`。

热图每一列为已完成t次访问后的下一节点预测，白点为真实第t+1个盯点；14行对应节点1–14，
两模型和两猴共用0–1色阶。末端灰列没有下一次真实注视，不把padding当预测。
STOP横轴为已完成注视次数0…T，黑色竖虚线与三角标出真实终点；不是实际秒数或扩散轨迹。
路径概率横轴1–8沿用`TaskGeometry.paths`，实心柱无遗忘、空心虚线边框柱有遗忘，
黑色三角与灰色底带标出真实选择。预测是给定实际终点的条件概率，不是模拟结果。
这些是选例展示，不据其效果推断总体；总体预测使用完整TEST。

点为事件比率；a/d浅阴影、b/c误差条为2000次session聚类bootstrap的95%百分位区间，种子1234。
Xixi5只有一个保存session，改以trial重采样；配对模型差使用完全相同的重采样。
这些区间不包含参数估计不确定性。既有TEST在开发中已查看，结果属于探索性内部验证。
仅两只猴子，不作猴子总体推断；没有新增显著性检验或根据TEST挑选模型。

输出为`data/paper/figure3/prediction_*.csv`、`fixation_steps.csv`、`observation.csv`、`joint_fits.csv`、`fixation_gain*.csv`及输入hash清单；
示例选择及预测保存为`example_selection.csv`与`prediction_examples.joblib`。
`figures/paper/figure3/figure3_model_and_prediction.{png,pdf,svg}`和独立panel。
补充图`supplementary/predictive_loss`显示同尺度总预测分数：
注视NLL/event＋停止时刻NLL/trial＋选择NLL/trial；不包含gamma正则。
旧的纯行为Fig.3图片移入`supplementary/behavioral_signatures/`，原行为CSV保持原位。
统一绘图入口`figures2_6/plot.py --figures 3`现在调用本图；其他图的编号暂不变。

视觉规范共用`scripts/paper/style.py`：仅panel字母、坐标区内图例、精简轴标签，无图面说明句。补充图沿用同一编码；统计方法、单位定义及支持量规则保留在图注。
