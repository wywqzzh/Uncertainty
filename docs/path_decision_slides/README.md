# 贝叶斯路径选择与停止模型

打开 [path_decision_slides.pdf](path_decision_slides.pdf)。共36页，完整介绍后验最优、路径均值–熵、深度加权和节点加权四种离散belief行为模型。

本份使用独立封面、1–10章节编号与1–36页码。描述当前四种choice读出与共同的两项确认STOP；原DDM slides位于[model_slides](../model_slides/README.md)，不在本次修改范围内。

## 内容

| 页码 | 章节 | 内容 |
|---|---|---|
| 1 | 封面 | 模型名称与阅读顺序 |
| 2–9 | 共同机制 | 时间下标、遗忘、观测核、观测平均Bayes更新、节点归一化、路径卷积与统计、43→14注视 |
| 10–11 | 后验最优 | 共享节点的联合比较、并列均分；choice直接使用后验最优概率 |
| 12 | 路径均值–熵 | 路径均值、路径熵与温度 |
| 13 | 深度加权 | 三层各一对节点价值/熵权重 |
| 14 | 节点加权 | 14个节点各一对权重 |
| 15 | 共同STOP | 先给出完整停止概率公式，再并列解释两项确定性；合为一页 |
| 16–21 | 行为概率、联合目标与参数共享 | STOP与choice/注视的联合概率、四种读出对照、行为似然、loss、参数约束、拟合分组与验证选模 |
| 22–23 | 注视时间曲线 | Top1、Top2各一页；两猴×五条件 |
| 24 | 注视条件汇总 | 2×2：上排Top1，下排Top2；左Xixi，右Yaya |
| 25 | 选择条件汇总 | 两猴各一图，四模型Top1准确率 |
| 26–29 | STOP混淆矩阵 | 每模型一页；两猴×五条件，行归一化小数（0–1），图中不显示样本数 |
| 30 | 自主模拟 | 注视次数分布：黑线真实，彩线四模型；两猴×五条件 |
| 31 | 自主模拟 | 客观Top1/Top2选择比例：两猴×五条件，黑线真实，彩线四模型 |
| 32 | 拟合参数 | 观测函数：两猴×四模型，每图五条件 |
| 33 | 拟合参数 | STOP的bias、节点确定性与路径确定性权重；No mask与mask并排对比 |
| 34–36 | 拟合参数 | choice：路径均值–熵、三层权重、14节点权重；每页两猴×两拟合组 |

先介绍四种选择读出，再介绍共同STOP；完整STOP公式与两项确定性解释放在同一页。后验模型对应`run_two_confirmation.py`的`include_confidence=False`设置；另三种对应`choice_observation.py`的mask/No mask分开拟合设置。第8章展示冻结checkpoint的验证集准确率，不包括历史后验模型的最大概率STOP项、高斯模型或最优行为agent。

## 统一的数学与拟合约定

- `b_t`是完成第`t`次节点注视后的信念；从`b_(t-1)`遗忘得到`b_t^-`，再对可能观测的Bayes后验求平均。`b_0`是中心观察之后的状态，中心不计入注视次数。
- 四个模型的STOP都是`z_t = beta_0 + eta_N(C_N-.5) + eta_P(C_P-.5)`，`h_t = sigmoid(z_t)`。`C_N`为预测注视策略加权的节点确定性；`C_P`为最大路径确定性，不是最大路径选择概率。两个系数为正，bias不限符号；四模型共享公式，不共享拟合参数。
- 后验最优choice为`pi_y=q`，并列最优按条数均分；其余三个模型为`softmax(S)`。后验choice没有额外可学习参数，另外三种分别有2、6、28个choice参数。
- 每只猴子分别拟合：四个mask条件联合，No mask独立且使用完整TRAIN。mask内只有gamma按条件不同，q_near、a_far、记忆保持率和决策参数共享。四模型均拟合500轮，gamma正则为0；三项loss系数为1，其中注视项除以TRAIN平均次数。
- 后验模型的注视仍使用**原始节点均值**，三个加权模型使用**归一化节点均值**。第9页明确保留此实现差异；本次只改文档与可视化，没有改变模型或拟合参数。

记号`Q_c(d)`表示观测正确率，`q_(t,p)`表示路径最优概率，`D_(t,p)(R)`表示路径奖励分布；三者不混用。第19页区分原始序列似然与注视缩放后的优化目标。

数据为Xixi BHV四mask＋Xixi5、Yaya MVB四mask＋Yaya20；每条件合法trial按固定seed随机70/15/15划分，Yaya mask仅保留reveal_radius=2.4。验证集选择epoch，TEST仅评估冻结模型。此前Xixi加权模型的部分TEST对照已经授权查看，因此不再使用“所有TEST未打开”的笼统描述。本次只读取已保存的验证预测，不重拟合、不新增TEST评估。四模型逐条件核对相同trial；注视汇总按全部有效注视加权，choice按trial统计。STOP混淆矩阵行是真实类别、列是预测类别，逐行归一化。时间曲线保留全部有效点，尾部可能只有1–几个trial，未平滑。

## 文件与编译

```text
main.tex                    独立封面和章节顺序
assets/theme.tex            字体、配色与版式
assets/visuals.tex          节点belief与观测曲线示意
assets/path_decision_visuals.tex  流程、卷积及加权示意
sections/01_common.tex      公共机制
sections/02_posterior.tex   后验最优
sections/03_path_mean_entropy.tex 路径均值–熵
sections/04_depth_weighted.tex 深度加权
sections/05_node_weighted.tex 节点加权
sections/06_confirmation.tex 共同STOP公式与两项解释
sections/07_training.tex    行为概率、对照、loss与拟合设置
sections/08_accuracy.tex    四模型验证集准确率
sections/09_simulation.tex  注视次数分布及客观Top1/Top2选择比例
sections/10_observation.tex 观测函数、STOP与choice参数
assets/parameters/         观测函数图与来源清单
assets/simulation/         次数分布图与来源清单
assets/accuracy/            八张结果图及sources.json来源清单
path_decision_slides.pdf    阅读入口
```

```bash
make -C docs/path_decision_slides
```

需要XeLaTeX、latexmk及Times New Roman、Cambria Math、Noto Sans CJK SC字体。目录内包含全部TeX源与矢量图形，包括结果图副本；编译时不读取原slides、论文图、拟合数据或模型代码，可以单独复制并编译。中间文件保存在`build/`。

沿用原slides的16:9版式、蓝/青/赭色、浅色公式框和数学字体。仅重新组织文档，不修改模型数学、训练、数据或结果。

## 结果图来源

由`scripts/descriptive/bayesian_dynamic_decision/plot_four_model_accuracy.py`生成，原图与统计CSV位于`exploration/bayesian_dynamic_decision_four_model_comparison/`。后验模型来自`bayesian_dynamic_decision_posterior_two_confirmation`，其余三个来自`bayesian_dynamic_decision_choice_confirmation_standard`；均使用mask/No mask分开拟合的验证选中checkpoint。`assets/accuracy/sources.json`记录来源和PDF哈希。更新结果图后，将八张PDF及四张STOP矩阵PNG同步到此目录并重新编译。STOP页嵌入高分辨率PNG，避免XeLaTeX导入PDF热图时的图像蒙版失真。

第30页由`plot_four_model_counts.py`生成：逐条件核对相同验证trial，黑线为真实次数概率，四模型彩线为三个seed（1234/1235/1236）配对随机闭环模拟的平均概率。每seed任务数与真实数据相同；不平滑，模拟最多30次，全部无截断。图和审查记录副本保存在`assets/simulation/`，编译无需读取拟合文件。

第32页由`plot_four_model_observation.py`生成：只读16份验证选中的分开拟合checkpoint，40条条件曲线均与实际categorical观测核对角元素核对，最大误差约2.22e-16。不重新拟合或评估TEST。颜色与线型表示条件，灰色为No mask；水平虚线为1/6。原图、参数表和曲线CSV位于四模型比较目录，slide副本和来源在`assets/parameters/`。

第31页为合并后的2×5客观选择质量图，来源`plot_four_model_choice_quality.py`。Top1包含并列最优；Top2以八条路径中的第二高奖励（非第二个不同奖励）为门槛，包含Top1与并列。四模型使用相同验证任务、三个seed的闭环模拟均值。图和来源副本在`assets/simulation/6_objective_choice.pdf`与`choice_sources.json`。

第33页为`plot_four_model_stop_parameters.py`生成的2×4 STOP参数图。展示验证选中checkpoint实际使用的bias及正权重，而非优化器中的原始log/softplus参数。No mask与mask分别拟合；每设置仅一个checkpoint，不加误差条。图与来源保存在`assets/parameters/8_stop_parameters.pdf`及`stop_sources.json`。

第34–36页来自`plot_four_model_choice_parameters.py`，使用验证选中参数。蓝色为价值系数、橙色为带负号的熵系数；均值–熵展示1/tau和-lambda_H/tau。12份checkpoint的显示系数已核对能重建choice logits，最大误差约3.55e-15。每模型内部四个小图共用纵轴尺度；不同特征定义下不直接按跨模型柱高比较作用。后验最优choice无可学习参数，不单独画参数页。图和来源在`assets/parameters/9.*_choice_parameters_*.pdf`及`choice_sources.json`。
