# 贝叶斯动态决策模型 slides

打开 [model_slides.pdf](model_slides.pdf)。正文52页，按四个科学问题组织；其后12页为数学与统计附录。暂不加入第五章的信念轨迹、证据机制及后续分析。

## 叙事与页码

| 部分 | 页码 | 组织方式 |
|---|---|---|
| 封面 | 1 | 四章路线 |
| 1 任务与行为表现 | 2–8 | 任务树、自由探索与contrast、样本表，紧接图1心理测量、选择表现、访问次数 |
| 2 位置转移与探索组织 | 9–18 | 一阶假设与TRAIN矩阵，紧接图2覆盖、跨侧、奖励条件概率和多步模式 |
| 3 贝叶斯八路径DDM | 19–33 | 模型总览、belief、视觉更新、遗忘对照、区间循环、注视读出、扩散竞争、联合拟合 |
| 4 模型的行为解释能力 | 34–52 | 条件预测与自由模拟分开；图3预测/增益/损失/观测函数，随后图4行为比较及既有奖励残差检查 |
| 附录A 数学与统计补充 | 53–64 | 区间定义、吸收扩散递推、联合概率、匹配、误差与图4残差检验 |

第四章的具体顺序：35页区分两种检验；36–41页为图3的注视准确率、相对一阶增益、整体STOP、实际路径预测、归一化NLL与q(d)；42页说明图4完整生成检验及样本单位；43–49页为次数分布、覆盖、三类奖励转移、已看路径奖励与STOP、自由选择Top1/Top2；50–52页引用图4既有补充奖励残差图。64页附录说明配对残差区间与Holm星号。

正文以矢量图、结果图及必要表格为主。每张结果图保留核心计算定义、分母/计权单位及区间含义；完整推导移至附录。页标题和PDF书签保持章/节编号。原模型总览、任务树、网络与区间循环图沿用；新增流程、特征、记忆与六模式图示。

## 内容边界

- 图1是所有50,262个合法真实trial、325,171次节点访问。Xixi BHV与Yaya MVB各五条件；Yaya masked仅reveal_radius=2.4。No mask为独立第五条件。
- 图2是一阶位置转移统计基线。每猴/条件TRAIN独立估计Q；TEST固定真实首点和T生成128次序列，不预测STOP或choice。图2b/d显示真实减基线残差；图2c直接引用当前主图的真实与一阶模型绝对转移概率。
- 第三、四章只使用joint F8-8无遗忘/有遗忘两个版本。每猴跨五条件共享机制，只有gamma按条件不同。隐藏变量不预设为路径均值或熵。
- 图3为相同7,545个TEST任务上的真实历史条件预测。图4读取已有三seed完整自由模拟；首眼、后续访问、STOP和路径均由agent生成，不提供真实T或choice。
- STOP与路径choice来自同一首次越界分布；注视是独立的43→14线性策略。图3注视增益是完整模型相对一阶基线的预测增益，不能单独归因于DDM。

## 统计与显示

图1/3/4采用现有2,000次session bootstrap的95%区间；Xixi No mask仅一个存储session标签，按trial抽样。图2b/c/d沿用trial口径95% t区间。b/d的Holm家族分别170/60项；c主图分别计算真实和模型的区间，不画星号。179项奖励残差检验仅属于论文补充图，计算方法在附录说明。模拟重复先在trial内平均。

图3整体STOP为全部有效state的命中率，非balanced准确率或terminal recall。归一化NLL为注视NLL/event＋停止时刻NLL/trial＋choice NLL/trial，不含gamma正则，不是原始总似然或模型证据。图1及图4的Top1/Top2衡量实际选择奖励质量，图3choice预测目标则是猴子实际选择。

图4依次检验访问次数分布、搜索覆盖、六奖励相关转移、已看完整路径奖励与停止，以及Top1/Top2奖励质量。新增生成检验页列出7,545个相同TEST任务及每模型22,635条模拟序列；三seed嵌套于任务，不作为三倍独立样本。

图4匹配权重来自真实状态，只使用各source和奖励组的共同支持。模拟重复保留任务/session身份，每条权重1/3；各source覆盖曲线采用自身T≥k风险集。1条模拟到达30次上限：次数及choice保留，强制终点不计自主STOP。缺少支持的点保留缺失，未插值或补0。

图4补充残差为同一匹配目标下真实减模型的百分点：带来自既有2,000次配对bootstrap差值，星号沿用100,000次检验、358项统一Holm校正。9项显著（无遗忘7、有遗忘2）；不显著不等价于机制一致。仅读现有结果，不重新检验、拟合或模拟。

所有区间条件于既有拟合，不含参数不确定性。既有TEST曾在开发中查看，属于探索性内部验证。附录保留计算细节；未增加新的拟合、模拟或显著性检验。

## 字体与源文件

英文Times New Roman，公式Cambria Math；中文正文Noto Sans CJK Light、标题Medium。嵌入结果图的字体、颜色、线型、点型及统计区间完全沿用当前论文原图，不由slides重新设置。

`main.tex`控制顺序。`sections/01_task.tex`与09为第一章，10为第二章，02–08为第三章，11–12为第四章，13为附录。`assets/visuals.tex`及`story_visuals.tex`保存数学示意图。所有结果直接通过`includegraphics`引用`../../figures/paper/`下现有panel PDF，未重绘或重新计算统计。原PDF保持矢量；仅用`trim`拆开较高的子图、压缩空白以适配宽屏，不改变坐标比例、曲线、区间或图例。

## 直接引用的论文图

| 章节 | 原始PDF |
|---|---|
| 1 行为表现 | `figure1/panels/c_psychometric_curves.pdf`、`d_path_quality.pdf`、`e_search_effort.pdf` |
| 2 探索组织 | `figure2/panels/a_transition_heatmaps.pdf`至`d_sequence_patterns.pdf` |
| 4 条件预测 | `figure3/panels/a_fixation.pdf`至`e_observation.pdf`及`supplementary/predictive_loss.pdf` |
| 4 自由模拟 | `figure4/panels/a_count_distribution.pdf`至`e_choice_quality.pdf`及`supplementary/reward_guidance_residuals.pdf` |

图2c与图4c按根下钻、中层下钻、跨侧分别讲解，每页直接截取原PDF中的Xixi/Yaya子图。图1d/e、图3d/e也将原有上下两个子图并排。转移矩阵和次数分布只压缩两行之间的空白，共享色标保留。原始文件不复制到slides目录。

## 编译

项目已有上述论文PDF时，只需：

```bash
make -C docs/model_slides
```

无需运行额外的slides绘图脚本，也不读取CSV重新作图。后续论文PDF更新后重新编译即可同步；若panel布局改变，应检查对应`trim`范围。中间文件与预览在`build/`，入口PDF为`model_slides.pdf`。
