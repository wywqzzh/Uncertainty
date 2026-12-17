# 决策树中的多步规划与感知不确定性

[PowerPoint 与讲者备注](belief_search.pptx) · [PDF](belief_search.pdf) · [生成脚本](build.py)

第 1 页为目录。点击章节名可跳至该章扉页。PowerPoint 放映时，点击扉页编号或正文页左上角的章节名可返回目录。

| 章节 | 扉页 | 正文 |
|---|---:|---|
| 感知不确定性下的多步规划 | 2 | 第 3–5 页，[图 1](../../paper/figure1/README.md) 的 a、b 同页，c、d 同页，e 单独一页 |
| 信念引导的树搜索模型 | 6 | 第 7–13 页讲解[模型结构、信念更新及三项决策](../../paper/figure2/caption.md)。第 14 页合并展示[图 2a–c](../../figures/paper/figure2/) 的搜索流程、观测函数和信念更新示例 |
| 模型预测与行为复现 | 15 | 第 16–20 页，[图 3](../../figures/paper/figure3/) 的 a、b 同页，c、d、e 各一页，f、g 同页 |
| 价值与不确定性在探索和选择中的作用 | 21 | 第 22 页展示[图 4a](../../figures/paper/figure4/a_sibling_comparison.png) 的注视偏好。第 23 页以节点 7 为例，说明如何计算各层的相对注视权重。第 24 页按对比度 1 与三个低对比度合并组并列展示[图 4b 的探索回归系数](../../figures/paper/figure4/b_behavior_softmax.png)和[图 4c 的模型权重](../../figures/paper/figure4/c_sibling_weights.png)。第 25 页展示[图 4d 的最终选择](../../figures/paper/figure4/d_choice_comparison.png)，第 26 页用[图 4e、f](../../figures/paper/figure4/ef_density.png)比较真实和模拟行为的跨阶段 Softmax 系数 |
| 停止决策与后续探索方向 | 27 | 第 28 页展示[图 5a、b](../../figures/paper/figure5/figure5.pdf) 的路径奖励与停止概率。第 29 页展示[三个停止特征在五个视觉条件下的预测贡献](../../figures/paper/figure5/c_certainty_gain.png)和已有高价值路径时的停止行为。第 30 页用图 5e、f 比较后续搜索类别及其随机注视基线。详见[图 5 分析说明](../../paper/figure5/README.md) |
| 补充材料 | — | 第 31 页展示[四个 Mask 条件合并后 15 类特征的验证集 CPD](../../figures/paper/figure5/supp/c_stop_cpd.png) |

## 更新图片

[图 1](../../figures/paper/figure1/)、[图 2](../../figures/paper/figure2/)、[图 3](../../figures/paper/figure3/)、[图 4](../../figures/paper/figure4/) 和 [图 5](../../figures/paper/figure5/) 中的 26 张正文图和 1 张补充图各自通过相对路径引用，同时内嵌图片供离线放映。修改原图后，在仓库根目录运行以下命令，同步图片并重新导出 PDF。

```bash
/home/zzh/anaconda3/bin/python docs/slides/build.py --sync-figures
```

同步会保留手动编辑的标题、讲者备注和页面顺序。如果统计结果改变，请核对讲者备注中的数值。

## 从源代码重新生成

以下命令会重建整个演示文稿，覆盖在 PowerPoint 中单独做的修改。

```bash
/home/zzh/anaconda3/bin/python docs/slides/build.py
```

第 18–20、22、25、26、28 和 29 页中的闭环模拟使用每个任务的第一条闭环轨迹。图 3 的配对范围为全部 50,262 个任务，图 4 的跨阶段分析为 34,107 个 Mask 任务。图 5a、b、d 使用四个 Mask 条件的 5,116 个验证任务，图 5e、f 只统计真实行为。图 5c 覆盖五个条件的 7,540 个验证试次。补充图合并四个 Mask 条件，从第一眼注视后开始分析，包含 5,112 个验证试次。

模型页的数学图形为示意。文字、任务树、流程图、直方图和矩阵可直接编辑，公式图片的替代文字中保留 TeX 源码。完整生成需要 python-pptx、Matplotlib、NumPy、Pillow、Noto Sans CJK SC 字体、LaTeX、dvipng 和 LibreOffice。脚本不读取试次数据，也不重新评估模型。
