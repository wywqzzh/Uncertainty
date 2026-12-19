# 图 1 视觉信息受限时，猴子如何探索和选择？

图 1 介绍任务和试次流程，展示猴子的探索投入与选择表现如何随可见性变化，最后比较即时奖励与最优分支一致和冲突时的选择表现。

## 正式图

[正式图目录](../../figures/paper/figure1/)的顶层只保留 a–e 的 PNG、PDF 和 SVG。补充图和相应代码、统计表分别位于各自的 `supp/` 子目录。以下命令均在项目根目录运行。

| Panel | 画面 | 读者应能回答的问题 |
|---|---|---|
| a | 任务树、六种节点奖励和五种呈现条件，展示注视时单个节点变清晰的效果 | 注视如何改变可见信息？ |
| b | 七幅连续画面展示中央注视、自由探索、回视中心、选择开始和三次逐层确认 | 猴子怎样结束探索并选择路径？ |
| c | Top 1 和 Top 2 路径选择率 | 猴子在各条件下有多大概率选到最优路径？ |
| d | 每个 trial 的平均探索注视次数 | 可见性变化时，猴子会多看多少眼？ |
| e | 第一层和第二层的最优分支选择率 | 即时奖励较小的分支通向更高总奖励时，猴子能否选对？ |

## Panel a

在项目根目录运行 `PYTHONPATH=src:. python -m scripts.figure1.panel_a`。输出在 `figures/paper/figure1/`，包括单栏宽 89 mm 的矢量 PDF、SVG 和 600 dpi PNG。版式参考 [Nature 制图规范](https://research-figure-guide.nature.com/figures/preparing-figures-our-specifications/)。

任务树使用项目的 BHV 坐标，节点图形取自示例截图。灰白色双眼图标和两条虚线示意注视位置。注视使中央右侧的三角形变亮，其余 13 个节点以 contrast = 0.25 示意。所有节点均保留白色遮罩线。下方图例的四种有遮罩条件使用同一组遮罩线，以灰度示意相对对比度，未经屏幕亮度校准。

**a** Fixation increases the contrast of the fixated symbol (white triangle) while the masking lines remain visible at all nodes. The other symbols remain at the trial contrast (0.25 here). Dashed lines indicate gaze direction. The reward for a path is the sum of its three node rewards. The keys show the six reward symbols and the same triangle without a mask and at four masked contrast levels.

## Panel b

在项目根目录运行 `PYTHONPATH=src:. python -m scripts.figure1.panel_b`，生成 `figures/paper/figure1/b_trial_sequence` 的 PDF、SVG 和 600 dpi PNG 版本。图宽 183 mm，按双栏排版。

本图沿用 panel a 的奖励和遮罩布局，用路径 2 → 6 → 14 示意逐层选择。自由探索仅画其中一眼。七幅画面的右下角对应七个事件刻度，六段标注放在相邻刻度之间。毫秒数表示该段要求的注视保持时间，未计入扫视和画面切换时间。时间轴不按实际时长缩放。水滴表示该层确认后发放液体奖励，图标大小不编码奖励量。

抽查 Xixi BHV 和 Yaya MVB 分别 19 和 20 个 Mask 场次的首条 `BHV/VariableChanges` 配置，`hold_start_point_time` 为 200 ms，`refix_point_hold_time` 和 `hold_target_time` 均为 300 ms。不同场次的 `pre_show_up_time` 有 1,800 和 2,000 ms 两种设置，因此图中不统一标注固定探索时间。逐层发奖参见 [任务海报](../../docs/cosyne_mvb_mask_2027.pdf)。

**b** After central fixation, the monkey freely inspected the tree and returned its gaze to the centre to end exploration. The central marker disappeared, cueing path selection. At each level, the monkey fixated one of two available nodes for 300 ms and received the corresponding liquid reward (blue drop). Only the selected subtree remained available at the next level. This example illustrates the sequence of events. Intervals are not drawn to scale.

## Panels c 和 d

运行 `PYTHONPATH=src:. python -m scripts.figure1.panels_cd` 生成 c、d 两张单图。汇总表和逐记录日统计位于 `data/paper/figure1/`。

本版使用全部 50,262 条有效 trial，Xixi 22,228 条，Yaya 28,034 条。按猴子和条件分别汇总，每个 trial 权重相同。Yaya 的 Mask 数据仅使用 MVB 中 reveal_radius = 2.4 的 trial。用八条路径实际奖励的最大值判断最优，允许并列。当前样本每条 trial 均有唯一最优路径。Top 2 包括 Top 1，选择的路径奖励达到八条路径奖励的第二大值即计入，所有并列第二的路径均保留。各组 Top 2 的随机选择率为 41.4% 至 43.0%，详见汇总表 top2_chance 列。探索注视合并连续重复节点，保留回访和零注视，排除中心和路径执行期注视。

按记录日做 10,000 次有放回重采样，取均值分布的第 2.5 和 97.5 百分位作为逐点 95% 置信区间。每次按抽到的记录日汇集 trial 再计算三个指标，四种 Mask 条件共用一组抽样记录日。Xixi 和 Yaya 的 Mask 分别有 19 和 24 个记录日。Yaya No mask 有 20 个记录日。Xixi No mask 只有一个可识别的场次编号，按 trial 重采样，不能估计记录日间的变异。两只猴子分开统计，区间不能解释为对猴群的推断。横轴 Contrast 按类别排列。No mask 与四个 Mask 条件连线展示，来自不同批次，重采样时分开处理。

**c,d** Choice rates for the highest-reward path (filled markers, solid lines) and the top two paths (open markers, dashed lines, including all ties at the second-highest reward) (c) and exploratory fixations per trial (d) by contrast. Coloured markers show trial-weighted means. Error bars indicate pointwise 95% bootstrap confidence intervals resampled by recording day, except for Xixi’s no-mask condition, where only trial-level resampling was possible. Panel c shows Xixi (left) and Yaya (right). Grey lines show chance performance under uniform random choice. The solid line indicates Top 1 (12.5%). The dashed line indicates the mean fraction of paths qualifying for Top 2 at each contrast, including ties (41.4–43.0%). No-mask trials were collected separately.

## Panel e

运行 `PYTHONPATH=src:. python -m scripts.figure1.panel_e` 生成[两层最优分支选择率](../../figures/paper/figure1/e_branch_levels.png)和[统计表](../../data/paper/figure1/e_branch_levels.csv)。数据与 c、d 相同。

每一步比较两个可选分支各自能获得的最高剩余总奖励。第一层比较两侧的最优三节点总分。第二层沿猴子实际选中的第一层分支，比较各候选节点的即时奖励加上其两个子节点中的较大奖励。即使第一层选错，第二层也计入。即时奖励较大的分支若有更高的剩余总分，记为一致。若有更低的剩余总分，记为冲突。第二层排除即时奖励相同但最高剩余总分不同的 1,386 次选择，以及最高剩余总分相同的 4,606 次选择。

**e** Probability of selecting the branch with the highest attainable remaining reward at the first (teal circles) and second (purple triangles) choices. At the second choice, branches were evaluated within the subtree actually entered. The higher immediate reward favoured the optimal branch on congruent trials (solid) and the other branch on incongruent trials (dashed). The grey line marks chance (50%). Error bars show pointwise 95% bootstrap confidence intervals as in c and d.

## 补充图与统计

[补充图](../../figures/paper/figure1/supp/)只输出 PNG。对应的[代码](../../scripts/figure1/supp)和[统计表](../../data/paper/figure1/supp/)单独保存。以下命令按顺序运行，矩阵相似度分析读取分条件混淆矩阵表。

```bash
export PYTHONPATH=src:.
python -m scripts.figure1.supp.conditional_errors
python -m scripts.figure1.supp.choice_confusion
python -m scripts.figure1.supp.path_patterns
python -m scripts.figure1.supp.choice_similarity
```

| 模块 | 内容 |
|---|---|
| `conditional_errors` | [逐层条件错误率合图](../../figures/paper/figure1/supp/conditional_error_by_choice_level.png)和[统计表](../../data/paper/figure1/supp/conditional_error_by_choice_level.csv) |
| `choice_confusion` | 两只猴子分开与合并的混淆矩阵，以及五个条件各自的 4×18 矩阵 |
| `path_patterns`、`choice_similarity` | 路径类型计数以及 Mask 条件间的矩阵相似度与置换检验 |

### 逐层条件错误率

每行代表客观最优路径的局部奖励结构。C 表示该层的最优路径节点比同胞奖励高，I 表示比同胞奖励低。L1、L2、L3 是选择阶段依次确认的三个层级。每个格子显示该层首次偏离最优路径的次数（`errors`）除以到达这一层前仍沿最优路径的试次数（`eligible`），以百分比标注。CSV 的 `error_rate` 以 0 至 1 表示。分母为零时显示横线。

一旦选错，后续选择不再参与统计，包括错误分支上的同等奖励选择。三列分母不同，各行无需加总为 100%。同一行三个条件正确率相乘等于该组最优选择率。跨层比较时应考虑前序选择造成的样本筛选。

Conditional probability of deviating from the highest-reward path at each choice level. Each row describes the optimal path, with C and I indicating a higher or lower immediate reward than the sibling node, respectively. Each percentage includes only trials in which all preceding choices were optimal.
