# 论文图 1–5

[正文合订 PDF](../figures/paper/figures_1-5.pdf) 共七页，所有页面宽 183 mm。图 3 分为预测与行为复现两页，图 4 分为探索与最终选择两页。各图的研究问题、样本量和结果见[正文提纲](story.md)。生成各面板后，在项目根目录运行 `PYTHONPATH=src:. python -m scripts.assemble` 更新合图和合订 PDF。

## 图例与读图约定

[公共样式](../scripts/shared/style.py)规定了被试、数据来源和机会水平的图例。蓝色和橙色用于区分 Xixi 和 Yaya。比较真实与模拟行为时，黑色圆点表示 Monkey，青绿色方块表示 Belief。图 3d、f、g 和图 5a、b、d 用实线与虚线进一步区分来源。

图 1c 和图 3e 按实际路径奖励排名。实线实心表示最优，虚线空心表示奖励排在前两名，包含次高奖励的全部并列路径。图 2d 和图 3a、c 的 Top 1 和 Top 2 按模型预测概率排名。两种排名的随机基线分别计算。

图 1c 和图 3e 的猴子行为点估计相同。图 1c 沿用行为统计的 bootstrap，图 3e 对真实与模拟行为配对重采样，区间端点会略有差异。

[脚本目录](../scripts/README.md)列出各图的运行命令。`paper/figureN/` 保留设计、图注与分析说明。

| 位置 | 用途 |
|---|---|
| [scripts/figure1/](../scripts/figure1/) | 任务示意图、行为分析与绘图 |
| `data/paper/figure1/` | 从正式数据生成的统计表、样本量与来源记录 |
| `figures/paper/figure1/` | 正式 panel a–e，每张保留 PNG、PDF 和 SVG |
| [scripts/figure2/](../scripts/figure2/) | 模型回放与绘图，另见[英文图注](figure2/caption.md) |
| `data/paper/figure2/` | 观测曲线、示例信念、决策概率、测试准确率和停止 AUC |
| `figures/paper/figure2/` | [图 2 合图](../figures/paper/figure2/figure2.pdf)和 a–d 单图，各有 PNG、PDF 和 SVG |
| [scripts/figure3/](../scripts/figure3/) | [选择准确率](../scripts/figure3/panel_a.py)和[停止 AUC](../scripts/figure3/panel_b.py)的信念模型与历史模型对照 |
| [scripts/figure4/](../scripts/figure4/) | [价值和不确定性如何引导探索与选择](figure4/README.md)，比较真实与模拟的分支偏好、探索权重和跨阶段回归系数 |
| [scripts/figure5/](../scripts/figure5/) | [何时停止搜索，继续搜索时看哪里](figure5/README.md)，[图 5 合图](../figures/paper/figure5/figure5.pdf)涵盖停止和后续搜索两组分析 |
| 各目录下的 `supp/` | 补充图代码、统计表和 PNG 图片 |

图 2d 和图 3a–c 使用 8,843 个测试试次的冻结统计表，重绘时不触发模型评估。图 1 和图 3d–g 覆盖全部 58,914 个有效试次，图 4 的行为分析使用其中 34,107 个 Mask 试次。全量行为分析包含训练数据，不能作为独立的样本外预测证据。

[全量模拟](../data/simulation/all/belief_search/summary.csv)为每个任务保留 128 条闭环轨迹。图 3、4、5 的行为对照通过 [load_single_draw](../scripts/shared/samples.py) 固定选取第一条（索引 0），注视、停止和最终选择来自同一条轨迹。每个真实任务对应一次模拟。有效分叉或停止事件数取决于各自的轨迹。图 5 的行为比较使用四个 Mask 条件的 5,116 个验证任务，图 5c 逐条件分析含 No mask 的 8,837 个验证试次，[15 类特征 CPD 附图](../figures/paper/figure5/supp/c_stop_cpd.pdf)合并四个 Mask 条件。两项分析中的辅助回归仅在训练集拟合。训练任务按冻结顺序每批最多 768 个，随机种子由 NumPy SeedSequence 根据 1234、数据集序号、1 和批次序号生成。验证和测试任务复用已有模拟，按试次编号核对并合并。

日常绘图只读取 [图 2d](../data/paper/figure2/d_test.csv) 和 [图 3a–c](../data/paper/figure3/) 的冻结预测统计。仅在获准重新评估测试集时，使用独立入口 `PYTHONPATH=src:. python -m scripts.prediction_tables --evaluate-test --output 新目录` 复算这五张表。该命令要求新建目录，避免覆盖正式结果。

### 图 3a–b　信念模型与历史模型

[图 3a](../figures/paper/figure3/a_choice_accuracy.pdf) 和 [图 3b](../figures/paper/figure3/b_stop_auc.pdf) 以实心柱表示信念模型（Belief），空心柱表示对应的历史模型（History）。图 3a 中的虚线分别表示在八条路径中随机猜测的 Top 1 和 Top 2 命中率（12.5% 和 25%）。图 3b 的 AUC 纵轴从 0.5 开始。误差条表示各模型的逐点 95% 置信区间，括号上的星号表示两模型的配对比较经 Holm 校正后达到显著。

图 3a–c 统一用深蓝表示 Top 1 或 ROC-AUC，浅蓝表示 Top 2 或 I/D AUC。

### 图 3c　信念参与探索时的预测表现

[图 3c](../figures/paper/figure3/c_belief_vs_hybrid.pdf) 比较信念引导搜索模型和 Hybrid。两者分别联合拟合注视、停止和路径选择，都更新奖励信念。Hybrid 的下一眼只使用树结构和访问历史。停止时的节点确定性由各模型自己的下一眼策略加权，因此两个模型即使使用相同的停止公式，也可能得到不同的停止预测。

在项目根目录运行 `PYTHONPATH=src:. python -m scripts.figure3.panel_c`。脚本直接读取两模型配对测试的 [逐条件统计表](../data/paper/figure3/c_belief_vs_hybrid.csv)。左列从第二眼开始，在排除当前位置后的 13 个节点中计算 Top 1 和 Top 2，按有效转移计数。中列显示 ROC-AUC 和按可比较样本对数加权的 I/D AUC。右列在猴子实际停止时对八条路径排名，按试次计数。

柱高为信念模型减 Hybrid 的差值，正值表示信念模型表现更好。左、右列为准确率差，单位是百分点（pp），中列为 AUC 差。误差条为 10,000 次配对重采样得到的差值的逐点 95% 置信区间。柱上星号对应双侧配对置换检验。每次以整个 session 为单位交换两模型的预测。图 3c 的 60 项比较单独做 Holm 校正，`*`、`**`、`***` 分别对应校正后 p < 0.05、0.01、0.001。空白表示未达显著。

### 图 3d–g　闭环模拟与真实行为

[完整图 3](../figures/paper/figure3/figure3.pdf)和[分页版](../figures/paper/figure3/figure3_print.pdf)将 a–c 的真实历史条件预测与 [d–g 的自主行为](../figures/paper/figure3/dg_behavior.pdf)放在同一张图中。运行 `PYTHONPATH=src:. python -m scripts.figure3.panels_dg`，使用已生成的 a–c 统计表和正式全量模拟。使用 58,914 个真实任务及对应的 58,914 条模拟轨迹，检查权重、输入指纹、trial ID、节点奖励、路径顺序和截断状态。主模型自行生成注视、停止与选择。

- **d** 每个条件的注视次数概率分布。合并相邻的相同节点，保留非连续回访和零注视。No mask 使用独立坐标范围，四个 mask 条件共用坐标范围。20+ 只在图中合并右尾，CSV 保存各整数次数的概率。e 表中的 mean_raw 与 mean_fixations 分别为合并前后的平均次数。
- **e** 根据客观路径总奖励排序。实线为选择最高奖励路径，虚线为至少达到第二高奖励的比例，包含第一名及并列第二名。与 a、c 预测猴子选择的命中率区分。
- **f** [第一层奖励与向下探索](../figures/paper/figure3/f_descend.pdf)。当前第一层节点的奖励分为 1–2、3–4、5–6 三档。每档先合并转移次数，再计算比例。只统计离开该节点且有下一眼的转移。下一眼看向其任一第二层或第三层后代均计为深入。按条件与起点分层，用真实低奖励与高奖励转移数的重叠权重 `n_low × n_high / (n_low + n_high)` 合并，真实和模拟使用相同权重。每档只使用有观测的分层。
- **g** [第一层分支的注视分配](../figures/paper/figure3/g_gaze_share.pdf)。在第一层奖励不等、且至少注视一次后代的轨迹中，分别计算第二、三层注视分配给低奖励和高奖励分支的比例，再对轨迹求均值。无需先看第一层。

d、e 各占一行，e 左侧为 Xixi，右侧为 Yaya。f、g 并排，每个面板上排为 Xixi，下排为 Yaya，左列为 No mask，右列合并四个 Mask 条件。d–g 只展示 Monkey 和 Belief。e–g 的误差条为 10,000 次配对重采样的逐点 95% 区间，以 session 为单位。每个真实任务与其配对的单条模拟轨迹一起重采样。d–g 仅作描述性比较。

### 图 3 补充图

同一命令生成 [supp 目录](../figures/paper/figure3/supp/) 的四张 PNG，统计表保存在 [data/paper/figure3/supp](../data/paper/figure3/supp/)。

- f、g 按五个条件分列，同时展示第一层和第二层。f 按 1–2、3–4、5–6 合并。第二层的后代是直接子节点，g 在每对有后代注视且奖励不等的兄弟节点内计算注视占比。
- h 为每个条件下两侧第一层分支的后代均被注视过的 trial 比例，分母包括零注视 trial。
- i 按各自第二、三层注视总次数分组，计算两侧均被探索的比例。No mask 画 2–4 次，Mask 画 4–7 次，n 标注真实 trial 数。缺少观测时留空。

## Xixi No mask 数据版本

Xixi15 取代 Xixi5，训练、验证和测试分别有 8,145、1,745 和 1,746 个任务。主模型、Hybrid、History Choice 和 History STOP 按同一划分配对。四个模型冻结后只评估了这一个条件。其他条件复用已有测试表。图 3 的两个检验族重新计算 Holm 校正，未更改其他条件的原始 p 值。图 1c–e 和图 3 分支统计使用[保存的随机流起点](../configs/bootstrap_after_no_mask.json)，避免第一组场次数变化影响后面九组的置信区间。

[去掉 STOP 损失的补充模型](../analysis/stop_without_stop_loss/README.md)单独训练，仅用于训练和验证分析。参数恢复实验仍对应替换前的数据版本。
