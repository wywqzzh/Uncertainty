# 新论文图

每张图按编号组织代码、统计表和输出图片。当前图稿包括[图 1 的行为问题与布局](figure1/README.md)和[图 2 的信念引导搜索模型](figure2/caption.md)。[早期故事大纲](story.md)保留原先的顺序，当前版本把模型介绍提前到图 2。

| 位置 | 用途 |
|---|---|
| `paper/figure1/` | 图的设计、分析和绘图代码 |
| `data/paper/figure1/` | 从正式数据生成的统计表、样本量与来源记录 |
| `figures/paper/figure1/` | 正式 panel a–e，每张保留 PNG、PDF 和 SVG |
| `paper/figure2/` | 模型回放、验证统计、绘图代码与英文图注 |
| `data/paper/figure2/` | 观测曲线、示例信念、决策概率、验证准确率和停止 AUC |
| `figures/paper/figure2/` | [图 2 合图](../figures/paper/figure2/figure2.pdf)和 a–d 单图，各有 PNG、PDF 和 SVG |
| `paper/figure3/` | [选择准确率](figure3/panel_a.py)和[停止 AUC](figure3/panel_b.py)的信念模型与历史模型对照 |
| `paper/figure4/` | [价值和不确定性如何引导探索方向](figure4/README.md)，比较真实与模拟的注视方向、行为回归和探索权重 |
| 各目录下的 `supp/` | 补充图代码、统计表和 PNG 图片 |

真实行为来自 [任务数据](../docs/task.md)。后续模型分析使用 [正式拟合](../data/fits/README.md) 与 [验证集模拟](../data/simulation/README.md)。旧论文的代码和产物保留在本地 `bak/`。

### 图 3c　信念参与探索时的预测表现

[图 3c](../figures/paper/figure3/c_belief_vs_hybrid.pdf) 比较信念引导搜索模型和 Hybrid。两者分别联合拟合注视、停止和路径选择，都更新奖励信念。Hybrid 的下一眼只使用树结构和访问历史。停止时的节点确定性由各模型自己的下一眼策略加权，因此两个模型即使使用相同的停止公式，也可能得到不同的停止预测。

在项目根目录运行 `PYTHONPATH=src:. python -m paper.figure3.panel_c`。脚本核对两模型的训练与验证划分、输入指纹、所选轮次及真实试次，用冻结的验证预测生成 [逐条件统计表](../data/paper/figure3/c_belief_vs_hybrid.csv)。左列从第二眼开始，在排除当前位置后的 13 个节点中计算 Top 1 和 Top 2，按有效转移计数。中列显示 ROC-AUC 和按可比较样本对数加权的 I/D AUC。右列在猴子实际停止时对八条路径排名，按试次计数。

误差条为 10,000 次配对重采样的逐点 95% 区间。星号对应同色指标的双侧配对置换检验。每次以整个 session 为单位交换两模型的预测，Xixi No mask 只有一个可用的 session 标签，改用完整试次并抽样 100,000 次置换。图 3c 的 60 项比较单独做 Holm 校正，`*`、`**`、`***` 分别对应校正后 p < 0.05、0.01、0.001。空白表示未达显著。表中差值为主模型减 Hybrid，low 和 high 为差值的逐点区间。

### 图 3d–g　闭环模拟与真实行为

[完整图 3](../figures/paper/figure3/figure3.pdf)和[分页版](../figures/paper/figure3/figure3_print.pdf)将 a–c 的真实历史条件预测与 [d–g 的自主行为](../figures/paper/figure3/dg_behavior.pdf)放在同一张图中。运行 `PYTHONPATH=src:. python -m paper.figure3.panels_dg`，使用已生成的 a–c 统计表和正式验证集模拟。主模型为每个任务生成 128 条轨迹，检查权重、输入指纹、trial ID、节点奖励、路径顺序和截断状态。主模型自行生成注视、停止与选择。固定真实长度的 Tree + History 不参与此处对比。

- **d** 每个条件的注视次数概率分布。合并相邻的相同节点，保留非连续回访和零注视。No mask 使用独立坐标范围，四个 mask 条件共用坐标范围。20+ 只在图中合并右尾，CSV 保存各整数次数的概率。e 表中的 mean_raw 与 mean_fixations 分别为合并前后的平均次数。
- **e** 根据客观路径总奖励排序。实线为选择最高奖励路径，虚线为至少达到第二高奖励的比例，包含第一名及并列第二名。与 a、c 预测猴子选择的命中率区分。
- **f** [第一层奖励与向下探索](../figures/paper/figure3/f_descend.pdf)。当前第一层节点的奖励分为 1–2、3–4、5–6 三档。每档先合并转移次数，再计算比例。只统计离开该节点且有下一眼的转移。下一眼看向其任一第二层或第三层后代均计为深入。按条件与起点分层，用真实低奖励与高奖励转移数的重叠权重 `n_low × n_high / (n_low + n_high)` 合并，真实和模拟使用相同权重。每档只使用有观测的分层。
- **g** [第一层分支的注视分配](../figures/paper/figure3/g_gaze_share.pdf)。在第一层奖励不等、且至少注视一次后代的轨迹中，分别计算第二、三层注视分配给低奖励和高奖励分支的比例，再对轨迹求均值。无需先看第一层。

d、e 各占一行，e 左侧为 Xixi，右侧为 Yaya。f、g 并排，每个面板上排为 Xixi，下排为 Yaya，左列为 No mask，右列合并四个 Mask 条件。d–g 只展示猴子和 Belief-guided。e–g 的误差条为 10,000 次配对重采样的逐点 95% 区间，以 session 为单位。Xixi No mask 仅一个 session，改用 trial。每个任务的模拟重复一起重采样。d–g 仅作描述性比较。

### 图 3 补充图

同一命令生成 [supp 目录](../figures/paper/figure3/supp/) 的四张 PNG，统计表保存在 [data/paper/figure3/supp](../data/paper/figure3/supp/)。

- f、g 按五个条件分列，同时展示第一层和第二层。f 按 1–2、3–4、5–6 合并。第二层的后代是直接子节点，g 在每对有后代注视且奖励不等的兄弟节点内计算注视占比。
- h 为每个条件下两侧第一层分支的后代均被注视过的 trial 比例，分母包括零注视 trial。
- i 按各自第二、三层注视总次数分组，计算两侧均被探索的比例。No mask 画 2–4 次，Mask 画 4–7 次，n 标注真实 trial 数。缺少观测时留空。
