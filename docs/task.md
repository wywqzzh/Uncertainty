# 任务与当前数据

## 任务结构

被试在树状任务中通过眼动采样奖励信息，自主结束探索，再选择一条路径。任务包含14个奖励节点和中心点0；中心点用于启动与阶段过渡，不计入路径奖励，也不进入处理后的有效注视序列。

![节点编号与树结构](../figures/task.png)

节点编号和8条合法路径固定：

| 左侧路径 | 右侧路径 |
|---|---|
| 1–3–7 | 2–5–11 |
| 1–3–8 | 2–5–12 |
| 1–4–9 | 2–6–13 |
| 1–4–10 | 2–6–14 |

六种图形对应价值1至6：五角星、三角形、圆形、半圆形、菱形、五边形。每个trial重新分配各节点的图形，允许重复。路径奖励是三个节点价值之和，范围3至18。

## 决策过程

1. 被试注视中心点，启动trial。
2. 进入自由探索，可注视任意任务节点；探索时长不固定。
3. 被试结束探索并回到中心，进入选择阶段。
4. 按树的层级依次确认三个节点，形成最终路径。

全部图形在探索时呈现，但呈现不等于已准确识别。当前mask实验用contrast控制未注视图形的清晰度，contrast越低越模糊；相关原始设置包括reveal_radius和reveal_hold_time。

数据预处理将首次事件20到其后首次事件22之间作为探索窗口，采用左闭右开区间。选择阶段的注视不并入探索序列。预处理与模型统一使用BHV几何布局，拟合配置为scale=1、layout=bhv；整体尺度不改变图形形状。末端边水平或垂直，全部树边等长，节点与路径顺序固定。历史tilted坐标与真实实验不符，对应模型结果需要重新拟合。

## 支持的数据与当前结果

| 被试 | 基础数据 | Contrast条件 |
|---|---|---|
| Xixi | Xixi5_dedup | 1、0.25、0.125、0.0625 |
| Yaya | Yaya20_dedup | 1、0.25、0.125、0.0625 |

基础数据不是四个contrast文件的合并。当前基准使用`data/processed/Xixi_mask_bhv/`与`data/processed/Yaya_mask_mvb/`各四份dedup文件，加上`data/processed/Xixi5_dedup.joblib`和`data/processed/Yaya20_dedup.joblib`。Xixi5使用现有processed文件，当前预处理入口不重建它。原Xixi15、Yaya_mask_bhv等来源仍保留在原始与processed数据中，但不参加本轮基准或汇总。状态见`data/bayesian_dynamic_decision/summary/dataset_status.csv`。

## 处理后的trial

- `node_values`：按节点1..14排列的14个价值。
- `fixation_seq`：探索阶段的任务节点序列，只包含1..14，可为零长度。
- `chosen_path`、`optimal_path`：实际选择与奖励最优路径。
- `trial_uid`、`session_id`、`session_trial_index`：任务标识与会话信息。
- `choice_valid`：实际选择是否为八条合法路径之一，不表示是否选对最优路径。

原始序列保留重复注视；dedup只合并连续重复，例如`1,1,3,1`变为`1,3,1`。它不会删除回访。

处理保留无效选择trial以便核查；拟合、模拟任务配对和机制分析只使用`choice_valid=True`的trial。`trial_error`不单独决定这一筛选。合法但非最优的选择参与训练和评价；零注视但选择合法的trial也保留。

## 模型与评价的关系

模型联合预测下一注视节点、停止时刻和最终路径。预测准确率衡量模型是否预测到被试行为；任务表现中的最优路径率衡量是否选择了高奖励路径，二者定义不同。

当前处理文件保存注视节点顺序，没有逐眼起止时间或持续时间，因此不能从这些文件计算真实反应时或注视时长分布。需要这些量时，应回到原始眼动与事件记录。

处理算法见[眼动与数据处理](eye_movement_processing.md)，模型与loss见[模型说明](bayesian_dynamic_decision_model.md)，统计图定义见[机制比较](mechanism_comparison.md)。
