# 三种正式模型的验证集模拟

使用 [正式拟合](../fits/README.md) 的最佳参数，按冻结划分中的验证任务配对。每个任务每个模型独立生成 128 次，基础随机种子为 1234。按数据集和模型拆分随机数流，重复编号用于定位轨迹。各模型间通过数据集名和 trial ID 配对。

- `belief_search/` 从中心初始观察开始，只输入任务奖励布局和条件。模型逐步抽取 STOP 或继续，继续时抽取下一眼，停止后抽取一条路径。保留零次注视及模型原生的连续重复注视。到达安全上限 128 次时仍允许做一次停止决策，若决定继续则记录截断。
- `hybrid/` 同样自主决定首眼、后续注视、停止和选择。注视只用模拟访问历史，排除连续重复。使用 `python scripts/simulate_formal.py --hybrid-only` 补充已有模拟时，单独生成 `hybrid/summary.csv`，原汇总不变。
- `tree_history/` 固定每个 trial 的真实注视长度。零次注视的序列为空。其余序列按对应训练组中非空 trial 的首眼经验频率抽取第一眼，低对比度组先分别计算三个条件的频率再等权平均。从第二眼开始，按模拟历史和已拟合的转移矩阵、四项历史系数从其余 13 个节点抽样。该模型只生成注视序列。
- `summary.csv` 逐条件记录验证 trial 数、模拟次数、平均注视次数和截断数。树模型的注视次数由设计固定，不能据此评估停止预测。

## 读取

每个目录包含 10 个以数据集命名的 NPZ 文件。示例提取第一次模拟中第一个任务的有效注视节点和所选路径。

```python
import numpy as np

with np.load("data/simulation/belief_search/Xixi5_dedup.npz") as data:
    length = data["lengths"][0, 0]
    gaze = data["fixations"][0, 0, :length]
    if not data["truncated"][0, 0]:
        path = data["paths"][data["choice"][0, 0]]
```

| 字段 | 含义 |
|---|---|
| trial_ids、node_values、paths | 验证 trial ID、每个任务的 14 个节点奖励、八条路径的节点编号。树模型文件中的奖励仅用于后续对齐分析 |
| fixations | 维度为重复次数 × trial 数 × 注视顺序，节点编号 1–14，填充为 −1 |
| lengths | 维度为重复次数 × trial 数，记录有效注视次数 |
| choice、truncated | 主模型和混合基线保存。路径索引 0–7，截断时为 −1 |
| first_probs | 仅树模型保存。节点 1–14 对应的首眼抽样概率 |
| seed、base_seed、state_sha256、input_sha256 | 抽样种子、基础种子、拟合权重和验证输入指纹 |

在项目根目录运行 `python scripts/simulate_formal.py --device cuda --output /tmp/formal_replay` 可在新目录复现。已有文件不会被覆盖。统计不确定性时以原始 trial 为单位，不能将 128 次重复视为 128 个独立行为样本。
