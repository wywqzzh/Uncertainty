# 主模型与 Hybrid 的验证集模拟

使用 [正式拟合](../fits/README.md) 的最佳参数，按冻结划分中的验证任务配对。每个任务每个模型独立生成 128 次，基础随机种子为 1234。按数据集和模型拆分随机数流，重复编号用于定位轨迹。各模型间通过数据集名和 trial ID 配对。

- `belief_search/` 从中心初始观察开始，只输入任务奖励布局和条件。模型逐步抽取 STOP 或继续，继续时抽取下一眼，停止后抽取一条路径。保留零次注视及模型原生的连续重复注视。到达安全上限 128 次时仍允许做一次停止决策，若决定继续则记录截断。
- `hybrid/` 同样自主决定首眼、后续注视、停止和选择。注视只用模拟访问历史，排除连续重复。使用 `python scripts/simulation/simulate_formal.py --hybrid-only` 补充已有模拟时，单独生成 `hybrid/summary.csv`，原汇总不变。
- 新生成的 `summary.csv` 汇总各条件的任务数、轨迹数、平均注视次数与截断数。原始汇总按生成时的格式保留。

## 读取

`belief_search/` 和 `hybrid/` 各包含 10 个以数据集命名的 NPZ 文件。示例提取第一次模拟中第一个任务的有效注视节点和所选路径。

```python
import numpy as np

with np.load("data/simulation/belief_search/Xixi15_dedup.npz") as data:
    length = data["lengths"][0, 0]
    gaze = data["fixations"][0, 0, :length]
    if not data["truncated"][0, 0]:
        path = data["paths"][data["choice"][0, 0]]
```

| 字段 | 含义 |
|---|---|
| trial_ids、node_values、paths | 验证 trial ID、每个任务的 14 个节点奖励、八条路径的节点编号。 |
| fixations | 维度为重复次数 × trial 数 × 注视顺序，节点编号 1–14，填充为 −1 |
| lengths | 维度为重复次数 × trial 数，记录有效注视次数 |
| choice、truncated | 主模型和混合基线保存。路径索引 0–7，截断时为 −1 |
| seed、base_seed、state_sha256、input_sha256 | 抽样种子、基础种子、拟合权重和验证输入指纹 |

在项目根目录运行 `python scripts/simulation/simulate_formal.py --device cuda --output /tmp/formal_replay` 可在新目录复现。已有文件不会被覆盖。统计不确定性时以原始 trial 为单位，不能将 128 次重复视为 128 个独立行为样本。

## 全量行为模拟

指定 `--dataset Xixi15_dedup` 可仅运行一个条件，输出到新目录。经授权后，在同一目录用 `--all-trials --dataset Xixi15_dedup --validation-dir <输出目录>/belief_search --output <输出目录>` 生成全量主模型模拟。按任务编号核对并复用验证缓存，其余布局按划分和批次使用独立随机流。该命令包含留出任务的布局，不执行 TEST 预测。

[全量汇总](all/belief_search/summary.csv)共 58,914 个任务。每个任务保存 128 条轨迹，论文行为对照只用第一条。Xixi15 的 1,489,408 条轨迹均未截断。
