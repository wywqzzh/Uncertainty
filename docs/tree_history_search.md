# 树搜索基线 B＋History

正式流程用 `python scripts/fit_formal.py` 运行。每只猴子按 No mask、c=1、低对比度三组拟合，保存到 `data/fits/tree_history/`。低对比度组中 0.25、0.125、0.0625 共享所有参数。第 c 个条件有 n_c 次训练转移，每次转移的权重为各条件平均转移数除以 n_c，使各条件的总权重相同且保留训练转移总权重。单条件权重为 1。验证按条件分别报告，不给事件加权。

给定真实首眼，从第二眼开始拟合 `B[i,j] + beta @ history[t,j]`。当前节点外有 13 个候选，
每行固定编号最大的可选节点分数为零。168 个 B 参数和四个历史系数一起优化。
训练时对 B 的每个允许转移加 0.5 个伪计数，以平滑的节点对矩阵初始化 B，历史系数从零开始。

| 历史项 | 定义 |
| --- | --- |
| unvisited | 当前前缀尚未访问候选节点 |
| frontier | 候选未访问且其父节点已访问，中心 0 不计为已访问 |
| recency | 已访问候选为距最后一次访问的眼数倒数，未访问候选为 0 |
| coverage_switch | 候选在对侧时，取当前侧已访问的不同节点数除以 7，否则为 0 |

历史系数的标准误计入同时估计的 B。用包含 B 伪计数贡献的 Hessian 计算 session 聚类 sandwich 协方差，
再乘以 G/(G-1)。单 session 时以 trial 聚类。正式拟合保存协方差和聚类自由度。

## 逐条件历史分析

原分析报告自由度 G-1 的双侧 Wald t 近似、未校正 95% 区间，
对十个条件的四项系数做 Holm 校正。联合 Wald F 检验对十个条件单独校正。
覆盖系数对应当前侧覆盖从 0 到 1，其他分数给定时每多覆盖一个节点使跨侧相对同侧的赔率乘以 exp(coefficient/7)。

`exploration/tree_history_search_pairwise/tables/fits.json` 保存十个条件的拟合参数和协方差。
历史项估计及联合检验见 `coefficients.csv` 和 `joint_tests.csv`，对应图为 `figures/history_coefficients`。

从项目根目录使用 `PYTHONPATH=src:. python -m analysis.behavior.tree_search --help` 查看入口。
脚本沿用图 2 一阶转移模型的 TRAIN 和 VALIDATION 划分，按猴子和条件分别拟合。运行时可用 `--output-dir` 指定独立的输出目录。

使用 `PYTHONPATH=src:. python -m unittest tests.models.test_tree_search` 运行数值测试。
