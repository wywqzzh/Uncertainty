# Figure 4c · 兄弟节点间的相对注视权重

用 `PYTHONPATH=src:. python -m paper.figure4.sibling_weights` 重绘。仅读取六份正式 Belief Search 拟合的注视矩阵。每只猴子的三列分别为 No mask、c=1，以及共用同一矩阵的 c=0.25、0.125、0.0625。

纵轴左边是候选注视节点的层级，右边是同侧输入节点的层级。对于节点 j、其兄弟 s 和输入节点 k，取 W[j,k] − W[s,k]。该差值为固定其他输入时，节点 k 的归一化价值（上排）或归一化熵（下排）增加一单位对应的 log(P(j)/P(s)) 变化。先对每个候选节点同侧指定层级的输入节点取平均，再对两侧及各兄弟对等权平均。第一、二、三层分别有 1、2、4 对。第一层的权重适用于任何决策时刻，不局限于首次注视。

横线连接零点与估计值，不表示置信区间。图中未按真实访问频率或特征变化幅度加权。跨层权重反映模型敏感性，无法单独验证显式前瞻规划。

[图](../../figures/paper/figure4/c_sibling_weights.png) · [层级均值](../../data/paper/figure4/drafts/sibling_choice/weights/by_level.csv) · [各兄弟对](../../data/paper/figure4/drafts/sibling_choice/weights/by_pair.csv) · [各节点及权重指纹](../../data/paper/figure4/drafts/sibling_choice/weights/by_node.csv)
