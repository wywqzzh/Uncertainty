# Figure 4c · 兄弟节点间的注视偏好敏感度

图中并列展示[价值敏感度](../../figures/paper/figure4/c_value_weights.pdf)与[不确定性敏感度](../../figures/paper/figure4/c_entropy_weights.pdf)。上排为 Xixi，下排为 Yaya。两列分别为 c=1 和共用同一矩阵的 c=0.25、0.125、0.0625。

每个矩阵的行表示候选注视节点的层级，列表示同侧输入节点的层级。两轴按 L3、L2、L1 排列，对角线是节点自身的权重，下三角是后代节点的权重。上三角的空白表示该层级组合不在本分析范围内。

对于节点 j、其兄弟 s 和输入节点 k，取 W[j,k] − W[s,k]。该差值为固定其他输入时，节点 k 的归一化价值或归一化熵增加一单位对应的 log(P(j)/P(s)) 变化。先对每个候选节点同侧指定层级的输入节点取平均，再对两侧及各兄弟对等权平均。第一、二、三层分别有 1、2、4 对。第一层的权重适用于任何决策时刻，不局限于首次注视。

所有矩阵采用相同的 −8 到 +8 对称色标，蓝色为负，白色为零，红色为正。格内数字为平均敏感度，即同侧与竞争节点的权重差在对应层级的平均值。图中未按真实访问频率或特征变化幅度加权。跨层权重反映模型敏感性，无法单独验证显式前瞻规划。

仅从现有层级均值重绘可运行 `PYTHONPATH=src:. python -c "from scripts.figure4.sibling_weights import OUT, draw; import pandas as pd; draw(pd.read_csv(OUT / 'by_level.csv'))"`。需要从四份 Mask 正式拟合重新提取权重时使用 `PYTHONPATH=src:. python -m scripts.figure4.sibling_weights`。

[图](../../figures/paper/figure4/c_sibling_weights.png) · [层级均值](../../data/paper/figure4/weights/by_level.csv) · [各兄弟对](../../data/paper/figure4/weights/by_pair.csv) · [各节点及权重指纹](../../data/paper/figure4/weights/by_node.csv)
