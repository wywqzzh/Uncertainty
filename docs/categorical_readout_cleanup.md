# Categorical 读出整理进度

目标：保留完整 Bayesian belief 更新，正式读出收敛为 local、linear、mlp。
MI、path gain、遗忘、bias、rank/accuracy loss 和已有实验结果保留。

## 已完成：抽取与对照

- 新增 `categorical/readout.py`，集中全局输入、线性映射和 tanh MLP 构造。
- 原实验的 R4/R5 调用上述实际实现，不复制网络数学。
- 保持均值除以6、float64、网络层顺序、初始化随机数消耗和权重顺序。
- 添加独立固定公式及初始化回归测试；不以新旧入口调用同一个函数作为唯一正确性依据。
- 没有修改真实 belief 更新、损失、数据、结果文件或启动正式拟合。
- 验证：uncertainty 环境已有读出测试34项通过（6项Torch跳过），新增测试
  4项通过（1项Torch跳过）；BayesianBrain 环境完整读出相关50项全部通过。

## 尚未完成

1. 将三种读出接入正式生成模型、缓存评分、模拟和拟合配置。
2. 统一 MI/path gain 加性项、动态 bias 与三种读出的梯度路径。
3. 迁移正式拟合、保存、回放和诊断入口，验证旧结果读取。
4. 通过完整数值和性能验证后，删除被替代的实验分支及专用脚本。

目前不能在正式 categorical YAML 中设置 `readout: linear/mlp`；不能把本次抽取
表述为三种正式模型已经接通。旧实验模块仍有调用者，因此暂未删除。
