# Xixi mask独立拟合：历史对照记录

2026-12-03清理独立拟合实验时保留。三种choice、四个mask条件，共12份500轮拟合。
本目录只保存已有验证/测试对照表、配置与划分、来源哈希，以及一张验证综合图；没有重新评估TEST。
所有checkpoint、优化器、逐trial预测、模拟和其余分析图已删除；来源JSON中的原路径仅为历史记录，不能用于加载。
保留模型采用四mask联合、No mask独立，位于exploration/bayesian_dynamic_decision_choice_confirmation_standard/。

validation_*.csv为验证集；test_*.csv为之前用户授权的冻结checkpoint测试比较。
means按四条件等权平均；test_differences为独立减联合，单位是概率而非百分点。
configs_and_splits.json保存被删除拟合的配置、完整划分、轮数与checkpoint哈希，不包含权重。
此记录不能恢复原权重或重新生成逐trial预测。训练/测试结果不能混合比较。
