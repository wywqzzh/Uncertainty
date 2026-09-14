# Xixi c0.0625 联合拟合与历史结果对比

本目录提供两个入口，复用可微模型的训练与指标实现，不复制优化循环。

```bash
conda activate BayesianBrain
python scripts/descriptive/xixi_joint/fit.py --count 1 --device cuda --max-workers 2
python scripts/descriptive/xixi_joint/plot.py
```

数据固定为 `data/processed_eye/Xixi_mask_bhv/Xixi_mask_bhv-c0.0625_dedup.joblib`。
读取独立配置 `scripts/descriptive/differentiable/configs/{linear,mlp}.yaml`，沿用历史session划分：
train3357条、validation791条、test833条。默认两个读出各训练一个seed（1234）；
可用 `--count 50` 扩展到1234～1283，
每次独立初始化网络和打乱batch，三个观测参数从相同初值出发并独立联合更新；不是模型集成。
最多1500epoch、patience100，验证集眼动平均NLL加选择平均NLL选择最佳epoch和seed。

`fit.py` 使用一个进程池调度两种读出，内部单线程；CPU默认同时运行两个任务。
`--device cuda` 在单GPU上最多同时训练两个读出；可用 `--max-workers 1` 顺序运行。
每100轮打印一次训练进度，不保存额外日志文件。
两种读出均完成训练后选择checkpoint，再执行测试集回放。相同配置已保存的seed会跳过。
`--smoke-test --max-workers 2` 只运行两个短任务，不保存结果、不评估test。

默认输出为：

```text
exploration/categorical_differentiable_xixi/
    linear/data/<dataset>/<dataset>_seed-<seed>.joblib
    linear/final/evaluation.joblib
    linear/figs/<dataset>/...
    mlp/data/<dataset>/<dataset>_seed-<seed>.joblib
    mlp/final/evaluation.joblib
    mlp/figs/<dataset>/...
    figs/prediction_comparison.png
    figs/paired_test_differences.png
    figs/accuracy_by_step.png
```

`plot.py` 绘制学习曲线、观测参数轨迹、seed分布、各子集预测诊断，以及与历史结果的对比。
指标与bootstrap区间打印到终端，不写额外CSV、JSON或日志。
历史linear来自 `exploration/categorical_sequence_linear_eye/final/evaluation.joblib`，
历史MLP来自 `exploration/categorical_sequence/final/evaluation.joblib` 的mlp16候选。
绘图前检查数据划分、trial顺序和checkpoint哈希，防止混用结果。

历史linear使用1500epoch/patience100，历史MLP使用300epoch/patience30。
所以MLP对比是当前结果与历史基准的比较，不是只改变联合优化这一因素的严格消融。
差值区间采用session内trial配对bootstrap（2000次，95%），条件于这些session，
不等同于跨session或跨被试的泛化不确定性。历史结果从50个seed中选择，本次默认只拟合一个seed，优化预算也不同；单seed不能评估优化随机性。
