# Belief预测的受控实验

研究协议：`docs/categorical_belief_prediction_experiment_plan.md`。
三折按session前推；A拟合、V选择、D为开发评分。旧测试集不读取评价，新盲测尚未具备。

## 步骤0

```bash
PYTHONPATH=src python scripts/descriptive/belief_prediction/baseline/fit.py --smoke-test --max-workers 1
PYTHONPATH=src python scripts/descriptive/belief_prediction/baseline/fit.py --mode anchor --count 50 --max-workers 100 --select
PYTHONPATH=src python scripts/descriptive/belief_prediction/baseline/fit.py --mode R0 --count 20 --max-workers 60 --select
PYTHONPATH=src python scripts/descriptive/belief_prediction/baseline/evaluate.py
PYTHONPATH=src python scripts/descriptive/belief_prediction/compare.py
```

`fit.py`只训练和计算A/V指标。全部折选择冻结后，`evaluate.py`才计算D。
`compare.py`只读保存指标；绘图失败不影响拟合结果。
训练参数、文件哈希及划分不一致时不能跳过已有fit。smoke不保存结果。
实验输出位于`exploration/categorical_belief_prediction/`，不覆盖历史实验。

## 运行环境

结构化模型用conda `uncertainty`，网络用已有带PyTorch的`BayesianBrain`。
CPU外层进程池、进程内单线程；实际并行数必须通过峰值内存检查。
步骤1/2在`readout/`，步骤3在`observation/`，步骤4在`latent_belief/`；实现时再创建相应文件。
