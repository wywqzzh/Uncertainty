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
步骤1/2在`readout/`，步骤3在`observation/`，步骤4在`latent_belief/`。

## 步骤1与2

```bash
PYTHONPATH=src python scripts/descriptive/belief_prediction/readout/fit.py --models R1 R2 R3 R4 R5 --count 20 --max-workers 100 --select
PYTHONPATH=src python scripts/descriptive/belief_prediction/readout/evaluate.py --models R1 R2 R3 R4 R5
PYTHONPATH=src python scripts/descriptive/belief_prediction/readout/plot.py
PYTHONPATH=src python scripts/descriptive/belief_prediction/readout/fit.py --models B1 B2 B3 --count 20 --max-workers 100 --select
PYTHONPATH=src python scripts/descriptive/belief_prediction/readout/evaluate.py --models B1 B2 B3
PYTHONPATH=src python scripts/descriptive/belief_prediction/readout/plot.py --models B0 B1 B2 B3 --stage 02_belief
```

B0只读复用同预算的R5，不复制拟合结果。扩展到50/100起点时用
`--selection-stage <stage>_confirm` 保存新的冻结选择；原始20起点选择不覆盖。
结果、计算预算、数值门槛与失败原因统一记录在
`docs/categorical_belief_prediction_experiment_results.md`。

## 步骤3与4

`observation/fit.py`联合更新观测参数和policy，支持`--source-readout-stage`与
`--source-baseline-stage`指定已冻结的对照，不读取D做优化。
`latent_belief/calibrate.py`只检查训练集小样本上的积分精度，不进行行为拟合。
只有积分门槛通过才可启动多belief正式比较。

```bash
python scripts/descriptive/belief_prediction/observation/fit.py --readouts R0 R5 --count 20 --max-workers 120 --peak-rss-gib 0.85 --source-readout-stage 01_readout_confirm --source-baseline-stage 00_baseline_confirm --select
python scripts/descriptive/belief_prediction/observation/evaluate.py --readouts R0 R5
python scripts/descriptive/belief_prediction/observation/plot.py --readouts R0 R5
python scripts/descriptive/belief_prediction/latent_belief/calibrate.py --models R0 --fold F3 --max-workers 20
```

观测对照需要同时冻结两个readout的全部变体，再评分D。当前积分检查未通过，
所以没有启动感知历史正式拟合；不能跳过此门槛或把数值失败解释为模型无效。

## 终点选择与损失敏感性

```bash
python scripts/descriptive/belief_prediction/choice/fit.py --source-stage 01_readout_confirm --source-model R5 --exploration-confirmed --count 20 --max-workers 60 --select
python scripts/descriptive/belief_prediction/choice/evaluate.py --source-stage 01_readout_confirm --source-model R5
python scripts/descriptive/belief_prediction/choice/plot.py --source-stage 01_readout_confirm --source-model R5
python scripts/descriptive/belief_prediction/sensitivity/fit.py --variants O0 --count 20 --max-workers 60 --peak-rss-gib 1.1 --select
python scripts/descriptive/belief_prediction/sensitivity/evaluate.py --readouts R0 R5 --variants O0
python scripts/descriptive/belief_prediction/sensitivity/plot.py
```

选择头冻结exploration，只拟合终点选择，V规则是最小选择NLL。
补齐50起点后，choice三脚本均增加 `--selection-stage 05_choice_confirm`，不覆盖20起点。
敏感性对照保留联合L-BFGS-B，仅把accuracy lambda变为0，与步骤3联合O0配对。

## 跨数据迁移

两个目标配置为 `configs/transfer_xixi.yaml` 和 `configs/transfer_yaya.yaml`，在D评分之前固定。
`transfer/fit.py --studies <两个配置> --phase anchor|R0|readout --count <起点数> --max-workers <并行数>`
将不同数据集、折、seed和正则候选放进同一进程池。
anchor先50；R0/readout先20，按协议配对扩展50/100。没有选择冻结时不能执行下一阶段。

`transfer/evaluate.py --studies <两个配置>` 同时展示目标数据重新拟合和源参数直接迁移。
初筛使用 `--source-baseline-stage 00_baseline --source-readout-stage 01_readout` 保持20起点policy预算。
确认版源默认采用100起点，目标通过
`--target-baseline-stage 00_baseline_confirm --target-readout-stage 01_readout_confirm --comparison-stage comparison_confirm`
指定独立评分路径。确认选择由fit的 `--selection-stage` 保存，拟合文件本身不复制。

以上并行数是本轮实测预算，不保证其他负载下可直接启动。所有主脚本检查内存，
总并行数还应计入其他活动进程池；正式数据不进入Git。全部开发结果和局限见结果文档。
