# 论文统计分析

在项目根目录使用 BayesianBrain 环境，先设置 `export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`。本目录只生成统计表与分析用事件缓存。只修改图形时直接使用[绘图入口](../plot/README.md)。

默认写入 `data/paper/figureN/`。在干净目录复核时，设置 `UNCERTAINTY_PAPER_DATA` 指向独立目录，并先按原相对路径放入要复用的冻结表。无 STOP 损失的独立实验用 `UNCERTAINTY_STOP_DATA` 指定统计目录。下列命令按图列出，按需要执行。写入已有目录时会更新对应统计表。

## 样本与预测

- 图 1 和图 3d–g、图 4 的全量分析涉及留出任务。只有获准进行全量行为分析时才运行这些步骤。图 3 和图 4 每个任务固定使用第一条模拟，分析端核对任务顺序及输入指纹。
- 图 2d 与图 3a–c 使用同一批已冻结的测试预测统计。日常流程只读这五张表。只有明确获准重新评估 TEST 时才使用 [prediction_tables.py](shared/prediction_tables.py)，命令为 `python -m scripts.analysis.shared.prediction_tables --evaluate-test --output 新目录`。该入口一次生成两幅图所需的配对统计，不参与选轮。
- 图 5 使用训练与验证任务。主模型和补充模型的权重都从正式拟合目录读取。分析只拟合辅助统计模型。

## 图 1　任务与行为

a、b 是固定任务示意图，不需要分析步骤。c、d 共用按记录日汇总的行为统计，e 计算实际走到的分叉下的最优选择率。补充分析按路径编码比较最优与实际选择。

```bash
python -m scripts.analysis.figure1.step1_behavior_performance
python -m scripts.analysis.figure1.step2_branch_decisions
python -m scripts.analysis.figure1.supp.path_patterns
python -m scripts.analysis.figure1.supp.choice_confusion
python -m scripts.analysis.figure1.supp.choice_similarity
python -m scripts.analysis.figure1.supp.conditional_errors
```

## 图 2　模型示意与预测

第一步读取冻结的 `figure2/d_test.csv` 核对拟合版本，提取观测曲线。第二步在验证集回放固定示例，分别保存节点信念与决策概率。

```bash
python -m scripts.analysis.figure2.step1_observation_function
python -m scripts.analysis.figure2.step2_example_trial
```

## 图 3　模型对比与行为复现

第一步单独调用时只核对 a–c 的冻结统计和任务指纹。配对检验由上面的独立评估入口调用。第二步保存注视次数分布和选择比例，第三步同时保存分支搜索的正文及补充统计。

```bash
python -m scripts.analysis.figure3.step1_prediction_comparison
python -m scripts.analysis.figure3.step2_behavior_performance
python -m scripts.analysis.figure3.step3_branch_exploration
```

## 图 4　探索与选择

第一步提取分叉事件，保存 `phases/events.csv`、真实和模拟的 `gaze_events.pkl.gz`、`softmax/events.pkl.gz` 及分组计数。第二步使用这些事件计算分箱比例和曲线，回放模拟选择。第三步与第五步分别从同一份 softmax 事件做分组和跨阶段回归，第四步可独立从权重提取敏感度。已有统计表足以重绘，旧结果无需补建事件缓存。

```bash
python -m scripts.analysis.figure4.step1_extract_decisions
python -m scripts.analysis.figure4.step2_sibling_comparison --device cpu
python -m scripts.analysis.figure4.step3_exploration_regression
python -m scripts.analysis.figure4.step4_model_sensitivity
python -m scripts.analysis.figure4.step5_stage_regression
python -m scripts.analysis.figure4.supp.choice_bins
python -m scripts.analysis.figure4.supp.search_sensitivity
```

## 图 5　停止与后续搜索

第一步生成停止事件表。第二步估计 a、b、d，第三步计算 c 的消融结果，第四步计算 e、f 的后续搜索分类。补充 CPD 使用第一步的事件。最后一步仅汇总[无 STOP 损失实验](figure5/supp/without_stop_loss/README.md)已生成的统计表。

```bash
python -m scripts.analysis.figure5.step1_extract_stop_events
python -m scripts.analysis.figure5.step2_stop_regression --workers 4
python -m scripts.analysis.figure5.step3_stop_ablation
python -m scripts.analysis.figure5.step4_search_strategy
python -m scripts.analysis.figure5.supp.stop_cpd
python -m scripts.analysis.figure5.supp.stop_transfer
```
