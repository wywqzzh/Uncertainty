# Uncertainty

猴子主动探索、停止和路径选择任务的贝叶斯动态决策模型。

## 当前模型

| 决策 | 输入与结构 |
|---|---|
| 注视 | 14个节点均值、14个归一化熵、15维上一位置one-hot；43→14线性 |
| STOP | 28个节点统计；28→16（tanh）→2，隐藏层有bias、输出层无bias |
| 选择 | 终点43维特征；43→8线性 |

无遗忘节点categorical belief；观测与三套读出联合训练，共1467个参数、float64。STOP不读取时间或位置。loss为注视CE/(batch大小×TRAIN平均注视次数)＋停止时刻完整NLL/trial＋选择CE/trial＋0.01gamma。

任务定义见[任务与数据](docs/task.md)，公式与训练设置见[中文模型说明](docs/bayesian_dynamic_decision_model.md)和[英文模型说明](docs/bayesian_dynamic_decision_model_en.md)。

## 环境与数据

```bash
conda env create -f environment.yaml
conda activate BayesianBrain
PYTHONPATH=src:. python scripts/data/process_dataset.py all
```

环境文件记录当前验证使用的Python3.10及主要依赖版本；服务器现有PyTorch为2.1.2、CUDA12.1。处理Xixi15/Yaya20的MATLAB table还需要可调用的`matlab`命令。

预处理只处理Xixi15、Yaya20、Xixi_mask_bhv、Yaya_mask_bhv四组来源，在同一入口按contrast自动拆分。当前模型使用两只猴子各一份基础dedup数据及四个contrast条件，共十份数据。

拟合、模拟任务配对和机制分析只使用choice_valid=True的trial。原始数据、已处理数据和bak受保护，不因模型清理删除。处理细节见[数据与眼动处理](docs/eye_movement_processing.md)。

## 完整运行

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/run.py --device cuda --max-workers 3
```

固定seed1234、按session排序70/15/15划分，batch128、Adam lr0.001、最多1500epoch、patience100。最多三个数据集并行使用GPU。仅按联合验证分数选epoch，测试集用于最终评价。已有拟合和模拟自动跳过，--overwrite才覆盖。

单独运行：

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/fit.py --device cuda --smoke-test
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/plot.py --device cpu
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/summary.py
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/simulate.py --max-fixations 30 --policy stochastic
```

## 正式结果

```text
data/bayesian_dynamic_decision/
  <dataset>/
    <dataset>_seed-1234.joblib             # 参数、训练历史和预测指标
    simulation/stochastic_maxfix-30_seed-1234.joblib
    observable/                          # 客观行为指标
    model_based/                         # 模型内部指标
  summary/                               # 综合统计表

figures/bayesian_dynamic_decision/
  <dataset>/                             # 每个数据集14张图
  summary/                               # 14张综合图
```

图片统一按文件名编号：1.x预测，2.x参数，3.x客观行为，4.x模型内部机制。完整入口通过--data-dir和--figure-dir分别指定根目录。

预测图使用测试集。机制对比使用全部合法配对trial，包含训练数据，属于描述性分析。随机模拟使用相同合法任务、seed1234和最大30次注视。定义见[机制比较](docs/mechanism_comparison.md)与[客观行为指标](docs/observable_behavior_metrics.md)。

眼动质控图位于figures/eye_tracking，保留当前生产流程的Xixi和Yaya代表样例；形状相似性脚本scripts/analysis/generate_shape_similarity.py可复现观测核的固定混淆先验。任务结构示意图与实验海报作为任务资料保留。

## 验证

```bash
PYTHONPATH=src:. python -m unittest discover -s tests -p 'test_*.py'
```

测试覆盖belief更新、联合梯度和mask、checkpoint加载、随机模拟、原始数据读取、眼动分段和正式结果目录。模型与数据清理时，逐位核对保留参数、回放输出与loss。
