# Uncertainty

猴子主动探索、停止和路径选择任务的贝叶斯动态决策模型。

当前仅保留一套设置：无遗忘节点belief；43→14线性注视；独立28→16（tanh）→2无时间STOP；43→8线性路径选择。观测与三套决策参数联合训练，使用完整停止时刻likelihood。详见[中文模型文档](docs/bayesian_dynamic_decision_model.md)与[英文模型文档](docs/bayesian_dynamic_decision_model_en.md)。

## 完整运行

```bash
conda activate BayesianBrain
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/run.py --device cuda --max-workers 3
```

默认处理全部十份dedup数据，seed1234，按session划分70/15/15，batch128，最多1500epoch、patience100。每份数据独立拟合，最多三个GPU任务并行。已有拟合与模拟默认跳过；--overwrite才覆盖。

单独检查或运行：

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/fit.py --device cuda --smoke-test
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/fit.py --device cuda --max-workers 3 --datasets Xixi_mask_bhv-c0.125_dedup Xixi_mask_bhv-c0.25_dedup Xixi_mask_bhv-c1_dedup
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/plot.py --device cpu
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/summary.py
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/simulate.py --max-fixations 30 --policy stochastic
PYTHONPATH=src:. python -m unittest discover -s tests -p 'test_*.py'
```

## 数据处理

原始MAT保存在data/raw，处理结果保存在data/processed。唯一预处理入口为scripts/data/process_dataset.py，按mask条件拆分使用split_mask_dataset.py。数据处理细节见[眼动处理说明](docs/eye_movement_processing.md)。模型清理不改原始或处理后数据。

拟合仅使用choice_valid=True的trial。模拟也使用同一批合法trial的任务设置，最大30次注视，默认随机选择STOP、下一注视和最终路径。

## 正式结果目录

```text
data/bayesian_dynamic_decision/
  <dataset>/
    <dataset>_seed-1234.joblib
    simulation/stochastic_maxfix-30_seed-1234.joblib
    observable/                         # 客观行为指标CSV和joblib
    model_based/                        # 模型内部指标CSV和joblib
  summary/                              # 综合统计表
  logs/                                 # 原始运行日志

figures/bayesian_dynamic_decision/
  <dataset>/                            # 该数据集的14张图，平铺存放
  summary/                              # 14张跨数据集综合图
```

单数据集图片按文件名前缀分组：`1.x`预测效果，`2.x`模型参数，`3.x`客观行为比较，`4.x`模型内部机制。综合图也按相同功能编号，热图归入预测效果。

完整流程通过`--data-dir`和`--figure-dir`分别指定数据与图片根目录；单独运行拟合、模拟和分析脚本时，默认读写上述正式目录。拟合和模拟文件已存在时自动跳过，不覆盖已有参数。

保留的Xixi c0.0625拟合来自无时间STOP实验；其余九份数据使用相同设置。旧模型、结构搜索及其结果已移除。

预测图使用测试集；机制对比使用全部合法配对trial，包含训练数据，属于描述性分析。客观指标不依赖belief，模型内部指标包括熵减少、所选路径价值优势、STOP log-odds及每次belief更新的贡献。定义见[机制比较说明](docs/mechanism_comparison.md)。
