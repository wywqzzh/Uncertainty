# AGENTS.md

本仓库只维护 `src/uncertainty/bayesian_dynamic_decision/` 中唯一的贝叶斯动态决策模型，以简洁、可复现和数值正确为准。

## 基准模型设置

- 无遗忘节点 categorical belief，14个节点、每点6类价值，先中心观察再递归更新。
- 注视：14个节点均值＋14个归一化熵＋15维上一位置one-hot，43→14线性。
- STOP：前28个节点特征，独立28→16（tanh）→2；隐藏层有bias、输出层无bias，不读取时间或位置。
- 选择：终点43维特征，43→8线性。
- 全部观测、注视、STOP、选择参数联合训练，总参数1467，张量为float64。
- loss为注视CE/(batch大小×TRAIN平均注视次数)＋完整停止时刻NLL/trial＋choice CE/trial＋0.01gamma。没有类别加权、时间项或margin。

旧local/MLP注视与选择、读出搜索、含时间STOP、DDM、路径特征和VOI/IG分支及其结果已清理；不恢复这些分支或兼容层。当前c0.0625 checkpoint保留原始拟合参数，清理前后的初始化、回放输出及loss已逐位核对一致。

## 开发原则

1. 恪守KISS，避免不必要的抽象、防御和兼容层。
2. 以当前代码和可验证数值为依据；数学、边界、loss或任务定义变更必须同步文档与数值测试。
3. 未明确要求时不使用多agent。GPU并行指独立数据集拟合，不指agent并行。
4. 模型放在src主线包；CLI、配置、文件读写放在scripts。

## 目录与运行

```text
src/uncertainty/task/                   几何与trial验证
src/uncertainty/bayesian_dynamic_decision/
  belief.py                            观测核与belief更新
  data.py                              TrialBatch到torch转换
  model.py                             三套固定读出及联合loss
  checkpoint.py                        唯一schema及参数加载
  simulation.py                        闭环模拟
scripts/data/                          原始数据处理与拆分
scripts/descriptive/bayesian_dynamic_decision/
  run.py                               完整拟合、绘图、模拟和机制分析
  fit.py                               单seed拟合，可按数据集并行
  plot.py                              每份数据的预测与参数诊断
  summary.py                           两只猴子五个条件的综合图
  simulate.py                          全部合法配对trial的模拟
  mechanism/                           客观与模型内部机制分析
```

使用conda BayesianBrain环境：

```bash
conda activate BayesianBrain
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/run.py --device cuda --max-workers 3
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/fit.py --device cuda --smoke-test
PYTHONPATH=src:. python -m unittest discover -s tests -p 'test_*.py'
```

固定seed1234、按session排序70/15/15划分、batch128、Adam lr0.001、最多1500epoch、patience100、梯度裁剪5。验证分数为注视NLL/事件＋停止时刻NLL/trial＋选择NLL/trial；测试不参与选模。已有结果默认跳过，--overwrite才覆盖。

正式数据根目录为 `data/bayesian_dynamic_decision/`，十份dedup数据分别放在 `<dataset>/`：checkpoint为 `<dataset>_seed-1234.joblib`，模拟为 `simulation/stochastic_maxfix-30_seed-1234.joblib`，两类机制指标在 `observable/` 和 `model_based/`，综合统计在 `summary/`。图片根目录为 `figures/bayesian_dynamic_decision/`，每个数据集文件夹平铺全部14张图，综合14张图在 `summary/`。文件名前缀1.x为预测、2.x为参数、3.x为客观机制、4.x为模型内部机制。完整入口用 `--data-dir`、`--figure-dir` 指定两类根目录，不再向exploration写结果。schema为 `bayesian-dynamic-decision-belief-only-stop-v1`。

## 数据与保护范围

1. 外部有效fixation为1..14；中心为几何索引0，不进入有效fixation序列。
2. node_values长度14，chosen_path为长度3的合法路径，不改变路径顺序或现有几何。
3. trial长度不同；padding必须mask，零注视trial只训练STOP与choice。
4. 仅使用choice_valid=True的trial拟合；模拟与机制分析使用同一批合法任务，机制只保留all口径。
5. 文件操作用pathlib.Path；随机过程暴露seed。
6. `data/raw/`、`data/processed/`不随模型清理修改；bak/保留并由Git忽略。不提交缓存、临时文件或拟合输出。
7. 模型不写本地路径。交付前运行相关测试、检查CLI和文档，并说明未能完成的验证。
