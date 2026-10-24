# AGENTS.md

本仓库只维护 `src/uncertainty/bayesian_dynamic_decision/` 中唯一的贝叶斯动态决策模型，以简洁、可复现和数值正确为准。

## 基准模型设置

- 无遗忘节点 categorical belief，14个节点、每点6类价值，先中心观察再递归更新。
- 注视：14个节点均值＋14个归一化熵＋15维上一位置one-hot，43→14线性。
- STOP：前28个节点特征，独立28→16（tanh）→2；隐藏层有bias、输出层无bias，不读取时间或位置。
- 选择：终点28个节点统计，28→8线性，无输出bias，权重从零初始化。
- 全部观测、注视、STOP、选择参数联合训练，总参数1339，张量为float64。
- loss为注视CE/(batch大小×TRAIN平均注视次数)＋完整停止时刻NLL/trial＋choice CE/trial＋0.01gamma。没有类别加权、时间项或margin。

主线只实现上述模型。当前基准数据为Xixi_mask_bhv四份、Yaya_mask_mvb四份、Xixi5_dedup与Yaya20_dedup，共十份；Xixi5不是Xixi15。新结构从头拟合，禁止把旧checkpoint改标签后沿用。清理保留结果时保持参数、回放输出、loss与指标数值一致。

另保留唯一的八路径DDM：`adaptive_race.py`中的`AdaptiveBoundaryRace`，共1333参数。
节点均值/熵28→8线性读出当前路径分数s，漂移为`s_t-rho*s_(t-1)`，rho共享且联合学习。
28→16(tanh)→1网络产生边界准备度，目标为`softplus(beta-g)`；边界在一个单位
注视决策区间内连续线性移动。八条Brownian扩散尺度固定1，无泄漏，首次越界同时
决定STOP和路径，没有独立STOP/choice分类器。q_near使用平滑有界坐标联合学习。
`race.py`只保留公共吸收扩散求解器，`race_simulation.py`只保留区间采样与结果结构。
脚本只保留`race/adaptive/fit.py`和`analyze.py`，不再提供其他DDM分支或实验CLI。
schema为`bayesian-dynamic-decision-adaptive-boundary-race-v1`；结果仍位于
`exploration/bayesian_dynamic_decision_race_adaptive_boundary/history/data/`，图在同根`figs/`。
Xixi c0.0625最优975轮：TEST注视63.63%、整体STOP91.81%、终点STOP59.49%、choice55.75%。
三个模拟seed的次数分布Wasserstein为0.041–0.074。原checkpoint、回放输出、模拟与
训练状态保持不变；没有实施后来讨论的固定边界重参数化或缩小网络。
该结果不替换正式基准，只验证了单条件和一个训练seed。详见`docs/adaptive_boundary_race.md`。

任务几何已纠正为实际BHV布局（末端边水平/垂直），预处理、模型与模拟共用 `make_geometry(scale, layout="bhv")`。历史tilted拟合不适用于真实任务，须从头重拟合并另存，不覆盖历史文件。节点编号与路径顺序不变。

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
scripts/data/                          原始数据处理与眼动质控
scripts/descriptive/bayesian_dynamic_decision/
  run.py                               完整拟合、绘图、模拟和机制分析
  fit.py                               单seed拟合，可按数据集并行
  plot.py                              每份数据的预测与参数诊断
  summary.py                           Xixi BHV、Yaya BHV、Yaya MVB三组综合图
  simulate.py                          全部合法配对trial的模拟
  mechanism/                           客观与模型内部机制分析
```

使用conda BayesianBrain环境：

```bash
conda activate BayesianBrain
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/run.py --device cuda --max-workers 3 --split-method trial --yaya-reveal-radius 2.4
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/fit.py --device cuda --smoke-test
PYTHONPATH=src:. python -m unittest discover -s tests -p 'test_*.py'
```

当前正式设置为seed1234、合法trial汇集后随机70/15/15划分、Yaya mask仅reveal_radius=2.4；运行时显式传入 `--split-method trial --yaya-reveal-radius 2.4`。CLI保留session划分作为其他评价方式。batch128、Adam lr0.001、最多1500epoch、patience100、梯度裁剪5。验证分数为注视NLL/事件＋停止时刻NLL/trial＋选择NLL/trial；测试不参与选模。已有结果默认跳过，--overwrite才覆盖。

正式数据根目录为 `data/bayesian_dynamic_decision/`，图片根目录为 `figures/bayesian_dynamic_decision/`。当前十份新基准使用实际BHV几何，GPU最多三个数据集并行拟合。完整流程后每份14张图，`summary/dataset_status.csv`记录状态。旧活动模型结果在本轮全部验证完成后删除；既有bak受保护，不参加汇总。

checkpoint为 `<dataset>/<dataset>_seed-1234.joblib`，训练历史保存在其中；随机模拟位于 `<dataset>/simulation/stochastic_maxfix-30_seed-1234.joblib`，两类机制指标在 `observable/` 和 `model_based/`。综合表与图在各根目录的 `summary/`；`provenance/run.json`保存配置及输入hash。综合图分为Xixi BHV、Yaya BHV、Yaya MVB三组，各批次独立统计；每类预测热图合为三行一张。两组Yaya的参考条件共享同一个Yaya20结果。默认拟合列表仍为十份，补充Yaya BHV四份通过`--datasets`指定。文件名前缀1.x为预测、2.x为参数、3.x为客观机制、4.x为模型内部机制。schema为 `bayesian-dynamic-decision-node-choice-mlp-stop-v1`。

## 数据与保护范围

1. 外部有效fixation为1..14；中心为几何索引0，不进入有效fixation序列。
2. node_values长度14，chosen_path为长度3的合法路径，不改变路径顺序或真实BHV几何。
3. trial长度不同；padding必须mask，零注视trial只训练STOP与choice。
4. 仅使用choice_valid=True的trial拟合；模拟与机制分析使用同一批合法任务，机制只保留all口径。
5. 文件操作用pathlib.Path；随机过程暴露seed。
6. `data/raw/`、`data/processed/`不随模型清理修改；bak/保留并由Git忽略。不提交缓存、临时文件或拟合输出。
7. 模型不写本地路径。交付前运行相关测试、检查CLI和文档，并说明未能完成的验证。
