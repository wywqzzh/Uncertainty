# Uncertainty

猴子主动探索、停止和路径选择任务的贝叶斯动态决策模型。

此前保留的六个模型为：非DDM基准、F8-8无遗忘、F8-8有遗忘，以及DDM-A完整belief输入、
DDM-B加深网络、DDM-C随机观测。各模型的q_near均参与联合优化，不保留固定q对照。
另新增独立的[路径置信阈值模型](docs/path_confidence.md)：精确处理共享节点及并列最优，由同一组八路径置信度计算STOP和choice，不给概率添加高斯噪声。原六个模型及结果保留；Xixi五条件联合拟合、TEST评估、三seed模拟及24张诊断图已完成，结果独立保存。
另有[路径可接受度候选](docs/path_satisficing.md)：精确路径奖励分布给出软可接受程度q，直接取logit(q)作为证据，最大证据决定STOP、softmax决定条件choice。取消候选路径pi与额外接受概率a，保留原belief、43→14注视和完整停止时刻loss。新版在 `exploration/bayesian_dynamic_decision_path_satisficing_max/` 已从头完成Xixi五条件500轮联合拟合、TEST、三seed模拟及24张图；终点STOP与模拟分布仍不足，不替换原DDM。旧候选混合版本的结果保留在 `exploration/bayesian_dynamic_decision_path_satisficing/`，不作为新版结果。

DDM的独立拟合、跨contrast联合拟合，以及initial和数值网格快照属于同一模型的训练与验证记录，
不作为额外模型。DDM设置见[扩散模型说明](docs/diffusion_race.md)和[三个候选说明](docs/race_candidates.md)。

## 唯一基准

| 决策 | 输入与结构 |
|---|---|
| 注视 | 14个节点均值、14个归一化熵、15维上一位置one-hot；43→14线性，有bias |
| STOP | 28个节点统计；28→16（tanh）→2，隐藏层有bias、输出层无bias |
| 选择 | 终点28个节点统计；28→8线性，无bias |

无遗忘categorical belief；观测与三套读出联合训练，共1339个参数，float64。STOP和choice不读取时间或位置。choice权重与STOP输出权重从零初始化。预处理、模型和模拟统一使用实际BHV几何，末端边水平或垂直。

loss为注视CE/(batch大小×TRAIN平均注视次数)＋完整停止时刻NLL/trial＋选择CE/trial＋0.01gamma，不做类别加权。公式见[中文模型说明](docs/bayesian_dynamic_decision_model.md)与[英文模型说明](docs/bayesian_dynamic_decision_model_en.md)。

## 数据与运行

本轮基准使用十份dedup数据：`data/processed/Xixi_mask_bhv/`的四个contrast、`data/processed/Yaya_mask_mvb/`的四个contrast、`Xixi5_dedup.joblib`和`Yaya20_dedup.joblib`。Xixi5不是Xixi15。补充比较包含`Yaya_mask_bhv`的四个contrast，各批次单独拟合与统计；raw、processed、既有bak不随模型清理删除。

补充的 `Yaya_mask_bhv` 四份dedup数据支持通过 `--datasets` 显式指定，沿用同一模型、trial划分及reveal_radius=2.4筛选。各自结果与图片保存在对应的 `Yaya_mask_bhv-c*_dedup/` 目录，默认拟合列表仍为十份。`summary/`综合图按Xixi BHV、Yaya BHV、Yaya MVB三组展示；每类预测热图合成三行一张图。参考条件仍为Xixi5与Yaya20，两组Yaya展示的是同一份Yaya20结果，不是两次独立拟合。BHV批次的单独汇总表位于 `data/bayesian_dynamic_decision/summary/yaya_bhv/`。

`--datasets Xixi15_dedup Yaya20_dedup` 支持对这两份现有数据单独拟合；Xixi15作为补充数据，不替换默认列表和综合图中的Xixi5。
汇总补充结果时，`summary.py` 和 `mechanism/plot.py` 可通过 `--xixi-reference Xixi15_dedup` 显式选择参考数据；缺失拟合会跳过。

```bash
conda activate BayesianBrain
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/run.py \
  --device cuda --max-workers 3 --split-method trial --yaya-reveal-radius 2.4
```

seed1234；每份数据独立汇集合法trial后随机70/15/15划分，Yaya mask仅保留reveal_radius=2.4。batch128、Adam lr0.001、最多1500epoch、patience100、梯度裁剪5。仅按验证分数选epoch，测试集在选模后评价。随机trial划分评价同一批session内的留出trial，不等同于未见session泛化。已有拟合默认跳过，`--overwrite`才覆盖。

完整入口依次拟合、绘制测试预测与参数图、随机模拟、计算并绘制两类机制指标和综合图。GPU并行数是独立数据集进程数。可用`--data-dir`、`--figure-dir`另存；单项入口为同目录的fit.py、plot.py、summary.py、simulate.py及mechanism/下脚本。CLI保留session划分作为另外的评价口径，默认使用trial划分。

q_near、a_far和gamma均参与联合优化。每次验证分数改善即时保存progress checkpoint。需要提前结束时，在对应数据集结果目录创建 `STOP` 文件，训练会在当前epoch结束后保存最优参数，再进行一次测试评价。

原始数据处理使用`scripts/data/process_dataset.py`；[任务说明](docs/task.md)、[数据与眼动处理](docs/eye_movement_processing.md)说明各来源和注视提取。处理MATLAB table需要可调用的matlab命令；现成的Xixi5文件直接用于本轮拟合，当前处理入口不自动重建它。

## 结果组织

```text
data/bayesian_dynamic_decision/
  <dataset>/
    <dataset>_seed-1234.joblib             # 参数、训练历史、划分和预测指标
    simulation/stochastic_maxfix-30_seed-1234.joblib
    observable/                          # 客观行为指标
    model_based/                         # 模型内部指标
  summary/                               # 三组数据的综合表
  provenance/                            # 本轮配置、来源hash和执行记录

figures/bayesian_dynamic_decision/
  <dataset>/                             # 每份14张图
  summary/                               # Xixi BHV、Yaya BHV、Yaya MVB三组综合图
```

schema为`bayesian-dynamic-decision-node-choice-mlp-stop-v1`，旧结构checkpoint不能加载为当前模型。预测指标仅用测试集；随机模拟使用全部合法配对任务、seed1234、最多30次注视。机制比较只保留all，包含训练trial，属于描述性检查。文件名1.x表示预测、2.x表示参数、3.x表示客观行为、4.x表示模型内部状态。定义见[机制比较](docs/mechanism_comparison.md)与[客观行为指标](docs/observable_behavior_metrics.md)。

旧结构的活动拟合、模拟和图在本轮完成验证后清理；既有bak只作历史归档，不参加当前汇总。眼动质控图、任务资料和形状混淆先验的生成脚本继续保留。

## 验证

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/fit.py --device cuda --max-workers 3 --smoke-test
PYTHONPATH=src:. python -m unittest discover -s tests -p 'test_*.py'
```

测试覆盖belief更新、联合梯度与mask、固定读出结构、checkpoint、模拟、数据筛选划分、眼动处理和结果目录。
