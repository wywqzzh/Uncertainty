# Uncertainty

猴子主动探索、停止和路径选择任务的贝叶斯动态决策模型。

当前行为拟合保留六种模型设置、30份拟合：

| 设置 | 结果位置 |
|---|---|
| 非DDM基准 | `data/bayesian_dynamic_decision/`，图片在 `figures/bayesian_dynamic_decision/` |
| 跨contrast联合F8-8，有遗忘 | `exploration/bayesian_dynamic_decision_race_joint/{xixi_bhv,yaya_mvb}/forgetting/` |
| 纯后验概率＋两项确定性STOP | `exploration/bayesian_dynamic_decision_posterior_confirmation/`；两猴各500轮，628参数 |
| 归一化路径均值−熵＋两项确认STOP | `exploration/bayesian_dynamic_decision_choice_confirmation_standard/`下`path_entropy/`；4份 |
| 归一化六个深度权重＋两项确认STOP | 同上目录下`depth_weights/`；4份 |
| 归一化14节点权重＋两项确认STOP | 同上目录下`node_weights/`；4份 |

三种归一化choice结构（路径均值−熵、六个深度权重、节点权重）均使用共同两项确认STOP，
结果位于`exploration/bayesian_dynamic_decision_choice_confirmation_standard/`，12份拟合均完成500轮及分析。
两猴各自将四mask条件联合拟合，No mask单独拟合；详见[choice与观测设置](docs/choice_observation.md)。
非DDM基准14份、联合有遗忘DDM两份、后验概率两份、归一化choice三种共12份。
一阶转移行为基线、论文图与slides另外保留。
旧的非归一化无STOP/有STOP六种设置及24份结果已清理，现有归一化参数与结果保持原值。

三个归一化模型只使用原观测核：共享q_near/a_far，gamma条件专属，不含kappa。
30个条件验证、90次三seed模拟及分析图均完成，TEST未打开。
对应的带kappa分支、12份拟合和相关输出已删除；共用入口默认使用保留目录。
低contrast观测曲线仍重合；设置及完整结果见[choice与观测设置](docs/choice_observation.md)。

2026-11-25已删除无遗忘DDM及六种早期Xixi低contrast对照的代码、测试、拟合和模拟数据。
既有无遗忘历史对比图与slides仅作为静态历史材料保留，不再有可加载的无遗忘DDM结果。
旧版未归一化去接受度模型和注视揭示观测模型已删除，包括4份拟合、模拟、诊断和专属代码文档。
涉及旧版去接受度模型的双模型trial对照也已删除；保留后验模型与正式基准的诊断。

归一化choice及后验确认模型只分析VALIDATION，TEST未打开；不自动替换正式非DDM基准。
模型说明：[联合DDM](docs/diffusion_race.md)、[归一化choice与两项确认STOP](docs/choice_observation.md)、
[纯后验概率＋两项确定性STOP](docs/posterior_confirmation.md)。
保留checkpoint、训练状态、预测和模拟保持原值，各模型入口不依赖已删除结果。
路径奖励卷积保存在`path_rewards.py`；共享分析与绘图在`unified_path/simulation_analysis.py`和`plot.py`。

另有独立的[固定感知最优行为试验](docs/optimal_policy.md)，使用猴子TRAIN平均观测预算。
Xixi No mask/c1/c0.25三条件等权训练，固定既有观测与记忆参数，PPO学习注视与停止，后验最优概率决定choice。
各条件只用猴子TRAIN平均次数约束资源，不使用逐trial行为监督；TEST未打开。
入口`optimal/budget.py`，结果位于`exploration/bayesian_dynamic_decision_optimal_policy/xixi_three_conditions/monkey_mean_budget/`。
预算训练1000次更新、选中900次，三条件模拟平均次数3.06/6.08/6.24，最优选择率67.49/62.77/60.17%。
保留checkpoint可独立加载、分析与续训，不依赖已删除的前期版本。
新增`optimal/mean_entropy.py`：原43→14注视、两项确认STOP及均值−熵choice，共621个行为参数，
在相同固定感知和预算下自主训练1000次，另存`mean_entropy_budget/`；不使用猴子注视/停止/选择标签。
修正版入口`optimal/mean_entropy_grouped.py`：No mask与mask读出分组，训练与选模统一采用TRAIN平均次数±10%预算带，
另存`mean_entropy_grouped_band/`，两份旧agent结果均保留。数学与运行方式见`docs/optimal_policy.md`。
`optimal/node_weights.py`使用14节点价值/熵权重choice及对应猴子模型的固定感知，沿用分组与双侧预算，
结果另存`node_weights_grouped_band/`；先前三份agent结果保留。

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
