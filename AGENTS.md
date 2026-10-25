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

另保留唯一的八路径DDM F8-8：`adaptive_race.py`中的`AdaptiveBoundaryRace`，997参数。
28个节点均值/归一化熵→8(tanh)→8(tanh)→8产生分数s，漂移为
`s_t-rho*s_(t-1)`，初始前一分数为0，rho共享且联合学习。
只有一个跨trial、路径和区间共享的可学习固定边界`softplus(beta)`；没有边界网络
或独立STOP/choice分类器。八条Brownian扩散尺度固定1、无泄漏，首次越界同时
决定STOP和路径。注视43→14线性，q_near平滑有界联合学习，全部float64。
每次注视决策区间长度1，不表示真实一秒；belief在区间内固定。
`race.py`保留公共吸收扩散求解器，`race_simulation.py`保留区间采样与结果结构。
CLI为`race/adaptive/fit.py`、`analyze.py`和批量入口`run.py`，没有结构搜索脚本。
保留原schema `bayesian-dynamic-decision-race-simplification-v1`及序列化路径，
加载器只接受F8-8。唯一DDM结果在`exploration/bayesian_dynamic_decision_race/`，
`history/data/`存参数、训练状态、回放、指标与三seed模拟，`figs/`存图。

保留续训后第1320轮最佳参数，1420轮触发patience100。最初600轮后从第595轮
最佳参数重置Adam续训，上限1595轮，seed1234、划分及loss不变，TEST不选epoch。
训练与当前回放为193点0–40、48点积分；全VALIDATION以769点0–80、96点积分
检查，通过后才评估TEST。TEST注视63.34%、整体STOP91.49%、终点STOP58.96%、
choice56.02%；三seed模拟次数Wasserstein为0.076–0.107、平均0.09570，无截断。
描述性AIC65296.98、BIC71435.02，checkpoint非MLE；只验证一个条件及一个训练seed。
该唯一DDM不替换正式非DDM基准；清理保持参数、训练状态、loss、回放及模拟数值一致。
详见`docs/diffusion_race.md`。

用户授权新增单一belief遗忘实验：`ForgettingBeliefFilter`在每次观测前执行
`b_minus = r*b + (1-r)*prior`，r初始0.99、跨节点/trial共享、联合学习并投影到[0,1]。
r=1精确恢复原模型；初始先验不含记忆，padding不衰减已保存状态。
DDM网络、历史扣除、固定边界及loss不变，参数998；原997参数DDM和正式基准保留。
`fit.py --forgetting`只能从头拟合并指定独立输出，schema为
`bayesian-dynamic-decision-forgetting-race-v1`。结果在
`exploration/bayesian_dynamic_decision_race_forgetting/`，同一Xixi c0.0625、seed1234及划分，
先最多600轮，再从验证最佳参数重置Adam追加最多1000轮，patience100。
只有验证选定参数并通过数值检查后才评估TEST，之后在相同合法任务上进行三seed模拟。
遗忘目前以注视次数计时，不解释为真实秒数；扩散证据E本身不加泄漏。
遗忘实验已完成：初始600轮最佳590，续训835轮后在编号1425触发patience100，最佳1325。
r=0.90089、无新观测半衰期6.64次注视，q_near=0.99948、rho=0.62064。
验证选模使用193/48网格，预TEST检查STOP最大误差0.00718未通过，按预定规则加密
为385点0–40、96点积分，参数及选中epoch不变，通过后才评估TEST。
TEST注视63.61%、整体STOP92.49%、终点STOP61.10%、choice54.95%，预测NLL3.68655。
三seed次数Wasserstein平均0.12501、无截断，尾部略重；相比原模型有收益及退步，
终点提升的配对trial bootstrap区间含0，不自动替换原997参数结果。

两种DDM已支持十份基准数据。`fit.py`和`analyze.py`用`--dataset`选择数据集；
`race/adaptive/run.py --device cuda --max-workers 3`默认拟合其余九份，共18次独立拟合。
每次从头最多600轮，再从验证最佳参数重置Adam追加最多1000轮，patience100，
继承相应正式基准的配置和trial划分，不加载其参数。初始阶段不读取TEST。
两模型分别保存在原结果根目录，`initial/history/data/<dataset>/`为初始阶段，
`history/data/<dataset>/`为最终参数、训练状态、评估、数值检查及三seed模拟，
`figs/<dataset>/`为图片。状态和训练曲线按数据集保存，避免并行覆盖；
`bayesian_dynamic_decision_race/batch/`保存调度日志、保护清单和三模型汇总。
数值检查沿用193/48对769/96，必要时TEST前加密一次；检查失败不评估TEST。
已有Xixi c0.0625及正式非DDM结果受hash清单保护，不重拟合或重画。

`race/adaptive/evidence_by_length.py`按固定宽度2分组：0–1、2–3、4–5……，
真实和模拟、两种DDM共用同一组界限，按各自次数分组。默认只分析已完成拟合的VALIDATION，
CPU计算，不提前分析或评估新模型TEST。真实侧为给定真实T和所选路径的扩散后验均值，
由存活前向分布和首次越界获胜的反向消息计算；这是回顾性平滑，不是前向预测或神经记录。
模拟侧取最终获胜路径的采样证据；三seed合并，截断trial剔除并单独计数。
原始时间版按仍在运行trial求均值，另保留0–100%进度对齐版固定平均人群。
终点到达B来自停止条件，不能作为DDM机制的独立证据；插值只连接区间端点。
结果在`bayesian_dynamic_decision_race/batch/evidence_by_length/<subset>/<dataset>/`，
包括PNG/PDF、均值/样本数CSV及逐trial轨迹。两模型TEST和模拟完成后，
遗忘模型的`analyze.py`自动补全all版本，使用已有全任务模拟，不改任何参数、loss或选模。

`race/adaptive/evidence_by_contrast.py`比较已完成TEST和三seed模拟的contrast条件。
按探索开始和STOP两种时间对齐，实线为最终所选路径，虚线为其余七条路径的均值；
真实侧为给定真实停止区间和choice的八路径后验均值，模拟侧直接读取采样证据。
以E/B归一化并在图例及CSV报告原边界；STOP端点到边界属于条件设定，不能独立验证模型。
阴影为按任务聚类的±1 SEM，三seed不作为独立任务；不包含潜在轨迹及参数不确定性。
保留各时点样本数、不外推，另按每两次注视分组，至少两个contrast各有20个真实trial才画组图。
不重拟合、不重新生成模拟、不改已有结果。图与CSV在`batch/evidence_by_contrast/`，
Yaya等尚未完成的条件跳过；后续遗忘模型完成分析时自动补充该数据及已缓存条件的比较图。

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
