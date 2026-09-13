# 保留的行为预测实验

本目录保留历史 baseline、MLP16、GRU16、GRU16-time 协议与回放入口，不是当前
categorical 模型的配置选项。正式模型仅保留 local、linear、mlp 三种读出，入口在
`scripts/descriptive/categorical/`。GRU历史结果及读取链本轮不删除。完整四阶段结果仍在
`docs/categorical_sequence_experiment_results.md`；弃用机制只保留历史记录，不再提供运行入口。

## 数据与选择规则

`configs/split.yaml` 固定原数据哈希及按时间分离的训练、验证、测试 session。
训练只使用训练集；验证集的平均眼动 NLL 加平均选择 NLL 用于选择起点和 epoch。
测试参数已经冻结，不能因清理、更换绘图或查看测试成绩重新选参。

baseline 拟合原 categorical exploration，再冻结全部 exploration 参数，单独拟合两个
终点路径选择系数。选择标签不反馈到 exploration 拟合。

三个网络的输入来自 `configs/belief_anchor.yaml`，这是训练内拟合的固定 belief 参数快照。
来源参数与历史网络训练完全相同；来源文件哈希仅用于追溯，不再需要运行原联合模型。
原联合模型拟合文件已经删除；快照中的来源路径仅是历史标识，不参与文件读取。
旧 checkpoint 的来源哈希必须匹配快照；新 checkpoint 还记录快照文件哈希。
网络仍联合训练眼动和选择输出头。GRU-time 的已完成注视时长是输入，不改变观测模型。

## 入口

新增 `linear43` 是同一sequence协议下的直接线性对照，不是categorical的28维`linear`。
输入为14个原始均值、14个归一化熵及15维上一节点one-hot，不加载时长数据。
两个独立线性头分别输出14类眼动和8类终点选择，共968个参数；没有隐藏层、激活或
额外手工bias。选择loss不通过共享参数影响眼动头，但仍使用共同的梯度裁剪和验证选参。
原MLP/GRU的初始化、checkpoint参数键及冻结结果保持不变。

独立配置 `configs/linear43.yaml` 沿用原50seed、Adam及验证早停设置。需要带Torch的
`BayesianBrain`环境；以下命令只做2epoch smoke，不保存正式拟合：

```bash
PYTHONPATH=src python scripts/descriptive/sequence/recurrent/fit.py \
  --config scripts/descriptive/sequence/configs/linear43.yaml \
  --output-dir exploration/categorical_sequence_linear_eye \
  --flat-output --smoke-test --max-workers 1
```

正式运行移除 `--smoke-test` 并按资源测量设置worker数。`--flat-output`要求单模型和
明确的新输出目录：每seed保存到 `data/<dataset>/<dataset>_seed-<seed>.joblib`，
Train/Validation缓存使用临时目录并在任务结束后清理。训练不会评价Test。
读取保存的Train/Validation指标画图：

```bash
PYTHONPATH=src python scripts/descriptive/sequence/recurrent/plot.py \
  --result-dir exploration/categorical_sequence_linear_eye --flat-output
```

图保存在根目录 `figs/<dataset>/` 与 `figs/comparison/`。未指定`--flat-output`时保留
原多模型目录布局。冻结manifest读取与显式回放支持`linear43`；旧四模型manifest不变，
不要将新候选自动追加到旧测试评价。完整实验协议见
`docs/categorical_sequence_linear_experiment_plan.md`。

```bash
# 基线小测试，不保存正式结果
PYTHONPATH=src python scripts/descriptive/sequence/baseline/fit.py \
  --configs scripts/descriptive/sequence/configs/baseline.yaml \
  --count 1 --max-workers 1 --smoke-test

# 基线的训练、验证诊断图
PYTHONPATH=src python scripts/descriptive/sequence/baseline/plot.py --settings baseline

# 网络训练需要有 PyTorch 的环境；参数与训练控制见 --help
PYTHONPATH=src python scripts/descriptive/sequence/recurrent/fit.py --help
PYTHONPATH=src python scripts/descriptive/sequence/recurrent/plot.py

# 保留四模型的综合图：只读取已经保存的指标，不回放测试集
PYTHONPATH=src python scripts/descriptive/sequence/final/plot.py
```

时长数据缺失时可用 `recurrent/prepare_durations.py` 生成，原始及已有时长数据不会因清理删除。
网络缓存可重建，不属于拟合结果。

## 结果与复核

- `01_joint/baseline/`：保留原路径和全部200个起点，避免改动冻结文件。
- `04_recurrent/{mlp16,gru16,gru16-time}/`：各50个起点和诊断图。
- `figs/retained_comparison/`：当前四模型图。
- `final/evaluation.joblib`：四个保留模型的训练、验证、测试指标，由原九模型记录直接筛选。
- `configs/retained_candidates.yaml`：保留四模型的冻结清单和独立 belief 快照哈希。

弃用模型的全部拟合、图片、专用配置及运行脚本均已删除；原九模型图和旧清单也不再保留。
历史实验结论保留在结果文档中，综合图只读取当前评估文件中的四模型指标。
最终测试不重算。需要校验实现时比较训练、验证的输入、概率和 NLL，不再次挑选测试结果。

校验当前冻结清单，不读取数据集、不重新测试：

```bash
PYTHONPATH=src python scripts/descriptive/sequence/final/evaluate.py \
  --manifest scripts/descriptive/sequence/configs/retained_candidates.yaml
```
