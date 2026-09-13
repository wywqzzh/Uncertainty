# 保留的行为预测实验

当前维护 baseline、MLP16、GRU16、GRU16-time。完整四阶段结果仍在
`docs/categorical_sequence_experiment_results.md`；弃用机制只保留历史记录，不再提供运行入口。

## 数据与选择规则

`configs/split.yaml` 固定原数据哈希及按时间分离的训练、验证、测试 session。
训练只使用训练集；验证集的平均眼动 NLL 加平均选择 NLL 用于选择起点和 epoch。
测试参数已经冻结，不能因清理、更换绘图或查看测试成绩重新选参。

baseline 拟合原 categorical exploration，再冻结全部 exploration 参数，单独拟合两个
终点路径选择系数。选择标签不反馈到 exploration 拟合。

三个网络的输入来自 `configs/belief_anchor.yaml`，这是训练内拟合的固定 belief 参数快照。
来源参数与历史网络训练完全相同；来源文件哈希仅用于追溯，不再需要运行原联合模型。
旧 checkpoint 的来源哈希必须匹配快照；新 checkpoint 还记录快照文件哈希。
网络仍联合训练眼动和选择输出头。GRU-time 的已完成注视时长是输入，不改变观测模型。

## 入口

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
- `final/evaluation.joblib`、`figs/final_comparison/`：原九模型的一次性测试记录与图。
- `configs/frozen_candidates.yaml`：历史清单，不再作为弃用模型的运行入口。
- `configs/retained_candidates.yaml`：保留四模型的冻结清单和独立 belief 快照哈希。

弃用模型仅保留历史清单中每个候选的单个冻结文件；它们是审计材料，当前核心不负责回放。
综合图默认筛选四个保留模型；`--models all` 可从原指标重新绘制历史全模型比较。
最终测试不重算。需要校验实现时比较训练、验证的输入、概率和 NLL，不再次挑选测试结果。
