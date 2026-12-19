# 论文模型拟合与验证

在仓库根目录激活 `BayesianBrain` 环境。已具备权重时直接运行第 6 步。前五步读取相同的冻结划分，分别训练各自的模型，不需要按编号依次重训。

| 步骤 | 入口 | 拟合数 | 用途 |
|---|---|---:|---|
| 1 | [step1_fit_belief_search.py](step1_fit_belief_search.py) | 6 | 主模型 15，联合预测注视、停止和选择 |
| 2 | [step2_fit_hybrid.py](step2_fit_hybrid.py) | 6 | 图 3c 混合基线 17，仅用树结构和历史预测注视 |
| 3 | [step3_fit_history_choice.py](step3_fit_history_choice.py) | 6 | 图 3a，根据折扣访问次数预测选择 |
| 4 | [step4_fit_history_stop.py](step4_fit_history_stop.py) | 10 | 图 3b，按猴子和条件分别预测停止 |
| 5 | [step5_fit_belief_without_stop.py](step5_fit_belief_without_stop.py) | 14 | 图 5 补充实验，只拟合注视和选择 |
| 6 | [step6_verify_model_fits.py](step6_verify_model_fits.py) | 共 42 | 核对权重、数据划分和验证结果 |

训练目标、参数范围与分组方式见[主模型](../../docs/methods.md#fit)和[对照实验](../../docs/methods.md#alternatives)。

## 只读核验

```bash
python scripts/fit/step6_verify_model_fits.py --paper --replay
```

- `--paper` 包含五组模型。改用 `--all` 仅配对检查 15 和 17。用 `--model-id 15` 或 `--model-id 17` 单独核查一个模型。
- `--replay` 用原设备重算 15 和 17 的预测，默认设备为 CUDA。省略时使用验证缓存。两种历史对照和无 STOP 模型在 CPU 上核对。
- 前五步各自支持 `--verify-only`。缺少结果时核验会报错，不会补训。所有步骤均不评估 TEST。
- 只在需要更新[三阶段验证汇总](../../data/fits/README.md)时，给 `--all --replay` 或 `--paper --replay` 加 `--write-summary`。新表只含 15 和 17，会替换原表及其中的历史列。

## 训练入口

下列命令用于需要拟合时。沿用 [data/fits](../../data/fits/README.md) 下的分组目录。第 1、2、5 步可以加 `--dry-run` 预览命令，每批最多运行三个独立进程。第 3、4 步使用 CPU。

```bash
python scripts/fit/step1_fit_belief_search.py --workers 3
python scripts/fit/step2_fit_hybrid.py --workers 3
python scripts/fit/step3_fit_history_choice.py
python scripts/fit/step4_fit_history_stop.py
python scripts/fit/step5_fit_belief_without_stop.py --batch all --workers 3
```

第 1、2、3 步每只猴子分别拟合 No mask、c=1 和三个低对比度联合组。第 5 步的 `--batch primary` 使用相同六组，种子为 1234。`--batch replicate` 仅重复 c=1 和低对比度联合组，种子为 1235、1236。单次示例为 `python scripts/fit/step5_fit_belief_without_stop.py xixi low --seed 1235`。后续回归和绘图见[图 5 补充实验](../../scripts/analysis/figure5/supp/without_stop_loss/README.md)。

## 按注册编号运行

[fit_batch.py](fit_batch.py) 和 [fit_single_model.py](fit_single_model.py) 支持正式模型 15、17 和可选参考模型 1、2、12。注册清单不含第 3–5 步。单任务续训加 `--resume`，批量任务自动识别完整断点。续训时保持设备、配置、总轮数和输出目录不变。

```bash
python scripts/fit/fit_batch.py --list
python scripts/fit/fit_batch.py --model-id 15 --dry-run
python scripts/fit/fit_single_model.py --model-id 15 --monkey xixi --group c1 --device cpu --smoke-test
```

参考模型的分组和小样本检查见[脚本目录](../README.md#参考模型的重新拟合)。模拟与各图的统计分析独立运行。

<a id="sampled"></a>

## 可选参考模型 12 的采样更新

模型 12 使用与[主模型](../../docs/methods.md#belief)相同的观测函数、记忆、三阶段决策和损失权重。训练时每个试次维持 8 条感知历史。每一步每条历史为每个节点独立抽取一个观测，用该历史的先验更新后验，传给下一步。每轮重新抽样。离散抽样的梯度使用得分函数估计，基线由其余历史计算。

各历史初始等权。先混合停止概率。若继续，按各历史的继续概率更新权重，再混合注视概率，并按实际注视的概率更新权重。若停止，按各历史的停止概率更新权重，再混合路径选择概率。固定 64 条历史选轮，最终验证用两个独立种子各生成 1,024 条历史，合并后再条件化。因此两次验证分数可能略有不同。模型 15 和 17 逐步对后验求期望，不使用该采样过程。
