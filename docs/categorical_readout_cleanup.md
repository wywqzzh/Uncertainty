# Categorical 三读出整理

## 当前正式模型

保留完整 Bayesian belief 更新，下一盯点读出收敛为：

- `local`：原候选节点 value、entropy 与 bias，缺省值，旧结果按此回放。
- `linear`：全部14节点均值除以6及归一化熵，28到14的全局线性映射。
- `mlp`：相同28维输入，tanh隐藏层，输出14个logits。

观测核、先验、精确枚举、遗忘、静态/动态switch及校准、其他bias、
MI和path gain均保留。三读出共享真实更新时序、缓存、评分、回放与模拟。
path gain仍禁止自主模拟，不被伪装成在线预测。
当前accuracy loss和gamma正则没有修改；旧rank_lambda在本次清理前已不属于当前接口，
本次没有删除额外的损失机制，也没有恢复旧loss或改写旧结果。

## 代码和配置

- `categorical/generative.py`：唯一真实回放流程与公共policy。
- `categorical/readout.py`：全局线性/MLP数学与权重解析梯度。
- `categorical/fitting.py`：原优化器、参数解码及belief特征缓存，权重作为policy参数。
- `scripts/descriptive/categorical/fit_multiseed.py`：统一三种读出的多起点入口。
- `scripts/descriptive/categorical/fit_experiment_pool.py`：跨配置/数据集任务池。
- `plot_diagnostics.py`：相同预测、belief、观测诊断；网络权重单独画矩阵。
- `categorical_linear.yaml`、`categorical_mlp.yaml`：独立配置，不修改旧local YAML。

新权重可通过 `fit.parameters.readout: {bounds: [-1, 1]}` 简写，
或逐个 `readout_i` 设置fixed/bounds。非local不配置beta_value/beta_uncertainty。
linear/MLP必须显式指定独立output-dir；续跑检查完整模型设置，拒绝混用读出。
例如先用任意已处理数据的小样本验证：
```bash
PYTHONPATH=src python scripts/descriptive/categorical/fit_multiseed.py \
  --config scripts/descriptive/categorical_linear.yaml \
  --datasets <dataset> --output-dir exploration/categorical_linear/data \
  --smoke-test --max-workers 1
```
smoke不保存正式结果。本次没有运行真实数据拟合。

MLP profile内层用fit seed生成确定性非零权重，各外层候选复用同一起点，
防止全零初始化的隐藏层对称问题。local/linear原初值保持不变。
正式MLP仍采用明确指定的现有优化器，不声称复现历史Adam训练的搜索轨迹。
历史网络训练/评价入口单独保留，不与正式YAML结果混放。

## 清理范围

已删除多内部观测历史实现、observation/sensitivity/latent专用实验脚本及对应退役测试。
R1--R3、B1--B3不再允许新训练；历史结果的必要读出数学保留在benchmarks中。
旧choice结果所需的观测变体回放移到
`benchmarks/observation_replay.py`，不再出现在正式categorical配置中。
GRU、旧choice与已有受控实验的回放链保留为历史用途。
没有删除或修改实验数据、图片、冻结选择、历史结果报告、原始数据或bak。

## 数值和性能验证

- 三读出的policy、score、回放、模拟与缓存梯度测试通过。
- 包含MI、path gain、遗忘、动态switch与accuracy loss的组合，以及fixed/bounds。
- 新linear可精确嵌入原local系数；MLP对照独立NumPy公式及有限差分。
- 100条短trial与Git清理前版本独立对照，MI关/开时概率、belief、NLL、
  accuracy loss的最大绝对差均为0。
- 单线程预热评分中位耗时：MI关闭1.078→1.077毫秒；
  MI开启2.186→2.194毫秒。编译/缓存载入不纳入性能比较。
- uncertainty环境完整443项测试通过，其中30项可选环境测试跳过。
- BayesianBrain环境读出相关70项全部通过，补充Torch及旧网络格式回放验证。
- 关闭JIT的全局读出专项4项通过。

临时测试数据和图使用临时目录；不以小样本耗时推断完整拟合时间。
