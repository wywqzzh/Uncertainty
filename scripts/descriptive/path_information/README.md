# 局部假想观察：MLP + VOI / IG

实际 belief 仍采用完整视野的原有更新；新增特征只假想观察目标节点，其他节点 belief 不变。
六种观测精确加权，无采样。VOI 使用最佳路径收益的快捷公式；IG 使用一次节点—最佳路径
联合概率递推，再与观测核收缩。信息特征不使用真实节点值或最终选择标签。

四组配置为 `baseline/voi/ig/both`，MLP 输入分别为 43/57/57/71 维。
共享 16 单元 Tanh 与眼动/选择头。三个观测参数和决策参数始终联合优化。
模块返回原始奖励单位和 nats；模型输入分别除以 15、log(8)。没有额外可学习信息参数。

使用当前可运行的 `BayesianBrain` conda 环境。以下命令从仓库根目录执行：

```bash
conda activate BayesianBrain
# 数值、梯度、因果性及脚本测试
PYTHONPATH=src python -m unittest discover -s tests -p 'test_differentiable*.py'
# 配置检查；不拟合、不保存、不加载测试集
python scripts/descriptive/path_information/fit.py --dry-run
# 两轮小数据 GPU 拟合；不保存正式结果
python scripts/descriptive/path_information/fit.py --smoke-test
# 模块 forward/backward 与完整数据三轮基准；仅打印，不保存
python scripts/descriptive/path_information/benchmark.py
```

基准默认比较有效状态数 32/128/512、模块分块 32/128/512，再用微基准选择的分块
运行三个完整 epoch。计时包含训练、训练集和验证集回放，CUDA 计时同步设备。
这些短跑用于判断耗时、显存、梯度与裁剪情况，不作为正式拟合结果。
确定预算后，将选定分块填入各配置，再运行：

```bash
python scripts/descriptive/path_information/fit.py
# 四种模型都已选定 checkpoint 后才评估测试集；已有匹配拟合会跳过
python scripts/descriptive/path_information/fit.py --unlock-test
python scripts/descriptive/path_information/plot.py --features
```

只拟合三个扩展、与既有 MLP 比较时：

```bash
python scripts/descriptive/path_information/fit.py --modes voi ig both --unlock-test
python scripts/descriptive/path_information/plot.py --features \
  --baseline-dir exploration/categorical_differentiable_xixi/mlp
```

历史基准仅用于读取，全部新图保存到本次结果目录；缺失的历史梯度记录不补零。
配对差值图使用session内trial bootstrap，区间条件于当前session，不代表跨session或跨seed的不确定性。

默认每模型 seed=1234 一次，单 GPU 顺序执行。数据和 session 划分与原 MLP 相同：
train3357、validation791、test833。Adam lr=.001、batch128、最多1500epoch、patience100；
损失和 checkpoint 选择规则保持原样：验证集眼动平均NLL + 选择平均NLL。
不同输入维度使网络参数数目不同，相同 seed 不代表网络逐参数初始化完全相同。

结果组织：

```text
exploration/categorical_differentiable_path_information/
  baseline/                       # voi/ig/both 同结构
    data/<dataset>/<dataset>_seed-1234.joblib
    final/evaluation.joblib
    figs/<dataset>/...
    figs/information_features.png
  figs/model_comparison.png
  figs/compute_comparison.png
  figs/optimization.png
```

每 seed 仅保存一个拟合 joblib，训练历史包含裁剪前梯度范数、裁剪比例及三个观测参数
的平均绝对梯度。不另存 CSV、JSON 或日志。`--features` 只回放验证集，显示所有候选与
真实注视目标的信息值分布；`plot.py` 不会自动加载或评估尚未解锁的测试集。

`PathInformation` 可独立调用。关闭模型构造参数 `path_information` 即回到原始网络；
基础模型不强制导入模块，旧 checkpoint 仍可恢复。扩展权重不能直接套到43维网络上。

优化注意事项：VOI 的最大值是分段可微的；IG 在概率内部光滑，零概率使用稳定对数。
概率边界不保证经典可微性。没有采样梯度估计，没有 detach belief 或冻结新特征。
`q_near` 直接影响假想观测核；`a_far`、`gamma` 通过历史 belief 间接影响新特征。
CUDA 的累计概率采用固定三角矩阵乘法，兼容 PyTorch 2.1 的确定性模式。

首轮单 seed 只用于探索性比较，不能证明机制稳定；组合模型也有更多参数。
多 seed 和容量对照放在后续，不用当前测试准确率调选配置。

## 本次实施验证（2026-09-13）

RTX 4090，PyTorch 2.1.2+cu121，float64，确定性算法开启。
以完整数据跑3个epoch，以下为后2轮耗时中位数，包含每轮训练和train/validation评估。
微基准选择512状态分块，已写入三个扩展配置；所有模式无需activation checkpoint。

| 模型 | 秒/epoch | 相对本次基准 | 1500轮估计 | PyTorch峰值已分配显存 |
|---|---:|---:|---:|---:|
| baseline | 2.218 | 1.00× | 55分钟 | 0.113 GiB |
| voi | 2.716 | 1.22× | 68分钟 | 0.119 GiB |
| ig | 4.334 | 1.95× | 108分钟 | 0.229 GiB |
| both | 4.386 | 1.98× | 110分钟 | 0.233 GiB |

显存数字不包含CUDA上下文及其他进程。耗时取决于设备/主机负载，早停会缩短总时长；
不应将旧实验约1.03秒/epoch与本次新增模型直接比较，应使用同次baseline。

三轮全部有限、验证NLL和逐轮下降。81个训练batch中裁剪比例分别为3.7%、12.3%、
17.3%、13.6%；最大裁剪前梯度范数约14.0、18.5、20.5、16.1。观测参数均收到梯度，
未出现NaN/Inf。网络输入维度和初始化不同，这些短跑差异不能单独归因于特征公式，
也不能证明长期收敛；现有阈值5的梯度裁剪继续保留。

以上为实施阶段的短训练基准；正式拟合结果见下节。

## 正式拟合结果（2026-09-14）

三个扩展在 RTX 4090 上并行拟合，各使用 seed1234。沿用历史联合 MLP 的数据、
session 划分、优化设置及验证集 checkpoint 选择规则；历史 MLP 直接读取既有结果。
测试集只在三个模型完成 checkpoint 选择后评估。

| 模型 | 测试眼动准确率 | 测试路径选择准确率 | 测试眼动 NLL | 测试选择 NLL | 最佳/停止 epoch |
|---|---:|---:|---:|---:|---:|
| 历史 MLP | 64.42% | 55.46% | 0.934240 | 1.185799 | 1152/1252 |
| MLP + VOI | 63.84% | 55.94% | 0.944254 | 1.174299 | 650/750 |
| MLP + IG | 63.84% | 54.86% | 0.941274 | 1.166510 | 750/850 |
| MLP + VOI + IG | 65.36% | 57.14% | 0.923473 | 1.181046 | 1169/1269 |

组合模型本轮眼动准确率提高0.94个百分点，路径选择提高1.68个百分点。
2000次session内配对trial bootstrap得到眼动提升的95%区间为[0.21, 1.65]个百分点，
路径选择为[-0.72, 4.44]个百分点。区间条件于当前session和已拟合模型，不能代替多seed验证。
组合模型的验证集两项NLL之和为2.258466，历史MLP为2.252837；测试提升并非所有指标一致改善，
且组合模型参数更多，不能据此单独确认机制优势。

VOI、IG、组合的实际拟合耗时分别约33.2、47.6、62.8分钟（同卡并行，不能当作独占GPU速度）。
所有记录的损失与梯度范数有限；阈值5的梯度裁剪在各epoch平均约71.9%、82.5%、49.0%的batch触发。
新特征参与联合反传，但优化仍频繁触及概率边界并依赖裁剪；历史MLP没有梯度记录，不能直接比较裁剪变化。

正式结果保存在 `exploration/categorical_differentiable_path_information/{voi,ig,both}/`。
本轮 `baseline/` 仅保存新生成的对照图，拟合和评估文件仍读取历史目录。
根目录 `figs/` 包含整体比较、配对区间、逐步准确率、计算耗时与优化诊断；
各模型子目录包含学习曲线、预测诊断和信息特征分布。
