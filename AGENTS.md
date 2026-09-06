# AGENTS.md

本文件面向在本仓库内协作的开发者与智能体，目标是让修改保持一致、可复现、可验证。

## 核心开发理念

1. 简洁至上
   恪守 KISS 原则。优先选择最直接、最清晰、最易维护的实现；避免过度工程化、过早抽象和不必要的防御性设计。
2. 深度分析
   在动手实现前，基于第一性原理理解问题，但分析必须服务于当前任务本身，而不是脱离文档进行无边界扩展。
3. 事实为本
   以文档、现有代码、可验证结果和数值行为为准。若发现用户表述、代码实现或自己的理解存在错误，必须明确指出并给出依据，不得迎合或模糊处理。
4. 谨慎协作
   仅当任务能被清晰拆分且并行处理有明显收益时，才采用多 agent 协作。协作结果必须由一个主 agent 统一整合，确保术语、接口、实现风格与文档一致。

## 项目结构

```text
data/
  raw/                                    # MATLAB 原始数据
  processed/                              # process_dataset.py 生成的 <dataset>.joblib

docs/
  model.md
  procedural_design.md                    # 过程式建模设计文档
  task.md

src/uncertainty/
  paths.py                                # 规范数据、结果与图片路径
  outputs.py                              # 统一 descriptive-fit schema 与文件名
  task/
    geometry.py                           # 15 个位置、8 条路径与几何特征
    validation.py                         # TrialBatch 与输入验证
  model/
    generative.py                         # 描述模型数学、回放与模拟
    fitting.py                            # 参数配置解析与优化
  categorical/
    generative.py                         # 独立 categorical exploration、回放与模拟
    fitting.py                            # categorical 参数配置与 DE+L-BFGS-B 拟合

scripts/
  data/process_dataset.py                  # 原始 MAT 直接合并、清洗并生成 joblib
  descriptive/core/fit_one.py              # 单数据集 exploration 拟合入口
  descriptive/core/fit_multiseed.py        # exploration 多 seed 可辨识性拟合
  descriptive/core/multiseed_analysis.py   # 多 seed 拟合分析图
  descriptive/core/plot_single_fit_diagnostics.py # 单 fit 综合诊断图
  descriptive/categorical/fit_multiseed.py # categorical exploration 多 seed 拟合
  descriptive/categorical/plot_diagnostics.py # categorical 多 seed 诊断图
  descriptive/categorical/fit_gamma_profile.py # 无正则、固定 gamma 验证
  descriptive/categorical/plot_gamma_profile.py # 固定 gamma 结果诊断
  descriptive/categorical/plot_gamma_penalty.py # 已有 profile 上的正则敏感性
  descriptive/categorical_exploration.yaml # 正则主配置：gamma<=100, lambda=0.01
  descriptive/categorical_gamma_profile.yaml # 独立 profile 配置：lambda=0
  descriptive/predict_single/fit_models.py # 当前模型集合拟合入口
  descriptive/predict_single/plot_model_diagnostics.py # 单模型诊断
  descriptive/predict_single/plot_group_comparison.py  # 组内比较
  descriptive/predict_single/plot_global_comparison.py # 全局比较
  simulation/generate_data.py              # 仿真数据生成
  simulation/fit_recovery.py               # 仿真数据回拟合
  simulation/plot_recovery.py              # 仿真恢复诊断图
  simulation/simulate_from_fit.py          # 用 fitted 参数生成行为模拟
  regression/                              # 黄金基线验证工具

tests/
  test_model.py                           # 模型核心单元测试
  test_fit_script.py                      # 脚本级集成测试
```

## 运行 / 测试命令

默认运行环境为 `conda` 中的 `uncertainty` 环境。执行仓库命令前，先激活环境：

```powershell
conda activate uncertainty
```

当前仓库没有锁定环境文件，首次运行前请在该环境内安装依赖：

```powershell
python -m pip install numpy pandas scipy h5py joblib pytest
```

数据预处理：

```powershell
python scripts\data\process_dataset.py all
```

分阶段拟合主入口（默认只执行 exploration；stopping / choice 需要显式开关）：

```powershell
python scripts\descriptive\core\fit_multiseed.py --datasets Yaya_mask_3 --n-seeds 1 --max-workers 1
```

当前 descriptive exploration 固定使用 single + center observation + predict first + raw + expected + fixed sigma_prior=5，只保留 policy、forgetting、bias 和少量固定参数开关：

```powershell
python scripts\descriptive\core\fit_multiseed.py --datasets Xixi_mask_8 --n-seeds 10 --max-workers 10
```

结果输出规则：

- 每个独立拟合任务只保存一个 `outputs/descriptive/*.joblib`
- 模型规格与 fit seed 写入扁平文件名，不创建 `<model_spec>/` 二级目录
- exploration、belief、可选 stopping、choice 保存在同一个嵌套 dict 中
- 所有图片写入根目录 `figures/`，不写入 `outputs/`
- 不保存额外 summary CSV、JSON 或日志文件

Categorical 实验单独保存在 `exploration/`：

- 主拟合使用 `scripts/descriptive/categorical_exploration.yaml`，目标为
  `NLL + prediction_count * gamma_lambda * gamma`，默认 `gamma_lambda=0.01`。
- 主结果与四张诊断图分别保存到 `exploration/categorical_uniform_gamma100_reg001/data/`
  和该目录同级的 `figs/`；每个拟合只保存一个 joblib。
- 固定 gamma 验证使用 `scripts/descriptive/categorical_gamma_profile.yaml`，
  默认无正则，结果与图保存在 `exploration/categorical_gamma_profile/`。
- 两套配置分开维护，不改写已有结果的配置字段；更换模型配置时使用独立输出目录。

运行单元测试，优先使用标准库 `unittest`：

```powershell
python -m unittest discover -s tests -p "test_*.py"
```

如果本地已安装 `pytest`，也可以运行：

```powershell
python -m pytest tests
```

## 代码规范

1. 保持当前“面向过程”的实现风格，优先新增纯函数，避免无必要地引入类层级或隐式状态。
2. `src/uncertainty/model/` 下的核心逻辑应尽量保持可复用、可测试；命令行入口和 I/O 逻辑放在 `scripts/`。
3. 新增或修改数值函数时，延续现有做法：
   - 使用 `numpy.float64`
   - 对 shape、取值范围、有限性做显式校验
   - 对 `softmax`、`log`、`exp` 等数值敏感步骤保留稳定性保护
4. 外部数据约定继续使用任务节点编号 `1..14`；几何空间里的中心点 `O` 仅在 `geometry` 中作为索引 `0` 使用，不要混入 trial 的 `fixation_seq`。
5. 路径、文件系统操作统一使用 `pathlib.Path`。
6. 新函数尽量补充类型标注；复杂数值逻辑可写短注释，解释“为什么这么做”，不要写重复代码含义的注释。
7. 涉及随机性的逻辑必须暴露 `seed`，保证拟合和测试结果可复现。
8. 修改合法路径、几何结构、参数边界、损失函数定义时，必须同步更新测试与相关文档。

## 不要做的事

1. 不要随意修改 `data/raw/` 下的原始数据文件；处理结果写入 `data/processed/`。
2. 不要把临时结果、缓存、`__pycache__/`、`.pytest_cache/`、拟合输出目录直接提交到仓库。
3. 不要在 `src/uncertainty/model/` 里写死与某个本地路径、某个用户环境绑定的逻辑。
4. 不要偷偷改变节点编号语义、`LEGAL_PATHS` 顺序、几何距离定义；这会直接影响损失函数、拟合结果和测试预期。
5. 不要跳过输入校验。这个仓库大量依赖固定 shape 与固定编号约定，静默容错通常会把问题拖到更深层才暴露。
6. 不要把脚本逻辑复制一份到测试里；测试应调用公开函数或脚本模块，避免实现与测试一起漂移。
7. 不要在未经确认的情况下重写现有中文文档中的理论定义；若实现与文档不一致，应先对齐两者再提交。

## 完成标准

满足以下条件，才算一次合格交付：

1. 改动与本仓库当前结构一致：核心算法在 `src/uncertainty/model/`，入口在 `scripts/`，验证在 `tests/`。
2. 相关命令可以说明清楚并可复现；如果依赖缺失或环境受限，需明确写出阻塞点。
3. 涉及行为变化的修改，至少新增或更新一条对应测试；若无法自动测试，需说明原因与人工验证方式。
4. 不破坏现有数据约定：
   - `node_values` 长度为 14
   - `fixation_seq` 仅包含 1..14
   - `chosen_path` 为长度 3 的合法路径
5. 可继续计算的数据结果写入 `outputs/`，图片写入 `figures/`，不要污染原始数据目录。
6. 文档、默认参数、脚本帮助信息与实际实现保持一致，避免“代码已变但说明没变”。
