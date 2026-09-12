# Categorical 猴子探索模型

当前维护六类别 belief 的节点级 exploration 模型。任务几何和输入验证位于
`src/uncertainty/task/`，模型数学、回放、模拟和拟合位于
`src/uncertainty/categorical/`。

## 目录

```text
data/raw/                          MATLAB 原始数据
data/processed/                    处理及条件拆分后的 joblib
src/uncertainty/task/              几何与 TrialBatch
src/uncertainty/categorical/       模型、优化、互信息和 switch 校准
scripts/data/                     数据处理与 mask/线宽拆分
scripts/descriptive/categorical/   拟合、任务池、诊断及比较
scripts/analysis/                  形状混淆矩阵与距离函数分析
docs/                             categorical 数学与任务说明
exploration/                      拟合结果和诊断图
figures/shape_similarity/          形状图与视觉混淆矩阵依据
tests/                            模型、任务和脚本测试
bak/                              保留备份，Git 忽略
```

## 环境与数据

```bash
conda activate uncertainty
python -m pip install numpy pandas scipy h5py joblib matplotlib numba pyyaml
python scripts/data/process_dataset.py all
python scripts/data/split_mask_dataset.py Xixi_mask_8
```

数据处理支持 `Xixi5`、`Xixi15`、`Yaya20`、`Yaya_mask_3` 和
`Xixi_mask_8`。同时保存原 fixation 序列和连续重复节点去重后的
`_dedup` 版本。mask 数据按实际 mask 数量和线宽拆分。

新 BHV 数据按 contrast 分组：

```bash
python scripts/data/process_dataset.py Xixi_mask_bhv Yaya_mask_bhv
```

分别读取 `data/raw/Xixi_bhv_mat/` 和 `data/raw/Yaya_bhv_mat/`，
合并 session 后按 `unfix_shape_contrast_level` 的实际取值分组，保存为
`data/processed/<dataset>/<dataset>-c<contrast>.joblib` 和对应 `_dedup.joblib`。
保留来源 dataset、session、trial_uid、mask 数量、线宽，并新增
`contrast`、`eye_sample_rate`、`reveal_radius`、`reveal_hold_time`。
其中后两个字段记录实验揭示设置；fixation 提取仍采用分析半径2.5和
连续停留40 ms，时间轴按每个行为文件的 `MLConfig.AISampleRate` 计算。
未配对的 mask 参数文件会提示并跳过。旧数据的提取规则保持不变。

拟合这些子数据集时，用 `--data-dir data/processed/Xixi_mask_bhv`
或 `--data-dir data/processed/Yaya_mask_bhv` 指定其目录。

新眼动提取流程单独运行，不覆盖上述数据：

```bash
python scripts/data/process_dataset_eye.py all
python scripts/data/split_mask_dataset.py Xixi_mask_8 --data-dir data/processed_eye
```

结果写入 `data/processed_eye/`，目录和字段沿用旧格式。已有 `lookLoca`
或节点序列直接使用；没有序列时，1000 Hz使用原始样本，其他采样率线性
插值到1000 Hz，按首次20至其后的首次22进行扫视/注视分段，再去掉中心0和空白-1。
两套输出中的 `Xixi_mask_8` 主数据与条件子数据均放在各自的 `Xixi_mask_8/` 子目录。
每组同时保存保留重复和连续去重两份 joblib，并在终端报告与
`data/processed/` 中同一 trial 的序列差异。新旧事件窗口相同，但空间布局及
分段规则不同，差异不能单独归因于插值方式。旧脚本的默认提取规则不变。

## 当前实验

两组均使用归一化特征、静态 switch、class 0/1 编码和目标树上下偏好，
关闭 MI；遗忘组额外拟合 retention。参数范围、固定值和优化器由 YAML 指定。

| 配置（位于 scripts/descriptive/） | 结果根目录（位于 exploration/） |
|---|---|
| categorical_entropy_static_normalized.yaml | categorical_class01_static_norm/ |
| categorical_entropy_static_normalized_forgetting.yaml | categorical_class01_static_norm_forget/ |

两组各保留五个数据集、每个数据集200份拟合结果。优化目标由 NLL、gamma
正则和可选 accuracy penalty 组成，具体公式见
[categorical 模型文档](docs/categorical_exploration_model.md)。

## 拟合与画图

无遗忘版本使用默认配置和默认结果目录：

```bash
python scripts/descriptive/categorical/fit_multiseed.py \
  --datasets Xixi_mask_8_mask-20_width-0.050_dedup --n-seeds 200 --max-workers 200
python scripts/descriptive/categorical/plot_diagnostics.py \
  --datasets Xixi_mask_8_mask-20_width-0.050_dedup
```

遗忘版本需要同时指定配置、结果和图片目录：

```bash
python scripts/descriptive/categorical/fit_multiseed.py \
  --config scripts/descriptive/categorical_entropy_static_normalized_forgetting.yaml \
  --datasets Xixi_mask_8_mask-20_width-0.050_dedup --n-seeds 200 --max-workers 200 \
  --output-dir exploration/categorical_class01_static_norm_forget/data
python scripts/descriptive/categorical/plot_diagnostics.py \
  --datasets Xixi_mask_8_mask-20_width-0.050_dedup \
  --results-dir exploration/categorical_class01_static_norm_forget/data \
  --output-dir exploration/categorical_class01_static_norm_forget/figs
```

`fit_experiment_pool.py` 复用相同单任务拟合函数，将两个配置的
dataset × seed 任务放入一个进程池。`plot_dataset_comparison.py` 用于多数据集综合图。
各入口的 `--help` 列出完整参数。

每次拟合原子保存一个 `data/<dataset>/<dataset>_seed-<seed>.joblib`。
诊断图保存在对应实验的 `figs/<dataset>/`；参数稳定性使用首个显著
objective 跳跃前的 seed，其余诊断使用 objective 最低的拟合。
修改实验配置时使用独立输出目录。

## 纯 GA 拟合

GA 使用可选依赖 `pymoo==0.6.2`，仅选择 `optimizer: ga` 时加载。
在当前 conda 环境安装，不使用 `--upgrade`，保留已有 NumPy、SciPy、Numba：

```bash
python -m pip install pymoo==0.6.2
python scripts/descriptive/categorical/fit_multiseed.py \
  --config scripts/descriptive/categorical_entropy_static_normalized_ga.yaml \
  --datasets Xixi_mask_8_mask-20_width-0.050_dedup --data-dir data/processed_eye \
  --output-dir exploration/categorical_static_norm_eye_ga/data \
  --smoke-test --max-workers 1
```

GA 必须显式指定输出目录；上例只做最多3条非空 trial 的8个体、2代测试，不保存。
`--dry-run` 只检查配置并列出任务。正式预算由 YAML 的七个 `ga_*` 字段共同指定，
不接受 DE/L-BFGS-B 选项。独立配置仅替换静态 switch、归一化、无遗忘、无 MI 模型的优化器。

每个 seed 独立使用库内置均匀随机种群，联合搜索所有自由参数的 `[0,1]` 坐标，
评价前还原参数 bounds。固定参数不进入种群。采用锦标赛选择、SBX交叉、多项式变异和精英保留，
不执行 DE 或梯度精修。默认单个 GA 内部串行，外层按 seed 并行；
使用 `--ga-workers 128` 时，改为单个 GA 的种群内部128进程评价，外层拟合顺序执行，
不叠加两层进程池。每个进程只准备一次数据和评分器，各代仅传递候选参数向量。
`ga_population_size` 为实际个体数，也是目标子代数；重复个体由库消除。
变异的个体概率与逐参数概率独立设置，后者为 `null` 时取 `1/n_free`。
代数包括初始种群；若重复消除导致库提前停止且无法完成预算，会明确报错。

达到代数预算后，有限有效解保存 `success=true`、`converged=false`、
`selected_stage=ga` 及 `ga_generations`；不把预算结束称为收敛。
不保存种群或逐代历史。已有诊断脚本仍按总 objective 选盆地和最优 seed，
指定新结果的 `--results-dir` 和 `--output-dir` 即可，不需要专用 GA 画图入口。
GA 不保证比现有优化器更快或准确。

raw、新版眼动数据的1024个体、500代配置为
`scripts/descriptive/categorical_entropy_static_raw_ga.yaml`，对应独立目录
`exploration/categorical_static_raw_eye_ga/`。仍通过同一拟合和画图入口运行。

## 测试与调试

```bash
PYTHONPATH=src python -m unittest discover -s tests -p "test_*.py"
python scripts/descriptive/categorical/fit_multiseed.py \
  --datasets Xixi_mask_8_mask-20_width-0.050_dedup --smoke-test --max-workers 1
```

smoke test 只做小数据短拟合，不保存结果。设置 `NUMBA_DISABLE_JIT=1`
可逐行调试；VS Code 的拟合 smoke 配置已使用该设置。
