# Value–Uncertainty 猴子探索模型

本仓库包含两条过程式建模流程：用于拟合猴子行为的 descriptive model，以及基于同一任务几何和 belief update 的 optimal agent。核心数值代码位于 `src/uncertainty/`，命令行入口位于 `scripts/`。

## 目录结构

```text
data/
  raw/                         # 原始 MATLAB 数据；mask 原始文件位于 raw/mask/
  interim/                     # MATLAB 合并后生成的 *_merged.mat / *_merged.csv
  processed/                   # Python 预处理生成的 *_clean.joblib

src/uncertainty/
  data/                        # trial 加载与校验
  model/                       # descriptive / optimal-agent 数值模型与拟合
  plotting/                    # 可复用绘图计算与 panel
  paths.py                     # 全仓库规范路径
  outputs.py                   # 扁平文件名与统一 descriptive-fit schema

scripts/
  data/                        # MATLAB 合并、导出及 Python 预处理
  descriptive/                 # 猴子数据拟合与综合诊断图
  simulation/                  # 模拟、参数恢复及诊断图
  optimal_agent/               # optimal agent 运行、拟合、搜索及绘图
  analysis/                    # 跨流程行为分析
  regression/                  # 数值基线验证

outputs/                       # 仅保存可继续计算的数据结果，不保存图、日志或 summary
figures/                       # 所有图片；与 outputs/ 完全分离
output_backups/                # 旧结果备份
tests/
```

所有结果目录均为扁平目录。模型规格和随机种子写入文件名，不再创建 `<model_spec>/` 二级目录。

## 环境

```bash
conda activate uncertainty
python -m pip install numpy pandas scipy joblib matplotlib numba
```

可选优化器：

```bash
python -m pip install cma
```

## 数据流水线

MATLAB 脚本使用脚本自身位置解析项目根目录，因此可以直接运行：

```matlab
run('scripts/data/merge_mask_data.m')
run('scripts/data/process_and_export_data.m')
```

- `merge_mask_data.m`：`data/raw/mask/*.mat` → `data/raw/Yaya_mask.mat`
- `process_and_export_data.m`：`data/raw/<dataset>.mat` → `data/interim/<dataset>_merged.{mat,csv}`
- `preprocess_data.py`：`data/interim/Yaya_mask_merged.csv` → `data/processed/Yaya_mask_clean.joblib`

```bash
python scripts/data/preprocess_data.py
```

## Descriptive 拟合

单数据集拟合：

```bash
python scripts/descriptive/fit_subject_stages.py \
  --joblib-path data/processed/Yaya_mask_clean.joblib \
  --output-dir outputs/descriptive \
  --update-mode separate \
  --normalization raw \
  --biases side,switch,class \
  --optimizer de_lbfgsb \
  --n-global-restarts 10 \
  --global-restart-workers 10 \
  --observation-mode sampled_mean \
  --observation-samples 1 \
  --observation-seed 1234 \
  --seed 1234
```

跨三个数据集并行拟合：

```bash
python scripts/descriptive/fit_model_grid.py \
  --datasets Yaya_mask,eyeMovement_Yaya_20sessions,Xixi \
  --data-dir data/processed \
  --output-dir outputs/descriptive \
  --update-modes separate \
  --normalizations raw \
  --biases side,switch,class \
  --optimizer de_lbfgsb \
  --n-global-restarts 10 \
  --global-restart-workers 10 \
  --max-workers 3 \
  --seed 1234 \
  --skip-existing
```

每个独立拟合任务只保存一个 joblib，例如：

```text
outputs/descriptive/
  Yaya_mask_de_lbfgsb_<model-spec>_fit-seed-1234.joblib
```

统一结果结构：

```python
{
    "schema_version": 1,
    "status": "complete",
    "dataset": {...},
    "run": {"model_spec": {...}, "seed": 1234, ...},
    "exploration": {
        "params": {...},
        "ll": ...,
        "belief": {
            "belief_trajs": [...],
            "final_beliefs": [...],
            "trial_ids": [...],
        },
        "optimizer_runs": [...],
    },
    "stopping": None,  # 使用 --fit-stopping 时为阶段结果 dict
    "choice": {"params": {...}, "ll": ..., "optimizer_runs": [...]},
}
```

探索阶段完成后会先原子写入 `status="exploration_complete"`，choice 完成后原子替换为 `status="complete"`。中断不会留下多个互相不一致的阶段文件。

Exploration 参数可辨识性实验使用独立入口，每个数据集保存 200 个并列结果文件：

```bash
python scripts/descriptive/fit_exploration_multiseed.py \
  --datasets Yaya_mask,eyeMovement_Yaya_20sessions,Xixi \
  --n-seeds 200 \
  --max-workers 128
```

该入口固定使用 `expected + separate + raw + fixed sigma_prior=5`，每个 fit seed 只执行一次 DE+L-BFGS-B，不拟合 stopping 或 choice。默认结果位于 `exploration/01_predict_sep/free/data/<dataset>/`。

受控 exploration 实验统一保存在根目录 `exploration/`。五类基础设置分别使用 `01_predict_sep`、`02_predict_single`、`03_skip_first_single`、`04_skip_first_sep` 和 `05_skip_first_prior`；子设置使用 `free`、`fixed` 和 `forget`。每个子设置的拟合结果写入 `data/`；同一指标在不同子设置下的图纵向合并后直接写入对应的五类基础设置目录，跨类别比较图写入 `exploration/compare/`。

低层诊断脚本生成各子设置图片后，使用以下命令合并为类级图片并删除临时 `figs/`：

```bash
python scripts/descriptive/combine_exploration_family_figures.py
```

## 诊断图

```bash
python scripts/descriptive/plot_diagnostics.py \
  --file-prefixes Yaya_mask,eyeMovement_Yaya_20sessions,Xixi \
  --output-dir outputs/descriptive \
  --figs-dir figures/descriptive \
  --update-modes separate \
  --normalizations raw \
  --biases side,switch,class \
  --optimizer de_lbfgsb \
  --fit-seed 1234 \
  --max-workers 3
```

每个拟合任务生成一张综合 PNG，保存到 `figures/descriptive/`。绘图时只读取对应的一个统一 joblib，不保存中间绘图数据或 summary 文件。

其他图默认位置：

```text
figures/simulation/
figures/optimal_agent/
figures/analysis/
```

## 观测噪声

当前 descriptive model 使用 additive-power endpoint 参数化：

```text
sigma(d) = sigma_min + (sigma_max - sigma_min) * (d / dmax)^gamma
```

内部优化 `log_sigma_min`、受约束的 `sigma_max_frac` 和 `gamma`，由参数转换自动保证 `0 < sigma_min <= sigma_max <= 30`。`update_mode=separate` 时初始化与探索使用独立端点，`normalization=raw` 时探索策略直接使用原始特征尺度。

## 测试

```bash
conda run -n uncertainty python -m unittest discover -s tests -p "test_*.py"
```

修改 belief update、参数边界、loss、任务几何或输出 schema 时，必须同步更新数值测试与脚本级 smoke test。
