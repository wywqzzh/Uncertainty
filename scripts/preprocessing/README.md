# 数据预处理

在项目根目录运行。以下命令将新生成的文件写入临时目录，保留正式数据和划分。

```bash
conda activate BayesianBrain
export PYTHONPATH=src:.
work=$(mktemp -d)
```

## Step 1　提取注视序列并整理试次

[step1_extract_fixations_and_trials.py](step1_extract_fixations_and_trials.py) 读取原始 MAT，整理节点价值、路径选择和注视序列。每个条件保存两份试次表，带 `_dedup` 后缀的版本仅合并连续重复注视。

- Xixi15 和 Yaya20 从 MATLAB table 读取 `lookLoca`，需要可调用的 `matlab` 命令。
- BHV/MVB 优先读取已有的注视序列。缺少序列时，从 `Eye` 坐标检测扫视、划分注视区间并匹配任务节点。详见[眼动处理](../../docs/eye_movement_processing.md)。

```bash
python -m scripts.preprocessing.step1_extract_fixations_and_trials all --output-dir "$work/processed"
```

将 `all` 换成一个或多个来源名即可局部处理。十份正式数据来自 `Xixi15`、`Yaya20`、`Xixi_mask_bhv` 和 `Yaya_mask_mvb`。`Yaya_mask_bhv` 的四份数据仅用于补充分析。

## Step 2　检查单个试次的注视检测（可选）

[step2_plot_fixation_detection.py](step2_plot_fixation_detection.py) 直接读取原始 BHV/MVB 记录，输出空间轨迹、时间序列和逐次注视的节点匹配图。试次编号从 1 开始。此步骤可独立运行。

```bash
python -m scripts.preprocessing.step2_plot_fixation_detection \
  --file data/raw/Xixi_bhv_mat/260717_Xixi_mvb_mask_layer3_v260703.mat \
  --trial 14 --output-dir "$work/eye"
```

## Step 3　生成并核对试次划分

[step3_generate_trial_splits.py](step3_generate_trial_splits.py) 和步骤 4 均读取[正式处理目录](../../data/processed/)，不会自动切换到步骤 1 的临时输出。

按[正式配置](../../configs/datasets.yaml)筛选合法试次，以种子 1234 按 70/15/15 划分训练、验证和测试集。默认核对训练及验证 ID 的顺序和[冻结指纹](../../configs/trial_splits.json)。指定 `--output` 时仅写入新的候选指纹文件。

```bash
python -m scripts.preprocessing.step3_generate_trial_splits
```

## Step 4　汇总数据规模

[step4_summarize_datasets.py](step4_summarize_datasets.py) 按条件统计场次、试次筛选、去重前后注视次数、零注视试次和各划分大小。省略 `--output` 时只打印表格。

```bash
python -m scripts.preprocessing.step4_summarize_datasets --output "$work/datasets.csv"
```

[正式统计表](../../data/paper/datasets.csv)中的 Xixi No mask 来自 Xixi15 的 15 个场次。筛除 420 条无效选择后保留 11,636 条，其中 6 条没有探索注视。
