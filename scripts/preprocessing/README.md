# 数据预处理

在项目根目录激活 BayesianBrain 环境并设置 `export PYTHONPATH=src:.`。

1. 查看眼动。BHV/MVB 数据由 [extract_segments](../../src/uncertainty/data/preprocessing.py) 提取注视。可用 `python -m analysis.visualization.eye_tracking --trial 1` 检查单次提取。Xixi15 和 Yaya20 直接读取 MATLAB table 的 lookLoca，保留已有顺序。
2. 生成试次表。运行 `python -m scripts.preprocessing.prepare_trials Xixi15 --output-dir /tmp/uncertainty-check`，将原始序列及合并连续重复节点的序列写入独立目录。MATLAB table 需要 matlab 命令。正式文件位于 [data/processed](../../data/processed/)。
3. 核对划分。运行 `python -m scripts.preprocessing.prepare_datasets` 检查十个正式数据集的训练、验证 ID 和顺序。指定 `--output` 仅写入新的候选清单，不能替换已冻结的划分。
4. 汇总试次。运行 `python -m scripts.preprocessing.check_data --output data/paper/datasets.csv`。按数据集统计剔除数量、去重前后注视次数、场次和划分大小，不计算模型预测。

Xixi No mask 使用 Xixi15 的 15 个场次。筛除 420 条无效选择后保留 11,636 条，包括 6 条零注视试次。其余九组沿用原始划分。详见[眼动处理](../../docs/eye_movement_processing.md)。
