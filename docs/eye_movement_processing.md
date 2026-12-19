# 数据与眼动处理

[步骤 1](../scripts/preprocessing/step1_extract_fixations_and_trials.py) 读取五组原始来源，生成十份正式数据与四份 Yaya BHV 补充数据，保留原始 MAT 文件。

## 原始来源与输出

| 输入 | 读取方式 | 输出 |
|---|---|---|
| `data/raw/Xixi15.mat` | MATLAB table，读取已有lookLoca | `data/processed/Xixi15{,_dedup}.joblib` |
| `data/raw/Yaya20.mat` | MATLAB table，读取已有lookLoca | `data/processed/Yaya20{,_dedup}.joblib` |
| `data/raw/Xixi_bhv_mat/*.mat` | BHV HDF5，读取眼动、事件与contrast | `data/processed/Xixi_mask_bhv/Xixi_mask_bhv-c{contrast}{,_dedup}.joblib` |
| `data/raw/Yaya_bhv_mat/*.mat` | 同上 | `data/processed/Yaya_mask_bhv/Yaya_mask_bhv-c{contrast}{,_dedup}.joblib` |
| `data/raw/Yaya_mvb_mat/*.mat` | 同上，2026-09-10至2026-10-08的新增批次 | `data/processed/Yaya_mask_mvb/Yaya_mask_mvb-c{contrast}{,_dedup}.joblib` |

MATLAB table使用`matlab -batch`一次转换一组文件，需要服务器上的MATLAB。`lookLoca`减100后，只保留1..14。BHV若已有fixation_seq或lookLoca则读取该序列；否则按下述算法提取。BHV文件按文件名排序合并，table中的day或文件名用于session编号。

Contrast直接读取`unfix_shape_contrast_level`，当前为1、0.25、0.125、0.0625，并在预处理入口内拆分。mask_num和noise_line_width作为原始实验元数据保留，不用于当前条件拆分。

## 探索窗口与样本时钟

以首次事件20为开始，以其后首次事件22为结束。所有时刻使用trial内毫秒坐标，窗口为\([t_s,t_e)\)。BHV采样率读取`MLConfig.AISampleRate`，缺失时沿用100 Hz；首样本时间是\(t_0=1000/f_{raw}\) ms。

1000 Hz数据直接取满足窗口条件的原始样本，首个保留样本的时刻为输出起点。其他采样率使用线性插值到1000 Hz：

\[
t_i=t_s+i,\qquad i=0,\ldots,\operatorname{round}(t_e-t_s)-1.
\]

原始样本时刻为\(t_0+k\,1000/f_{raw}\)。截取的原始索引按事件时刻换算、四舍五入并限制到记录范围，线性插值使用这些原始时刻；两端按`numpy.interp`保持边界值。

## 扫视检测

位置单位为度，速度单位为度/秒。当前设置为：

| 参数 | 值 |
|---|---:|
| 平滑 | 5样本移动平均，边界使用实际可用样本 |
| 速度阈值系数 | 4 |
| 候选合并间隔 | ≤20 ms |
| 扫视持续时间 | 严格大于5 ms |
| 扫视幅度 | 严格大于2.5° |
| ROI半径 | trial的hold_radius |
| 微扫视速度排除 | 关闭 |

对平滑后的二维位置\(\mathbf x_i\)，内部样本速度为

\[
\mathbf v_i=\frac{\mathbf x_{i+2}+\mathbf x_{i+1}-\mathbf x_{i-1}-\mathbf x_{i-2}}{0.006}.
\]

首尾两个样本分别复制最近的内部速度。每个trial、每个坐标轴独立计算稳健尺度：

\[
s_a=\sqrt{\operatorname{median}_i[(v_{i,a}-\operatorname{median}_k v_{k,a})^2]}.
\]

候选扫视满足

\[
\left(\frac{v_{i,x}}{4s_x}\right)^2+
\left(\frac{v_{i,y}}{4s_y}\right)^2>1.
\]

先合并候选，再筛除不满足持续时间或幅度的区间。合并时比较后一段首样本与前一段末样本的距离；扫视幅度为合并区间首末平滑位置的欧氏距离。

## 注视分段与节点归属

扫视mask的补集构成注视区间，内部表示为半开样本范围\([a,b)\)。位置是区间内平滑位置的平均值，开始时刻是首样本时刻，持续时间是\(b-a\) ms；单样本区间可以保留，不另设最低注视持续时间。

每个平均位置与15个ROI比较，包括中心0与节点1..14。距离不超过hold_radius即归属该ROI；若重叠则取编号最小的ROI，没有命中记为-1。BHV节点坐标由`make_geometry(distance, layout="bhv")`构造。

输出模型序列时删除0和-1，保持其余顺序及重复。缺少探索事件、窗口无有效样本、眼动非有限或检测尺度无效时，返回空提取结果，trial记录仍保留。检测有效但没有扫视时，整个窗口作为一次注视。

## trial标准化与dedup

`node_values`为长度14的1..6整数；路径由14维指示向量转为节点编号。`chosen_path`属于八条合法路径时，`choice_valid=True`，与是否最优、trial_error具体数值分别保存。奖励为路径上三个节点价值之和。无效选择保留记录，模型加载时再筛选。

原始处理文件与dedup文件同时保存。dedup只合并连续重复节点，所有其他字段、trial编号、行顺序不变。生成后对节点数值、序列编号和合法路径进行校验。

## 运行与质控

以下示例对应[预处理流程](../scripts/preprocessing/README.md)的前两步。步骤 1 可处理全部来源或单独指定数据集。步骤 2 直接读取原始记录，按需抽查。步骤 3 和 4 从正式处理目录读取数据，分别核对划分和汇总试次数。

```bash
conda activate BayesianBrain
PYTHONPATH=src:. python -m scripts.preprocessing.step1_extract_fixations_and_trials all --output-dir /tmp/uncertainty-prepared
PYTHONPATH=src:. python -m scripts.preprocessing.step1_extract_fixations_and_trials Yaya_mask_mvb --output-dir /tmp/uncertainty-mvb
PYTHONPATH=src:. python -m scripts.preprocessing.step2_plot_fixation_detection --file data/raw/Xixi_bhv_mat/260717_Xixi_mvb_mask_layer3_v260703.mat --trial 14
PYTHONPATH=src:. python -m scripts.preprocessing.step2_plot_fixation_detection --file data/raw/Yaya_bhv_mat/260818_Yaya_mvb_mask_layer3_v260703.mat --trial 7
PYTHONPATH=src:. python -m scripts.preprocessing.step2_plot_fixation_detection --file data/raw/Yaya_mvb_mat/261008_Yaya_mvb_mask_layer3_v260703.mat --trial 3
```

质控入口自动采用与生产相同的采样方式，不提供重采样方法对照。输出位于`figures/eye_tracking/<文件名>/trial-<编号>/`，包含空间轨迹、时间序列和`pairs/`中的逐注视图。

当前预处理入口支持上述十四份dedup输出。当前模型基准仅使用Xixi_mask_bhv四份、Yaya_mask_mvb四份、Xixi15_dedup及Yaya20_dedup。受保护的`data/raw/`、`data/processed/`还可能保留其他采集数据与中间文件，不因模型清理删除。
