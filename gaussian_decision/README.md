# 独立高斯决策模型

本目录可独立运行，只读取外部 processed 数据。不得导入父项目的模型、任务、训练、模拟、
指标或绘图模块，不读取旧 checkpoint，不修改旧结果。任务常量在本工程内固定定义。

## 四种模型

共同部分：14节点高斯矩匹配 belief、可学习遗忘、空间观测精度、43→14线性注视读出。
choice 分别使用路径均值−相对标准差、六个深度权重、14节点权重、相关高斯后验最优概率。
STOP 使用 bias＋策略加权节点确定性＋最大路径确定性；后验模型另含最大选择概率的logit。
不是DDM，没有扩散噪声、显式时间、接受度或额外隐藏层。

数学定义、近似及数值审查见 [模型](docs/model.md)。实验与图表口径见 [实验](docs/experiment.md)。

## 运行

当前环境可使用 `/home/zzh/anaconda3/envs/BayesianBrain/bin/python`。从本目录运行，
脚本只将本目录的 `src` 加入导入路径，无需安装父项目：

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
python scripts/audit_posterior.py
python scripts/fit.py --monkey xixi --partition mask --variant path_mean_sd --smoke-test
python scripts/analyze.py --run results/smoke/xixi/mask/path_mean_sd --smoke-test
python scripts/run.py --parallel 3 --epochs 500 --integration-points 256
```

完整调度须先通过后验概率审查；数值审查选择更高积分精度时须相应提高 `--integration-points`。
调度只允许一个后验模型同时运行，其余槽位可用于另外三种模型。先完成Xixi mask四种，
随后执行Xixi No mask、Yaya mask、Yaya No mask，共16份。调度锁阻止重复启动。

单项训练及续训：

```bash
python scripts/fit.py --monkey yaya --partition mask --variant node_weights --epochs 500
python scripts/fit.py --monkey yaya --partition mask --variant node_weights --epochs 500 --resume
python scripts/analyze.py --run results/fits/yaya/mask/node_weights
```

输出目录：`results/fits/{monkey}/{mask,no_mask}/{variant}/`。
每epoch原子保存 `last.pt`，验证选中时保存 `best.pt`。后续分析只用 `best.pt`。
恢复包含优化器、CPU/GPU随机状态、条件采样器位置，不重新初始化训练。
训练源代码或数值配置改变时拒绝静默续训。
在单项结果目录创建 `STOP_AFTER_EPOCH` 可在本轮结束后保存并暂停。

默认数据入口为父目录的 `data/processed`；单项入口可用 `--data-root` 指定其他副本。
只读数据，Yaya mask筛选reveal_radius=2.4；No mask完整TRAIN，不降采样。
独立的trial划分与源文件SHA256保存在 `results/splits`。
TEST只分配ID，从不运行预测、模拟或用于选模。

## 产物

配置、训练历史、参数、验证指标、三seed模拟、描述性AIC/BIC、PNG/PDF均在 `results`。
`results` 被本目录 `.gitignore` 排除。模拟行为文件保留原数据的任务字段及行为字段名；
截断、seed和终点belief放在独立metadata文件，不冒充猴子观测。

环境依赖见 `pyproject.toml`。本次开发环境：Python3.10、PyTorch2.1.2+CUDA12.1、
NumPy1.26.4、SciPy1.15.3、pandas2.3.3、matplotlib3.7.0。
