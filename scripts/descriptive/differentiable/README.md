# 可微 belief 联合训练

独立模型：`src/uncertainty/differentiable/`。数学与接口见
`docs/differentiable_categorical_model.md`。只支持linear43和MLP16，全部参数始终联合训练。
配置自包含，不读取旧belief anchor或旧模型结果。

使用安装了PyTorch的环境；当前可用环境为 `BayesianBrain`。
以下命令在仓库根目录执行，脚本会设置导入路径。

```bash
conda activate BayesianBrain
python scripts/descriptive/differentiable/fit.py \
  --config scripts/descriptive/differentiable/configs/linear.yaml \
  --output-dir exploration/categorical_differentiable_linear_eye \
  --smoke-test --max-workers 1
```

smoke仅用训练/验证各32条trial，运行一个seed、两轮，不保存结果。
`--dry-run`加载并验证训练/验证数据及配置，不训练、不保存。
`--benchmark --max-workers 1`使用完整训练/验证数据运行三轮，不保存，报告耗时和峰值内存。

正式运行移除 `--smoke-test`，默认50个seed（1234～1283）、1500epoch、patience100。
CPU按seed并行，所有进程内部单线程；可用 `--max-workers 200` 设置上限，实际不超过待拟合seed数。
运行前用benchmark确认每个worker的时间/内存，不直接将旧固定特征模型的资源估计用于新模型。
单GPU使用 `--device cuda --max-workers 1`。

MLP使用 `configs/mlp.yaml`，结果另存 `exploration/categorical_differentiable_mlp_eye`。
输出为 `data/<dataset>/<dataset>_seed-<seed>.joblib`；已有相同配置的seed会跳过，配置冲突直接报错。
不保存额外CSV、JSON或日志。缓存位于临时目录并自动移除。

```bash
python scripts/descriptive/differentiable/plot.py \
  --result-dir exploration/categorical_differentiable_linear_eye
python scripts/descriptive/differentiable/evaluate.py \
  --result-dir exploration/categorical_differentiable_linear_eye
```

画图读取保存的指标，输出学习曲线、观测参数轨迹、seed分布与预测诊断。
评估CLI默认只按验证集选择checkpoint并输出其SHA256，不加载数据。
添加 `--unlock-test` 才会使用学习后的完整参数回放train/validation/test，保存到 `final/evaluation.joblib`。
之后再次运行plot会同时绘制该checkpoint的测试集诊断。测试数据不用于训练、早停或seed选择。

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_differentiable*.py' -v
```

测试包含旧实现数值对照、观测参数有限差分、变长序列/padding梯度不变、零fixation、两种读出短训练、
最佳状态重载与独立评估。smoke和测试通过代表实现可用，不代表已经完成正式拟合或提高了测试准确率。


Local 模式（原始 value + uncertainty + 全部静态 bias）沿用同一训练入口：

```bash
python scripts/descriptive/differentiable/fit.py --config scripts/descriptive/differentiable/configs/local.yaml --output-dir exploration/categorical_differentiable_xixi/local --count 1 --device cuda --max-workers 1
```

该模式复用线性终点选择头；bias 在模型初始化时预计算，权重与 belief 参数联合更新。
