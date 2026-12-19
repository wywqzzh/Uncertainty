# 保留模型的回归核查

从仓库根目录执行。完整回放需要原拟合设备及兼容的 CUDA 环境。以下检查不重训、不选轮、不评估 TEST。

```bash
conda activate BayesianBrain
export PYTHONPATH=src:.
python scripts/run.py --list
python scripts/analyze.py --models 1 2 12 15 17
python scripts/verify.py --all
python scripts/verify.py --all --replay
python scripts/fit/formal.py --verify-only
python scripts/fit/history_choice.py --verify-only
python scripts/fit/history_stop.py --verify-only
python -m unittest discover -s tests -p 'test_*.py'
```

| 对象 | 核查范围 |
|---|---|
| 1、2 | 按原训练网格和验证 ID 回放各阶段分数与逐 trial NLL。模型 1 的补充批次参与回放，跨模型比较只纳入 10 个正式条件 |
| 12 | 按原随机流比对验证预测、有效样本数、每个任务 128 次模拟的轨迹、选择和截断标记 |
| 15、17 | 从正式目录加载，核对训练配置、输入指纹、验证预测和 Tree＋History 的配对转移数 |
| History Choice、History STOP | 用各自的只读入口检查拟合和验证表 |

DDM 选轮时使用 193 个空间网格点和 48 阶求积。数值审查后使用 385 个点和 96 阶求积。复核原始选轮分数时恢复训练网格，模拟使用审查后的网格。

本次清理前后，五个登记模型的等权验证汇总逐字节一致。对模型 12、15、17 及两种独立 STOP 对照的 30 份权重，在固定合成输入下覆盖 50 个条件，损失、梯度、预测和固定随机种子的模拟输出指纹一致。论文图 1–5 在临时目录用原面板合订，七页按 150 dpi 渲染后逐像素一致。
