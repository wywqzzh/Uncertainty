# 注视记忆与路径证据：预先确定的比较流程

本轮任务自由探索时间不固定；contrast 越低，图像越不清晰。旧文档的固定探索时长不适用于本轮数据。

## 数据与选模

- 开发数据：Xixi_mask_bhv-c0.0625_dedup，仅合法选择 trial，沿用按 session 的 70/15/15 划分。
- 三个候选：修正 BHV 几何的 Joint state 基准；加入因果注视记忆；在同样记忆上加入决策证据泄漏。
- 每个候选 Adam 0.001，batch 128，1500 epoch 上限，patience 100，seed 1234。观测参数和全部决策参数联合优化。
- 选择 epoch 的标准：验证集注视 NLL / (trial 数 × TRAIN 平均注视数) + 每 trial stopping-time NLL + choice NLL。损失另外包含 0.01 gamma；选择分数不含正则。
- 第一轮只生成训练和验证结果。新候选只有在验证预测损失更低、模拟 TV 不比修正基准高超过 0.02 时才有资格推荐。符合条件者取验证损失最低者。
- 验证集闭环随机模拟使用相同合法任务、共同随机数、max_fixations=30，重复 10 次；TV 定义为计数直方图总变差距离，31+ 单独一格。关注均值、尾部（>10）、截断、分位数，并报告重复间波动。
- 冻结候选后，统一计算测试指标，不据测试结果继续调参。既有实验已经多次查看同一测试集，因此本轮测试不能称为全新独立确认。若有收益，应后续在独立条件/会话确认。
- 全部候选结果保留，不只报告最好结果。不预设 terminal stop 一定能达到 80%。

## 模型

BHV 几何显式写入 config.task.layout；历史 checkpoint 没有该字段时仍保留原 tilted 几何。新比较中全部候选使用相同 BHV 布局。

原始 51 维特征追加 29 维因果注视历史：14 个是否已注视、14 个累计注视次数除以 (已完成总次数+1)、log(1+已完成总次数)。节点均值按已知奖励边界转换为 (mean-3.5)/2.5。总计 80 维。中心观察不计入节点注视。

独立 fixation MLP 和路径证据 MLP 均为 80→16(tanh)→输出。记忆模式直接使用当前证据 U_t。泄漏模式 E_0=U_0，E_t=rho E_(t-1)+(1-rho)U_t，其中 rho=sigmoid(raw_rho)，初始 0.5。证据可以升降，belief 无遗忘。

停止 h_t=sigmoid(max(E_t)-1)，条件路径概率 softmax(E_t)。训练与模拟一致，完整 stopping-time likelihood 不改成类别均衡 CE。特征不读取真实长度、最终选择、未来注视或测试统计量。长度只用于训练 mask 和终点监督。

这是一种带注意历史和决策泄漏的机制候选，不声称是严格最优策略，也不等于带显式扩散噪声的经典 DDM。八维证据仍允许共同分量控制停止，需在诊断中检验，不能由共享输出自动宣称机制绑定。

## 文献依据

- Krajbich, Armel & Rangel (2010): 注视调节价值比较；https://www.nature.com/articles/nn.2635
- Usher & McClelland (2001): 决策累积可以有泄漏和竞争；https://stanford.edu/~jlmcc/papers/UsherMcC01.pdf
- Tajima, Drugowitsch & Pouget (2016): 基于价值与不确定性的停止决策；https://www.nature.com/articles/ncomms12400

上述文献提供结构动机，不构成当前实现正确或能提高预测的证据。


## 验证期追加：自适应保留门控

初轮验证显示 0–3 次注视的真实 trial 终点 STOP 命中率只有约 5%，固定泄漏没有解决。尚未打开本轮测试指标，追加 adaptive 候选：

\[
\rho_{t,p}=\sigma\left(\alpha+[W_g(x_t,E_{t-1})]_p\right),\qquad
E_{t,p}=\rho_{t,p}E_{t-1,p}+(1-\rho_{t,p})U_{t,p}.
\]

门控权重初始为零，起始保留率 0.5。其余设置一致。这是受门控递归网络启发的自适应泄漏假设，不能称为已证实的猴子神经机制；参考 [Cho et al. 2014](https://aclanthology.org/D14-1179/)。

四个候选均用 seed 1234、2345、3456 拟合，报告全部 seed，不能挑最好的 seed。总体选择依据三个 seed 的平均验证分数与平均 TV；TV 不超过基准加 0.02。冻结全部 checkpoint 哈希后，测试一次。新增候选属于验证集指导的探索，不伪称全部事先预注册。带记忆候选同时规范化输入，因此与原始基准之差不能全部归因于记忆。


## 运行与产物

本机训练使用 `/home/zzh/anaconda3/envs/BayesianBrain/bin/python`，该环境具有 PyTorch 和 CUDA。拟合使用一张 RTX 4090，最多三个进程同时使用 GPU。

依次运行 optimization 目录下的四个脚本：

1. `fit.py --seeds 1234 2345 3456`：四个候选、三个初始化，已有相同 schema 的完成结果跳过。
2. 对三个 seed 分别运行 `analyze.py --seed SEED`；运行 `summarize.py --freeze`，根据平均验证损失和分布门槛冻结模型。
3. 对三个 seed 分别运行 `analyze.py --seed SEED --subset test`；运行 `summarize.py --subset test`。
4. `simulate_selected.py`：使用预先指定的 seed 1234 checkpoint，在全部合法任务上模拟，保存同名、同字段数据。

均需 `PYTHONPATH=src:.`。默认结果根目录是 `exploration/bayesian_dynamic_decision_optimization/`。拟合文件在各 variant 的 `data/`；按 split 的图表在 `analysis/<dataset>/seed-<seed>/`；跨 seed 汇总在 `analysis/<dataset>/summary/`。

准确率图误差条是三个训练 seed 间的标准差，不是数据抽样置信区间。模拟分布阴影为训练 seed 与随机模拟重复之间的 10–90% 区间。hazard 随时间的曲线只显示风险集至少 20 个 trial 的时刻；完整计数保存在 CSV。证据轨迹按真实注视长度的 5%、50%、95% 分位选择，不根据预测成败挑例子。模拟主数据只改生成行为及其派生奖励字段；截断状态保存在单独文件中。
