# 实验、评估与输出约定

## 数据与训练

Xixi四份BHV mask、Yaya四份MVB mask；No mask分别Xixi5、Yaya20。只有choice_valid=True，
Yaya mask另需reveal_radius≈2.4（绝对容差1e-9）。保留源行顺序，seed1234对trial_uid置乱，
floor(.7N)/floor(.85N)切分TRAIN/VALIDATION/TEST。四种新模型共用独立manifest，
不读取旧checkpoint或旧划分文件。No mask完整TRAIN。

每次更新每个mask条件取128trial，较小条件用完重新置乱。epoch更新数是最大TRAIN数量/128向上取整。
条件等权，No mask单独拟合。先完成Xixi mask，再完成其余分组，共16份。

每条件loss：

\[
L_c=\frac{\sum_i\sum_{t<T_i}-\log\pi^f_{it}(f_{i,t+1})}{M\bar T_{c,train}}
+\frac1M\sum_i[-\sum_{t<T_i}\log(1-h_{it})-\log h_{iT_i}-\log\pi_{iT_i}(y_i)].
\]

均为完整stopping-time likelihood，没有类别权重、额外终点项或gamma惩罚。
长度仅用于mask/终点监督，不进入decision特征。平均长度仅从TRAIN计算。
float64、Adam .001、clip5，每份500epoch，每5epoch验证（第1和最后epoch也验证）。
验证选择注视NLL/事件+停止时刻NLL/trial+choice NLL/trial的条件等权平均。
不会自动按准确率挑选checkpoint；不提前停止，不打开TEST。

近处精度初值1/P0，afar=0，gamma=5.323548782078812，r=.99。
注视PyTorch默认线性初始化；读出正参数初值1，后验STOP confidence权重.1，STOP bias−1。
不继承旧权重。gamma限制[.05,100]，afar和r在[0,1]，正参数softplus。

## 数值与性能

后验积分固定Sobol点，先审计64/256/1024点的独立概率误差、质量和及梯度。
默认门限最大绝对概率误差.002、归一化前质量误差.005；这些是数值门限，不看行为准确率。
每份后验模型分析时另保存实际状态的质量误差。真实拟合后以更密积分核查验证集，
若误差影响NLL/预测，则不能宣称数值稳定，应提高精度并重新训练，不用TEST校准精度。
GPU测速包含前向、反向和Adam更新，预热后同步计时，记录batch有效state数及峰值显存。
不将无梯度单次前向速度当作完整拟合速度。

## 模拟与统计

只对VALIDATION的相同奖励任务配对生成，三个seed1234/1235/1236。
每个任务和每个时刻预生成独立uniform，分别用于STOP、注视、choice；同一seed在模型间共享。
先判断STOP，再判断max_fixations=30上限；仍continue则强制choice并记录truncated。
这类上限事件不计为自主STOP。另保存deterministic模拟用于阈值检查。

行为文件保留trial_uid、session及任务字段；fixation_seq和chosen_path由模拟产生，
choice_valid=True，is_optimal由任务奖励重新计算，不复制真实行为衍生字段。
模拟metadata另存截断、seed、真实任务ID、终点均值/方差及STOP概率序列。

验证指标：注视Top1/Top2、continue/terminal/整体STOP Top1、choice Top1/Top2、
三项NLL与混淆矩阵。条件等权平均和每条件结果分别保存；整体STOP按有效state计数，
不是两类均衡准确率。

次数图：trial比例，0也计入；真实和每seed使用相同trial数量。蓝色带为三个seed最小至最大，
不是trial标准误。最优/前两名按真实奖励严格更高的路径数量排名，保留并列。
模拟choice条形误差为三个seed之间的SD，不是行为采样不确定性的完整置信区间。
尾部固定定义为fixation count≥10，另报Wasserstein和截断率。
终止hazard的分母是仍在观察的trial，截断不进入自主停止分子。

节点方差随注视次数的分析仅保留t≤真实长度的trial，不延长终点状态；区分已注视和未注视节点。
trial图固定取VALIDATION源顺序中前两个choice错误和首个正确例子，不按图形效果挑选。
图中belief为模型回放推断，不是直接观测的猴子belief。

AIC/BIC用TRAIN完整原始行为NLL（不做注视或条件归一化），BIC的N固定为独立trial数。
checkpoint由验证选择、训练目标含归一化，因此只作描述参考，不作为严格MLE模型证据。

## 隔离

所有输入来自processed；所有写入在本目录results。新package不导入uncertainty或旧scripts。
TEST只存划分ID；数据适配器拒绝请求TEST子集。旧模型与论文、slides、输出不修改。
旧结果有不同分组及uncertainty定义，不把历史准确率差异直接解释为高斯分布的因果收益。
