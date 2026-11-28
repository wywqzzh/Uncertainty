# 模型与数值定义

## 时刻与观测

奖励保持1..6，归一化真值 x=(v−3.5)/2.5。每节点状态为 N(m,P)，P表示方差。
先验 m0=0，P0=7/15。b0是中心观察后，bt是完成第t次有效节点注视后。
中心0不是有效注视；有效节点1..14。padding不遗忘、不观测、不进入loss。

遗忘 r∈[0,1] 对先前分布与先验做混合后矩匹配：

\[
m^-=rm,\qquad P^-=rP+(1-r)P_0+r(1-r)m^2.
\]

末端边使用水平/垂直的BHV几何。D是15个位置的最大距离，
\(g_c(d)=a+(1-a)(1-d/D)^{\gamma_c}\)，\(\Lambda_c(d)=\Lambda_0g_c(d)\)。
近处精度Λ0>0、远处系数a∈[0,1]与遗忘率共享，gamma在四mask条件间不同。
No mask单独拟合。没有类别混淆矩阵或q_near正确率。

给定潜在感知 Y|x~N(x,1/Λ)，后验均值为m−+K(Y−m−)，方差(1−K)P−，
其中K=P−Λ/(1+P−Λ)。对可能感知后的后验分布求平均得到：

\[
m'=m^-+K(x-m^-),\quad
P'=(1-K)P^-+K^2/\Lambda=(1-K^2)P^-.
\]

Λ=0时不观测，使用遗忘后状态。实现不计算1/0。真实奖励仅进入环境观测更新，
decision只接收状态与上一注视。首版的感知更新是确定性的；随机模拟仅采样行为。
遗忘混合高斯化与跨时刻平均后验递推是近似，不能声称是完整感知噪声边际似然。
普通高斯允许范围外概率，不截断、不把密度标成类别概率。

## 路径分布

路径顺序固定为137、138、149、1410、2511、2512、2613、2614。
归一化路径变量为三个节点之和除以3：

\[
m_p=\frac13\sum_{j\in p}m_j,\quad
P_p=\frac19\sum_{j\in p}P_j,\quad
\Sigma_{pq}=\frac19\sum_{j\in p\cap q}P_j.
\]

原始路径奖励均值10.5+7.5mp，标准差7.5√Pp。相对SD为u_j=√(Pj/P0)，
u_p=√(Pp/(P0/3))。这是SD，不是六类或十六类熵，也不限制u≤1。

## 三个行为

注视 softmax(W[m14,u14,previous_onehot15]+b)，43→14，含输出bias。
路径均值−SD：choice=softmax((mp−λup)/τ)。
深度权重：choice=softmax(Σd αd m_pd−λd u_pd)，六个正参数。
节点权重：choice=softmax(Σj∈p αj mj−λj uj)，28个正参数。
后二者没有额外温度或路径bias。

后验choice直接为 q_p=P(Xp≥Xq,∀q≠p)，不再softmax。
使用七维高斯差值向量Dp，计算P(Dp≥0)。Genz条件积分按标准化边界从小到大排序，
固定seed1729的Sobol点用于连续积分；无硬argmax抽样梯度。
对数域计算概率，记录归一化前Σq误差。归一化仅消除数值积分小误差。
极小概率使用稳定logCDF与逆CDF；路径共享节点的协方差不可忽略。

确定性 Cj=P0/(P0+Pj)，Cp=(P0/3)/(P0/3+Pp)，先验时为.5。
CN=Σj πfix(j)Cj，CP=maxp Cp；都不是准确率。
STOP z=b+ηN(CN−.5)+ηP(CP−.5)，η均正。
后验模型另加 w logit(maxq)，w正。
h=sigmoid(z)，continue=1−h，stop+choose p=hπp，总概率和为1。
CN使用预测下一眼，不读真实下一眼，不detach其梯度。

## 实现审查

测试均匀先验矩、混合方差、平均后验的Gauss-Hermite独立积分、路径共享协方差、
对称8路概率与二路解析极限、末端/零注视loss、padding不变性、因果回放、有限梯度、
固定seed模拟和精确续训。后验审查另以SciPy多元高斯CDF审计24组状态，
包括小方差、强相关和均值相同。梯度检查扰动节点方差，始终保持协方差对称正定。

参考：Kevin Murphy, Conjugate Bayesian Analysis of the Gaussian Distribution (2007),
https://www.cs.ubc.ca/~murphyk/Papers/bayesGauss.pdf 。
Alan Genz, Numerical Computation of Multivariate Normal Probabilities (1992),
https://doi.org/10.1080/10618600.1992.10477010 。
