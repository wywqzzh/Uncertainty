# Fig.5：平均证据轨迹、证据增长率与八路径竞争

只显示已有joint F8-8有遗忘结果，统一称DDM，r保持原训练值；不固定为某种遗忘强度。读取时过滤其他模型，覆盖两只猴子五条件、50,262个合法任务。
原模型、参数、训练、模拟、TEST划分和旧分析缓存不修改。绘图只读取已有分析表。

```bash
conda activate BayesianBrain
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/paper/figure5/analyze.py --device cuda
PYTHONPATH=src:. python scripts/paper/figure5/plot.py
PYTHONPATH=src:. python -m unittest discover -s tests -p 'test_paper_figure5*.py'
```

已有旧版示例和漂移表时，可加`--dynamics-only`。CPU可用`--device cpu`。
只更新a的分析与绘图：`analyze.py --population-only`、`plot.py --population-only`。
活动trial分析由`active_evidence.py --max-workers 12`执行，与旧joint分析缓存独立。
前向分析每次取256个trial，使用原checkpoint网格；新缓存只放在`data/paper/figure5/dynamics/`。
只有方法代码、模型、processed数据和三seed模拟的hash一致才复用缓存；原输入处理前后核对SHA256。

| Panel | 内容 | 数据/误差 |
|---|---|---|
| a | 尚未停止trial的所选/其余路径平均证据 | 2行×4列；真实历史后验/模拟；停止后退出统计，逐时刻任务聚类±1 SEM |
| b | 首次访问节点后，所属路径相对其余路径的实际漂移率，随奖励1–6变化 | 1行×2列：Xixi、Yaya；节点标准化均值、session/task聚类t95%区间 |
| c | 最高前向证据与后续STOP，领先差距与最终是否选择当前领先路径 | 真实TRAIN前缀定义六分位bin，真实/模拟共用；聚类t95%区间 |
| d | 所选/其余路径的逐trial时间平均漂移率 | 复用原五条件数据；1000次task聚类bootstrap95%区间 |

## a：不同条件的平均证据累计

两行依次为真实历史后验与模拟；均使用同一个有遗忘DDM。
四列依次为Xixi所选/其余路径、Yaya所选/其余路径。五种颜色对应No mask及四个contrast。
每组轨迹先取所选路径E/B和其余七条路径E/B的均值，从探索开始对齐，不拉伸时间。
每条后验轨迹/模拟运行在自身STOP之后退出，不再以终值贡献后续统计。
真实侧每trial有64组终止时间后验样本；在终止区间内，一个trial可有部分样本仍存活。
每任务先计算`a_i(t)=mean_k[I(t<=tau_ik)*E_ik(t)/B]`与`w_i(t)=mean_k[I(t<=tau_ik)]`，
群体均值为`sum_i a_i(t)/sum_i w_i(t)`。不能对已无贡献的trial填1，也不能将64样本计为64trial。
模拟三seed以同一方式嵌套在任务中；有效任务当量是权重和，不是三倍独立任务。
线为均值，带为这个比值的任务聚类影响量±1 SEM；阴影不是trial分布或完整Brownian噪声。
每时刻另存`tasks`（正权重任务数）、`expected_tasks`（存活权重和）、`support`（相对全部任务比例）。
不足20个贡献任务或20有效任务当量不显示；样本随时间减少，曲线不必到B。
真实侧为条件于实际注视、T和choice的回顾性扩散后验，模拟读取已有自由生成数据。
斜率同时包含trial内部变化与存活样本构成变化，不能直接解释为漂移率v。
两份截断模拟剔除并在原统计中报告。时间单位为决策区间，不是真实秒。

原始证据补图为`supplementary/average_evidence_raw`，布局、trial及时间对齐与a相同。
均值和SEM同时乘各曲线的实际B，将E/B恢复为E；每曲线B固定，因此该转换精确。
所选路径各轴共用原始证据尺度，其他路径各轴共用另一尺度；虚线标各模型实际B。
完整原始单位源表与输入hash在`evidence_population_raw.csv`、`evidence_population_raw_sources.json`。
单位转换不额外拟合、推断或模拟；归一化图与补图采用同一活动trial口径。可单独生成：

```bash
PYTHONPATH=src:. python scripts/paper/figure5/plot.py --raw-evidence-only
```

当前源表为`evidence_population_active.csv`，配套`evidence_population_active_sources.json`及
`active_evidence/`各条件缓存；旧`evidence_population.csv`是固定终值口径历史表，不再用于主图。
旧a、原始证据补图及当时整图在`supplementary/previous_stopped_population/`，旧raw表及hash在
`data/paper/figure5/previous_stopped_population/`。旧joint缓存、参数和模拟均不改动。

## b：观测后证据增长的相对速度

只取每trial对每节点的第一次访问。令包含该节点的路径集合为P_in，其余为P_out：

\[
v_{t,p}=s_p(b_t)-\rho s_p(b_{t-1}),\quad
Y_t=\operatorname{mean}_{p\in P_{in}}v_{t,p}
 -\operatorname{mean}_{p\in P_{out}}v_{t,p}.
\]

使用观测更新之后、下一个决策区间内实际进入扩散过程的v，不再画网络中间评分s的变化。
纵轴大于0表示包含该节点的路径具有更高的漂移率，不保证这些路径本身的绝对漂移率为正。
它是该区间内证据的确定性平均增长率差，不是累计证据E或Brownian随机增量。
不按最终choice定义集合，不读取未来注视。保留周边观测对其他节点的更新。
每条件只保留六个奖励水平都有支持的节点，再对节点等权平均，避免节点访问频率混杂。
聚类影响量用节点内残差，计入节点权重重新估计；不能用总体残差假装节点权重已知。
误差以session聚类，单session用trial；不足2组时CI缺失。
CSV另保留in/out的绝对漂移率。历史扣除、belief均值和熵的变化均包含在v中，
不能将纵轴解释为奖励的纯因果效应。扩散尺度固定1，时间单位为决策区间，不是真实秒。

## c：不读取未来的证据状态

每次决策区间开始，用吸收扩散前向分布计算
`E_hat[p] = E[E_t,p | 截至当前的注视及存活]`；不使用最终T、最终choice或未来注视。
长度仅作padding mask，不改变已有前缀。零注视初始E=0。真实与模拟历史都经相同滤波，
不拿模拟采样E对比真实侧的滤波均值。

- STOP图：最高E_hat/B，纵轴为该区间实际是否STOP的分箱比例。
- choice图：当前第一、二名的E_hat差/B，纵轴为最终choice等于当前领先路径的比例。
- 最终标签只用于纵轴，不进入状态或领先路径的定义。
- 每条件/模型的六个bin只用真实TRAIN前缀确定；排除初始平局、gap≤1e-9和截断终点。
- 同trial多个state和三seed保留原聚类；显示要求20个task。率CI画与[0,1]的交集，原值保留。

这些是前向状态与后续行为的关联，不是概率校准图，也不是额外的留出验证。
不同bin的时间、漂移和历史构成未匹配，不能把斜率解释成隔离后的因果效应。
当前停止规则仍是固定绝对边界，不是领先差距阈值。
补充`leader_switches`只统计相邻注视边界的滤波领先路径更换，不连续统计Brownian交叉次数，
也不称为测量到的猴子“改变主意”；截断/平局剔除，支持量与区间保留CSV。

### c的等宽分箱对照

`equal_width.py`只读已有`dynamics/*.joblib`，不重新滤波、拟合或模拟，不覆盖原图5c。
补图`supplementary/competition_equal_width`保留1行×4列，所有猴子、条件、模型和来源
共用固定数值边界：STOP为[-1,1]六等分（宽1/3），领先差距为[0,1.5]六等分（宽0.25）。
区间右闭、首区间包含左端点；横坐标用区间中心，CSV另存区间内实际均值`x_mean`。
保留原state筛选及session/task聚类t95%区间；不足20任务或空箱留空，曲线不跨空箱连线。
范围外状态单独计数，不裁剪或并入首末箱。源表与输入hash以`evidence_competition_equal_width`命名。

```bash
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/paper/figure5/equal_width.py --plot-only
```

## d及补充图

d逐trial先算完整漂移积分/总时长（含末段），真实后验先算比值再积分。
这是回顾性分析，不是前向预测检验。

单trial示例只保留在补充`example_competition`；c0.0625中最接近非空trial中位T，UID打破平局，
两模型/来源同一任务。64次后验端点/首次越界时间采样，区间使用吸收Brownian bridge条件均值。
精确长度分组保留补充`length_evidence`，T为Xixi5/6/8与Yaya9/11/12，
显示10–90% trial条件均值分位带。均不是完整Brownian噪声或参数不确定性。

## 输出

主图`figures/paper/figure5/figure5_evidence_accumulation.{png,pdf,svg}`；独立a–d在`panels/`，183mm宽、450dpi。
只有panel字母，图例在坐标区内，沿用Fig.1–4颜色、字体及猴子marker。
旧四panel主图移到`supplementary/previous_average_trajectories/`，旧生成图仍在`historical_generative/`。
活跃图使用`evidence_population_active`、`evidence_reward_drift`、`evidence_competition`、`evidence_drift`及长度/领先更换统计。
旧时间权重panel删除；`evidence_temporal`及回归缓存仅保留为历史分析记录，不参与当前绘图。
逐state/漂移记录与完整回归参数在dataset/model缓存中；输入hash、收敛、截断和bin边界另存JSON。
两个截断模拟不作为完整choice样本进入c的choice曲线；其早期存活state可用于STOP和领先更换分析。
全部是all口径、含TRAIN，不把相关或图形相似当作独立机制证明；不强制contrast单调。
完整图注`figure5_caption.md`由绘图脚本生成。

思路参考[Krajbich与Rangel2011](https://www.rnl.caltech.edu/publications/pdf/krajbich2011.pdf)、
[Bollimunta等2012](https://www.jneurosci.org/content/jneuro/32/37/12684.full.pdf)；此处为任务适配，非直接复刻。

## 当前展示范围

图5所有主图和补图均只显示DDM，包括单trial、长度分组、领先变化、原始证据和等宽分箱。没有非DDM扩散证据，不能为其虚构E或v。原CSV/缓存保留历史模型数值，但不进入当前图。旧论文图中的无遗忘展示已清理，拟合结果和模拟不删除。
