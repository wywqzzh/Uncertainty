# 贝叶斯动态决策模型 slides

打开 [model_slides.pdf](model_slides.pdf)。共35页，按“任务与数据→模型→结果”组织。

## 章节与页码

| 章节 | 内容 | 页码 |
|---|---|---|
| 封面 | 讲解路线 | 1 |
| 1 任务与数据 | 章节导航 | 2 |
| 1.1 | 任务结构与呈现条件 | 3–4 |
| 1.2 | trial与行为记录 | 5 |
| 1.3 | 两只猴子、五条件的数据规模 | 6 |
| 2 模型 | 章节导航及原第一页的模型综述图 | 7–8 |
| 2.1 | 信念表征：节点分布、28/43维状态 | 9–10 |
| 2.2 | 信念更新 | 11–16 |
| 2.3 | 一个区间的决策结构：时间变量与循环图 | 17–18 |
| 2.4 | 下一眼观测哪里 | 19 |
| 2.5 | 八选项DDM | 20–27 |
| 2.6 | 联合概率与loss | 28–31 |
| 3 结果 | 章节导航 | 32 |
| 3.1.1 | 论文图1c：子树选择心理测量曲线 | 33 |
| 3.1.2 | 论文图1d：Top-1/Top-2路径选择比例 | 34 |
| 3.1.3 | 论文图1e：探索访问次数 | 35 |

2.2细分为2.2.1视觉观测、2.2.2 Bayes与期望后验、2.2.3递归与记忆。
2.5细分为2.5.1路径分数与漂移、2.5.2连续累积与首次越界、2.5.3停止与路径选择概率。
2.6细分为2.6.1完整序列概率、2.6.2各项损失、2.6.3跨条件共享与联合目标。

三章分别有导航页。每页标题显示层级编号，页脚显示当前章节和小节；PDF书签保留相同层级。

## 内容与字体

模型部分仅描述数学关系：观测核、belief、注视策略、八路径扩散、停止/选择概率与目标函数。
任务与数据部分描述实验呈现、记录单位及样本规模。
结果部分的第一节仅展示论文图1的行为分析，不重复任务和时序示意图。每类结果占一页，Xixi与Yaya左右并列；No mask与四个contrast统一展示。

数据为论文当前使用的Xixi BHV、Yaya MVB各四个contrast，以及各自No mask条件。统计仅含合法路径trial，Yaya masked采用reveal_radius=2.4；数据表已与处理后的十份数据逐一核对，共50,262个trial、325,171次节点访问。

公式为 **Cambria Math**，正文英文为 **Times New Roman**。中文正文为Noto Sans CJK Light，标题为Medium。任务树、模型综述、区间循环、网络及扩散图采用统一的矢量样式；示例路径、轨迹和函数曲线用于说明数学关系。

## 源文件

`main.tex`为入口；`sections/01_task.tex`为第一章，02–08依次对应第二章综述和2.1–2.6，`sections/09_results_figure1.tex`为第三章第一节。
`assets/task_geometry.tex`为任务树，`assets/visuals.tex`定义其他示意图，`assets/data_summary.tex`保存数据表。

在本目录执行 `make` 生成PDF；中间文件在 `build/`。

## 结果图的来源与更新

`assets/results/*.pgf`是适合投影的矢量图，采用与正文一致的Times New Roman/Cambria Math字体。
它们只读取`data/paper/figure1/`的现有表格，不重新拟合、不重新bootstrap，也不改论文原图。
`sources.json`记录源表hash及panel对应关系。更新源表后，在项目根目录重新导出：

```bash
conda activate BayesianBrain
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 python scripts/paper/slides/figure1.py
make -C docs/model_slides
```

心理测量曲线的点为经验比例，仅显示n≥20且奖励差在−6至6的bin；曲线使用现有两参数logistic拟合。
无奖励差为0的trial，不补造中心点。路径表现的Top-2包含Top-1和并列第二名。
探索次数为去重后的节点访问事件，不表示真实秒数。

所有区间沿用论文95% bootstrap区间：多session条件按session重采样，Xixi No mask只有一个存储session标签，采用trial bootstrap。
浅色小点表示session均值；条件大点按trial数加权，不能对小点直接等权平均。
