# 新实验输出

统一训练命令默认将新拟合写到这里。已有论文结果保留在原位置，索引见 [registry.yaml](../configs/experiments/registry.yaml)。目录中的训练输出和临时文件均不纳入 Git。

| 编号 | 训练输出根目录 |
|---|---|
| 1 | `baseline/` |
| 2 | `diffusion/` |
| 3 | `posterior/` |
| 4–6 | `bayesian/standard/` |
| 7 | `bayesian/expected_weighted/` |
| 8–10 | `bayesian/sampled_weighted/` |
| 11–13 | `bayesian/sampled_unit/` |
| 14–16 | `bayesian/expected_unit/` |

训练和批处理的 `--output` 替换表中对应的根目录。验证和模拟默认读取原有归档，使用 `--input` 指向上述某个根目录可改读新结果。独立验证模拟默认输出到 `simulation/<编号>/<数据集>/`，已有同名文件不会被覆盖。
