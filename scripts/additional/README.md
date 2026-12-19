# 独立研究

正文与补充图的统计和绘图分别由 [analysis](../analysis/README.md) 和 [plot](../plot/README.md) 完成。以下三个模块按需单独运行。迁移后仍使用原始结果目录。

| 模块 | 用途 | 已有结果 |
|---|---|---|
| [参数恢复](parameter_recovery/) | 用模拟数据检验参数能否恢复 | [统计与拟合](../../data/parameter_recovery/experiment_a/) · [图片](../../figures/parameter_recovery/experiment_a/) |
| [形状相似性](shape_similarity/analyze.py) | 生成六种刺激，比较图像特征 | [刺激及相似性图](../../figures/shape_similarity/) |
| [眼动质量](eye_quality/check_quality.py) | 检查 Yaya MVB 的注视提取与节点匹配 | [统计、示例与人工复核](../../exploration/yaya_mask_mvb_eye_quality/) |

## 参数恢复

已有实验 A 采用 Xixi5。当前主流程采用 Xixi15，不能直接将旧归档作为新版本的恢复结果。完整实验步骤见[实验 A 说明](../../docs/parameter_recovery_a.md)。

## 运行方式

从仓库根目录运行。以下两条命令写入新的临时目录，分别从已有统计表重画恢复结果和生成刺激相似性图。

```bash
export PYTHONPATH=src:. MPLBACKEND=Agg
work=$(mktemp -d)
python -m scripts.additional.parameter_recovery.report --plot-only --figures "$work/recovery"
python -m scripts.additional.shape_similarity.analyze --output-dir "$work/shapes"
```

## 眼动质量

打开 [quality_review.ipynb](eye_quality/quality_review.ipynb) 可直接查看现有统计和人工复核记录。需要重做全量质检时，从仓库根目录运行 `PYTHONPATH=src:. python -m scripts.additional.eye_quality.check_quality`。该命令会从原始记录重新提取有效试次的注视，更新原目录中的三个统计 CSV 和 `summary.json`，保留人工标注及示例图片。
