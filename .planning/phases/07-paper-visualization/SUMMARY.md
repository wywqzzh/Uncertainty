# Phase 7: 论文级可视化 — 执行总结

**执行日期**: 2026-05-07
**状态**: ✅ 完成

---

## 任务执行情况

| 任务 | 内容 | 状态 | 提交 |
|------|------|------|------|
| 7.1 | 创建统一绘图风格模块 `model/plot_style.py` | ✅ | `aaa32d8` |
| 7.2 | 创建绘图辅助函数模块 `model/plotting.py` | ✅ | `116451f` |
| 7.3 | 创建统一绘图脚本 `scripts/3.paper_figures.py` | ✅ | `ee67f92` |
| 7.4 | 创建单元测试 `test_plot_style.py` + `test_plotting.py` | ✅ | `c9bab95` |

## 需求覆盖

| 需求 ID | 描述 | 状态 | 实现位置 |
|---------|------|------|---------|
| VIS-01 | 统一 rcParams + 颜色/尺寸常量 | ✅ 完成 | model/plot_style.py |
| VIS-02 | 7 个 plot_fig* 绘图函数 | ✅ 完成 | model/plotting.py |
| VIS-03 | 统一绘图脚本 + 数据加载/保存 | ✅ 完成 | scripts/3.paper_figures.py |

## 交付文件

| 文件 | 类型 | 行数 | 说明 |
|------|------|------|------|
| `model/plot_style.py` | 新增 | ~120 | PAPER_RCPARAMS, 颜色常量, 尺寸常量, setup_paper_style() |
| `model/plotting.py` | 新增 | ~470 | 7 个 plot_fig* 函数 + 辅助函数 |
| `scripts/3.paper_figures.py` | 新增 | ~470 | CLI 入口, 数据扫描/加载/准备, 图表生成/保存 |
| `tests/test_plot_style.py` | 新增 | ~110 | 12 tests (4 classes) |
| `tests/test_plotting.py` | 新增 | ~280 | 25 tests (8 classes) |
| `model/__init__.py` | 修改 | — | 导出 plot_style 符号 |

## 测试结果

```
python -m unittest tests.test_plot_style tests.test_plotting
Ran 37 tests in 1.554s — OK
```

### 测试覆盖

- **plot_style (12 tests)**: rcParams 必需键、颜色 hex 格式、尺寸近似值、setup_paper_style 更新验证
- **plotting (25 tests)**: 全部 7 个 plot_fig* 正常输入 + None/空数组输入

## 设计决策

- F1 PMF: ECDF→PMF 使用 np.diff(np.concatenate([[0], ecdf]))
- F2 colorbar: plt.colorbar() 创建额外 axes，测试用 assertGreaterEqual
- F6 对数 x 轴: 过滤 cost=0 和 cost≥1e5 的点
- 数据缺失容错: 所有 plot_fig* 在 None/空数组时返回 N/A 空图

## 风险点

1. F1 VOI ECDF 从 Phase 4 voi_results 动态计算，可能为空
2. F6 cost_sweep 为可选依赖，缺失时退化为二分搜索历史点
3. F4 猴子模型 sigma_traj 需额外用 run_trial_forward_raw 计算

---

*Phase 7 执行完成 — 2026-05-07*
