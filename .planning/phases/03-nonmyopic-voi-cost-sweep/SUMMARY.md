# Plan 3.1 执行摘要：非短视 VOI（2-step 前瞻）

**状态:** ✅ 完成
**日期:** 2026-05-07
**需求:** VOI-02

## 执行结果

| Task | 描述 | 状态 | Commit |
|------|------|------|--------|
| 1 | 实现 `two_step_voi` 函数 | ✅ | `2c21f5d` |
| 2 | 实现 `voi_depth_argmax` 统一入口 | ✅ | `2c21f5d` |
| 3 | 修改 `simulate_voi_trial/batch` 支持 `depth` 参数 | ✅ | `4baaf64` |
| 4 | 更新 `model/__init__.py` 导出 | ✅ | `92dfb8d` |
| 5 | 编写 2-step VOI 单元测试 | ✅ | `3b2c457` |

## 修改文件

| 文件 | 变更 |
|------|------|
| `model/voi.py` | 新增 `two_step_voi`（2-step 前瞻 VOI）和 `voi_depth_argmax`（深度统一入口） |
| `model/optimal.py` | `simulate_voi_trial` 和 `simulate_voi_batch` 新增 `depth` 参数，注视选择从 `voi_argmax` 替换为 `voi_depth_argmax` |
| `model/__init__.py` | 导出 `two_step_voi`, `voi_depth_argmax` |
| `tests/test_voi.py` | 新增 `TestTwoStepVoi`（6 个测试）和 `TestVoiDepthArgmax`（4 个测试） |
| `tests/test_optimal.py` | 新增 `TestDepthInSimulation`（6 个测试） |

## 关键实现细节

### two_step_voi
- 公式: `EIG(j) = ΔH_j + max_k ΔH_k|j`
- 后验 σ 通过 `compute_posterior_sigma` 计算（D-02: 完全解析，不采样 r）
- 第二步取 argmax（D-01），非期望值
- mu 不变（D-03: myopic VOI 只依赖 σ）
- 计算量 O(14²)=196 次内部调用，实测 < 1ms

### voi_depth_argmax
- depth=1 退化为 `voi_argmax`（D-04）
- depth=2 调用 `two_step_voi` 再取 argmax
- 非法 depth 抛出 ValueError

### simulate_voi_trial/batch depth 参数
- 默认 depth=1（myopic），向后兼容
- 注视选择统一使用 `voi_depth_argmax(mu, sigma, ..., depth=depth)`

## 测试结果

- **85 个测试全部通过**（test_voi: 35, test_optimal: 50）
- 核心不变量验证: `two_step_voi[j] ≥ all_node_voi[j]` 对所有 j 成立
- depth=1 退化验证: `voi_depth_argmax(depth=1) == voi_argmax`
- SIM-03 一致性: depth=2 时 belief 轨迹与猴子模型最大差 < 1e-12
- 性能: two_step_voi 单次调用 < 1ms（10 次平均）

## 潜在风险

- 当前实现中 2-step argmax 在均匀 sigma 下可能与 myopic argmax 一致——这在几何结构对称时是数学必然，非 bug
- depth=2 的仿真步数可能与 depth=1 不同，下游 cost_sweep 脚本需考虑此差异
