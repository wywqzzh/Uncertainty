# Phase 5: 猴子模型仿真验证 — 执行总结

**执行日期:** 2026-05-07
**状态:** ✅ 完成

---

## 交付物

| 文件 | 类型 | 描述 |
|------|------|------|
| `model/validation.py` | 新增代码 | 仿真验证核心函数（4 个公开函数） |
| `scripts/3.simulate_monkey_batch.py` | 新增脚本 | 批量猴子模型仿真验证 CLI 脚本 |
| `tests/test_validation.py` | 新增测试 | 5 个测试类、23 个测试方法 |
| `model/__init__.py` | 修改 | 新增 validation 模块导出 |

## 提交记录

| Commit | 描述 |
|--------|------|
| `1386a81` | feat(validation): 实现 model/validation.py 仿真验证核心函数 |
| `fb49159` | feat(validation): 实现批量猴子模型仿真脚本 scripts/3.simulate_monkey_batch.py |
| `2d290ec` | feat(validation): 实现验证函数测试 tests/test_validation.py |
| `a1ee951` | fix(validation): 修复 χ² 检验使用列联表代替 chisquare |

## 需求完成情况

### VAL-01: 批量猴子模型仿真
- ✅ `scripts/3.simulate_monkey_batch.py` 可独立运行
- ✅ 默认 n_repeats=500，支持 CLI 配置
- ✅ 输出包含 per-seed .joblib + _metrics.joblib
- ✅ 仿真输出含 fixation_seq, chosen_path, forced_stop 字段

### VAL-02: 多 seed 稳定性验证
- ✅ 支持 ≥10 个 seed（默认 0-9）
- ✅ 同 seed 重复运行结果完全一致（测试验证）
- ✅ cross_seed_summary 包含 CV 指标（avg_steps_cv）
- ✅ 3 seed CV < 0.5（测试验证，宽松阈值因试次少）

### VAL-03: model_spec 笛卡尔积兼容
- ✅ 笛卡尔积生成器默认 4 组合（1×2×2），可配置扩展到任意组合
- ✅ 每个 simulate_trial 的 chosen_path ∈ LEGAL_PATHS（测试验证）
- ✅ global_scaling 无 normalization_stats 时报 ValueError（测试验证）
- ✅ 所有变体输出字段格式一致

### 破坏性对照
- ✅ 三组破坏性对照全部可运行（sigma_min_10x, beta_v_flip, full_random）
- ✅ 打乱参数产生的行为与真实数据统计检验可计算（KS + χ²）
- ✅ full_random 可重复（同 seed 结果一致）

## 实现细节

### model/validation.py 核心函数

1. **generate_model_spec_cartesian()** — 生成 update_mode × normalization × bias_combo 的笛卡尔积，支持快捷名 "all"/"none"/"side"/"side_switch" 和直接传 tuple

2. **generate_destructive_controls()** — 三组破坏性对照：
   - sigma_min_10x: 所有含 "sigma_min" 的键值 ×10
   - beta_v_flip: beta_v 乘以 -1
   - full_random: 在 EXPLORE_BOUNDS_BASE/STOP_BOUNDS/CHOICE_BOUNDS 边界内用 rng.uniform 重采样

3. **simulate_monkey_multi_seed()** — 对每个 seed 调用 simulate_batch，返回 per-seed 仿真结果和验证指标

4. **compute_validation_metrics()** — 计算 avg_steps, step_distribution, path_distribution, forced_stop_rate；提供 real_trials 时额外计算 KS 检验（步数分布）和 χ² 检验（使用列联表方式）

### scripts/3.simulate_monkey_batch.py

- **--fit-path / --data-path** 复用 compare_agent.py 的加载模式，自动探测 stopping/choice 参数
- **--update-modes / --normalizations / --biases** 控制 model_spec 笛卡尔积
- **--destructive** 启用破坏性对照
- **--skip-existing** 跳过已有输出文件

### 测试覆盖

| 测试类 | 方法数 | 覆盖范围 |
|--------|--------|---------|
| TestModelSpecCartesian | 5 | 笛卡尔积生成、格式校验、偏置映射 |
| TestDestructiveControls | 4 | 三组打乱、边界校验、可重复性 |
| TestSimulateMonkeyMultiSeed | 4 | 结构、可重复性、差异性、CV |
| TestComputeValidationMetrics | 4 | 基本指标、边界、KS 检验、空输入 |
| TestModelSpecVariants | 6 | update_modes, normalizations, biases, 合法路径, global_scaling |

## 测试结果

```
tests/test_validation.py — 23/23 passed (1.72s)
全部测试 322/325 passed（5 个已有失败与此 Phase 无关）
```

## 潜在风险

1. **性能**: n_repeats=500 × n_trials × n_seeds 可能较慢，建议实际使用时根据 subject 试次数调整
2. **χ² 检验**: 当路径类别过多且样本不足时，χ² 检验可能不可靠；考虑后续补充 Fisher exact test
3. **global_scaling**: 需要 normalization_stats，若拟合结果文件中缺失则会报 ValueError

---

*Phase 5 执行完成*
