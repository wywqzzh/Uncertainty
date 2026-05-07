---
wave: 2
depends_on:
  - PLAN-3.1
files_modified:
  - model/voi.py
  - scripts/3.cost_sweep.py
autonomous: true
requirements:
  - VOI-03
---

# Phase 3 Plan 3.2: 成本参数扫描框架

实现 cost_per_fixation 参数扫描基础设施：
- `cost_sweep_configs()` 函数生成 9 个成本值
- `scripts/3.cost_sweep.py` CLI 脚本对多种 cost × depth 组合批量运行仿真

## Task 1: 实现 cost_sweep_configs 函数

<read_first>
  - model/voi.py (现有模块结构)
  - .planning/phases/03-nonmyopic-voi-cost-sweep/03-CONTEXT.md (D-06: 9 个值 [0.0, 0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 1e6])
  - model/constants.py (常量定义风格)
</read_first>

<action>
在 `model/voi.py` 中新增 `cost_sweep_configs` 函数，签名：

```python
def cost_sweep_configs() -> list[float]:
```

实现逻辑（D-06）：
1. 返回固定列表：`[0.0, 0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 1e6]`
2. 1e6 替代 ∞：极高成本确保初始 VOI < cost → step 0 即停止（0 探索下界）
3. 0.0 = 无成本：纯信息驱动，探索到信息耗尽（上界）
4. 列表单调递增，可被直接用于循环或并行化

Docstring 要求：
- 中文 docstring，Google 风格
- 说明 9 个 cost 值的含义：0.0=信息论上界、1e6=0探索下界、中间值覆盖效率-准确率权衡曲线
- 标注 1e6 替代 ∞ 的设计决策
</action>

<acceptance_criteria>
  - `grep -n "def cost_sweep_configs" model/voi.py` 返回匹配行
  - `python -c "from model import cost_sweep_configs; c = cost_sweep_configs(); assert len(c) == 9; assert c[0] == 0.0; assert c[-1] == 1e6; assert c == sorted(c)"` 无报错
  - 返回值包含精确的 [0.0, 0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 1e6]
</acceptance_criteria>

## Task 2: 更新 __init__.py 导出 cost_sweep_configs

<read_first>
  - model/__init__.py (当前导出列表和 __all__)
</read_first>

<action>
在 `model/__init__.py` 中：
1. 在 `from .voi import (...)` 行添加 `cost_sweep_configs`
2. 在 `__all__` 列表中添加 `"cost_sweep_configs"`
</action>

<acceptance_criteria>
  - `grep -n "cost_sweep_configs" model/__init__.py` 至少 2 处匹配（import 行 + __all__ 行）
  - `python -c "from model import cost_sweep_configs; print(cost_sweep_configs())"` 无报错
</acceptance_criteria>

## Task 3: 创建 scripts/3.cost_sweep.py 扫描脚本

<read_first>
  - scripts/_common.py (parse_biases, _limited_env, default_max_workers 的签名和用法)
  - scripts/2.fit_subject_stages.py (CLI argparse 风格、sys.path.insert 模式、joblib 加载模式)
  - model/optimal.py (simulate_voi_batch 的签名和返回值结构)
  - model/voi.py (cost_sweep_configs 的签名)
  - model/geometry.py (build_geometry 的签名)
  - .planning/phases/03-nonmyopic-voi-cost-sweep/03-CONTEXT.md (D-07/D-10/D-11 决策)
  - CLAUDE.md (脚本入口风格、conda activate、中文注释、type hints)
</read_first>

<action>
创建 `scripts/3.cost_sweep.py`，实现以下功能：

### CLI 参数（argparse）

```
--joblib-path     拟合输出 joblib 文件路径（必需），包含 explore_params 等
--output-dir      输出目录，默认 "outputs/cost_sweep"
--depth           VOI 深度，1=myopic，2=2-step 前瞻（D-07），默认 1
--n-repeats       每试次配置重复次数（D-11），默认 100
--max-steps       最大探索步数，默认 20
--dt-threshold    D_t 停止阈值（当 stop_mode=dt 时），默认 1.5
--stop-mode       停止模式 voi/dt，默认 "voi"
--reward-config   自定义 reward 配置（JSON 字符串或 'default'），默认 'default'
--seed            随机种子（D-11），默认 0
--max-workers     并行 worker 数，默认 1（单线程，VOI agent 为纯确定性无需并行）
```

### 核心流程

1. 加载 joblib 数据：
   ```python
   data = joblib.load(args.joblib_path)
   explore_params = data["explore_params"]
   node_rewards_list = data.get("trials", None)  # 如果包含试次数据
   geom = build_geometry(l=1.0)
   ```
   - 若 joblib 不含 trials 且 reward_config='default'，生成 100 个随机 reward 配置（范围 [1, 6]，seed=42）
   - 若 --reward-config 为 JSON 字符串，解析为 list[dict]

2. 获取 cost sweep 配置：
   ```python
   from model.voi import cost_sweep_configs
   costs = cost_sweep_configs()
   ```

3. 对每个 cost 值执行批量仿真：
   ```python
   for cost in costs:
       results = simulate_voi_batch(
           trial_configs=trial_configs,
           explore_params=explore_params,
           geom=geom,
           model_spec=model_spec,
           cost_per_fixation=cost,
           stop_mode=args.stop_mode,
           dt_threshold=args.dt_threshold,
           max_steps=args.max_steps,
           n_repeats=args.n_repeats,
           seed=args.seed,
           depth=args.depth,
       )
   ```

4. 计算 4 项输出指标（D-08）：
   - avg_steps: 平均探索步数 = mean(len(r["fixation_seq"]) for r in results)
   - path_accuracy: 路径正确率 = proportion of chosen_path matching true best path
   - avg_D_t: 最终 D_t 均值 = mean(r["D_t_seq"][-1] for r in results)
   - residual_max_voi: 剩余最大 VOI = mean(max(r["voi_seq"][-1]) for r in results)

5. 保存输出（D-09）：
   ```python
   output = {
       "costs": costs,
       "depth": args.depth,
       "model_spec": model_spec,
       "results_by_cost": {
           str(cost): {
               "avg_steps": float,
               "path_accuracy": float,
               "avg_D_t": float,
               "residual_max_voi": float,
               "all_results": results,  # 完整仿真结果列表
           }
           for cost, results in zip(costs, all_batch_results)
       },
       "metadata": {
           "n_repeats": args.n_repeats,
           "max_steps": args.max_steps,
           "stop_mode": args.stop_mode,
           "seed": args.seed,
           "source_joblib": str(args.joblib_path),
       },
   }
   joblib.dump(output, output_path)
   ```

6. 输出文件名格式：`cost_sweep_depth{d}_{dataset}_{timestamp}.joblib`

### 代码风格
- 中文注释
- type hints
- `from __future__ import annotations`
- 纯函数（main 函数封装逻辑）
- sys.path.insert(0, str(Path(__file__).resolve().parent)) 确保可找到 model 包
- 使用 tqdm 显示进度（可选，若 tqdm 已安装；未安装则退化为普通循环）
</action>

<acceptance_criteria>
  - `test -f scripts/3.cost_sweep.py` 文件存在
  - `grep -n "argparse" scripts/3.cost_sweep.py` 返回匹配行
  - `grep -n "cost_sweep_configs" scripts/3.cost_sweep.py` 返回匹配行
  - `grep -n "simulate_voi_batch" scripts/3.cost_sweep.py` 返回匹配行
  - `grep -n "avg_steps" scripts/3.cost_sweep.py` 返回匹配行
  - `grep -n "path_accuracy" scripts/3.cost_sweep.py` 返回匹配行
  - `grep -n "depth" scripts/3.cost_sweep.py` 返回匹配行
  - `python scripts/3.cost_sweep.py --help` 无报错，显示参数列表
</acceptance_criteria>

## Task 4: 编写 cost sweep 集成测试

<read_first>
  - tests/test_optimal.py (现有测试结构和 _STANDARD_EXPLORE_PARAMS)
  - model/voi.py (cost_sweep_configs)
  - model/optimal.py (simulate_voi_batch, simulate_voi_trial)
  - model/geometry.py (build_geometry)
</read_first>

<action>
在 `tests/test_voi.py` 中添加 `TestCostSweepConfigs` 测试类：

1. `test_returns_9_values`: cost_sweep_configs() 返回长度 = 9
2. `test_monotone_increasing`: 列表严格单调递增
3. `test_first_is_zero`: 首个值为 0.0
4. `test_last_is_1e6`: 最后一个值为 1e6
5. `test_contains_standard_costs`: 包含 0.1 和 1.0

在 `tests/test_optimal.py` 中添加 `TestCostSweepIntegration` 测试类：

1. `test_sweep_cost_zero_max_steps`: cost=0.0 时探索步数最多（信息耗尽或 max_steps 限制）
2. `test_sweep_cost_huge_min_steps`: cost=1e6 时探索步数 = 0（step 0 即停止）
3. `test_sweep_steps_monotone_decreasing`: 平均探索步数随 cost 单调递减
4. `test_sweep_4_metrics`: 扫描输出包含 avg_steps, path_accuracy, avg_D_t, residual_max_voi 四项指标
5. `test_sweep_depth1_vs_depth2`: depth=1 和 depth=2 各运行一次扫描，输出均可计算
6. `test_sweep_timing`: 9 cost × 10 repeats × 1 config 在 < 30 秒内完成
</action>

<acceptance_criteria>
  - `grep -n "class TestCostSweepConfigs" tests/test_voi.py` 返回匹配行
  - `grep -n "class TestCostSweepIntegration" tests/test_optimal.py` 返回匹配行
  - `python -m unittest tests.test_voi -v` 全部绿色通行
  - `python -m unittest tests.test_optimal -v` 全部绿色通行
</acceptance_criteria>

## Verification

```bash
# 激活环境
conda activate uncertainty

# cost_sweep_configs 验证
python -c "
from model import cost_sweep_configs
c = cost_sweep_configs()
assert len(c) == 9, f'Expected 9 values, got {len(c)}'
assert c == [0.0, 0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 1e6], f'Values mismatch: {c}'
print('cost_sweep_configs OK:', c)
"

# cost sweep 集成验证（小规模）
python -c "
import numpy as np
from model import build_geometry, simulate_voi_batch, cost_sweep_configs, LEGAL_PATHS

geom = build_geometry(l=1.0)
params = {
    'sigma_prior': 3.0, 'sigma_min_init': 0.05, 'alpha_obs_init': 1.0,
    'sigma_min_explore': 0.05, 'alpha_obs_explore': 1.0, 'mu_prior': 3.5,
    'beta_v': 0.5, 'beta_u': -1.0, 'beta_d': 0.1,
    'beta_side': 0.0, 'beta_switch': 0.0,
    'beta_class1': 0.0, 'beta_class2': 0.0, 'beta_class3': 0.0,
}
rewards = np.array([3,1,5,2,6,4,1,3,2,5,4,1,6,2], dtype=np.float64)
trial_configs = [{'node_rewards': rewards}]

# 找到真实最佳路径
best_path_value = -np.inf
best_path = None
for path in LEGAL_PATHS:
    idx = [n - 1 for n in path]
    val = float(rewards[idx].sum())
    if val > best_path_value:
        best_path_value = val
        best_path = path
print(f'Best path: {best_path}, value: {best_path_value}')

costs = cost_sweep_configs()
for cost in costs:
    results = simulate_voi_batch(
        trial_configs, params, geom,
        cost_per_fixation=cost, stop_mode='voi', max_steps=20,
        n_repeats=3, seed=0, depth=1,
    )
    avg_steps = np.mean([len(r['fixation_seq']) for r in results])
    accuracy = np.mean([1 if r['chosen_path'] == best_path else 0 for r in results])
    avg_D_t = np.mean([float(r['D_t_seq'][-1]) for r in results])
    residual = np.mean([float(np.max(r['voi_seq'][-1])) for r in results])
    print(f'cost={cost:>8.3f}  steps={avg_steps:>5.1f}  acc={accuracy:>5.2f}  D_t={avg_D_t:>5.2f}  resid_voi={residual:>8.4f}')

print('Cost sweep integration check passed')
"

# 脚本 --help 验证
python scripts/3.cost_sweep.py --help

# 运行全部测试
python -m unittest tests.test_voi tests.test_optimal -v
```

## must_haves

- cost_sweep_configs() 返回 9 个值：[0.0, 0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 1e6]（D-06）
- scripts/3.cost_sweep.py 完整 CLI 脚本，支持 --depth 1/2（D-07）和 --joblib-path（D-10）
- 输出 4 项指标：avg_steps, path_accuracy, avg_D_t, residual_max_voi（D-08）
- 输出格式 .joblib dict，含 cost × 指标矩阵（D-09）
- cost=0.0 时探索步数最多，cost=1e6 时 0 步（ROADMAP 成功标准）
- 探索步数随 cost 单调递减
