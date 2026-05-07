---
wave: 2
depends_on: [PLAN-2.2]
files_modified: [model/__init__.py]
autonomous: true
requirements: [SIM-03]
---

# Plan 2.3: 共享核心验证与 __init__.py 导出

交叉验证 VOI agent 与猴子模型使用完全相同的贝叶斯更新核心，并在 `__init__.py` 中添加导出。

## Tasks

<task id="T2.3.1" title="交叉验证 VOI agent 与猴子模型的 belief 轨迹一致性">
<read_first>
- model/optimal.py（PLAN-2.2 完成后的 simulate_voi_trial）
- model/forward.py（run_trial_forward_raw 和 init_belief）
- model/core.py（bayesian_update）
- tests/test_optimal.py（将在 PLAN-2.4 中编写，此 task 只需确认验证设计）
</read_first>

<actions>
- 交叉验证的设计写在 PLAN-2.4 的 TestSimulateVoiTrial 中，此处只确认实现层面的约束：
- 确认 `model/optimal.py` 中 `bayesian_update` 来自 `from .core import bayesian_update`（不是本地重实现）
- 确认 `init_belief` 来自 `from .forward import init_belief`
- 确认 `get_update_params` 来自 `from .forward import get_update_params`
- 确认 `optimal.py` 中不存在独立的 `obs_noise_sq` 导入或重实现（VOI 计算通过 `voi.py` 间接调用）
</actions>

<acceptance_criteria>
- `grep "from .core import" model/optimal.py` 输出含 `bayesian_update`
- `grep "from .forward import" model/optimal.py` 输出含 `init_belief` 和 `get_update_params`
- `grep -c "def bayesian_update" model/optimal.py` → 0（无重实现）
- `grep -c "def obs_noise_sq" model/optimal.py` → 0（无重实现）
- `grep "from .voi import" model/optimal.py` 输出含 `all_node_voi, voi_argmax`
</acceptance_criteria>
</task>

<task id="T2.3.2" title="更新 __init__.py 添加 optimal 模块导出">
<read_first>
- model/__init__.py（现有导出结构）
- model/optimal.py（PLAN-2.1/2.2 完成后的公开函数列表）
</read_first>

<actions>
- 在 `model/__init__.py` 中添加：
  ```python
  # ── VOI Agent (最优 Agent 策略与仿真) ─────────────────────────────────
  from .optimal import (
      dt_stop_check,
      simulate_voi_batch,
      simulate_voi_trial,
      voi_choose_path,
      voi_path_probs,
      voi_stop_check,
  )
  ```
- 在 `__all__` 列表中追加：`"dt_stop_check"`, `"simulate_voi_batch"`, `"simulate_voi_trial"`, `"voi_choose_path"`, `"voi_path_probs"`, `"voi_stop_check"`
- 保持 `__all__` 列表按字母排序的约定
</actions>

<acceptance_criteria>
- `python -c "from model import voi_stop_check, dt_stop_check, voi_choose_path, voi_path_probs, simulate_voi_trial, simulate_voi_batch"` 成功
- `grep -q "from .optimal import" model/__init__.py`
- `grep -q "voi_stop_check" model/__init__.py`
- `grep -q "simulate_voi_trial" model/__init__.py`
- `python -c "from model import simulate_voi_trial; print(simulate_voi_trial.__module__)"` 输出含 `model.optimal`
</acceptance_criteria>
</task>

## Verification

1. `python -c "from model import voi_stop_check, dt_stop_check, voi_choose_path, voi_path_probs, simulate_voi_trial, simulate_voi_batch"` 成功无报错
2. `optimal.py` 中无 `bayesian_update` 或 `obs_noise_sq` 的重实现，全部通过 `from .core import` 和 `from .voi import` 调用
3. `optimal.py` 中的 `init_belief` 和 `get_update_params` 来自 `forward.py`

## must_haves

1. `optimal.py` 中 `bayesian_update` 调用来自 `from .core import`（非重实现）（SIM-03 核心）
2. `optimal.py` 中 `init_belief` 调用来自 `from .forward import`（共享初始化）
3. `__init__.py` 导出 6 个公开函数：`voi_stop_check, dt_stop_check, voi_choose_path, voi_path_probs, simulate_voi_trial, simulate_voi_batch`
4. 交叉验证设计写入 PLAN-2.4 的测试类中（此 task 确认实现层面无重实现）
