# CONVENTIONS.md — 代码规范与风格模式

## 1. 代码风格总则

### 过程式纯函数
- **禁止使用类**（除 Numba 内核中的 `dataclass` / `namedtuple` 例外）。
- 所有函数为纯函数：`输入参数 + 几何/常量 → 输出数组`，无隐藏状态、无副作用。
- 随机性通过 `seed` / `rng` 参数显式暴露，不允许隐式全局随机状态。
- 模块间依赖为单向无环：`constants → geometry → core → forward → batch → fit → simulate`。

### 类型标注
- 所有 `model/` 和 `scripts/` 函数签名必须加完整类型标注（参数 + 返回类型）。
- 使用 Python 3.10 语法：`dict | None`、`list[str]`、`tuple[int, int, int]` 等，而非 `Optional[Dict]`。
- 每个文件首行 `from __future__ import annotations`，启用延迟标注求值（全仓库统一使用）。
- `np.ndarray` 标注不附 shape 信息（如 `np.ndarray` 而非 `np.ndarray[Any, np.dtype[np.float64]]`），shape 信息放在 docstring 中。

### 中文注释
- 文件头注释为中文，说明模块职责。
- 行内注释解释"为什么"而非"是什么"。
- docstring 使用中文（参数/返回/异常说明），但英文术语保留原文（如 Bayes、softmax、z-score）。
- `batch.py` 有英文模块级 docstring + 中文模块概述，两种语言并存。

## 2. 命名规范

### 函数
- `snake_case`，动词开头：`build_geometry`、`compute_path_stats`、`normalize_model_spec`。
- 私有函数以下划线前缀：`_pack`、`_unpack`、`_jittered_start`、`_normalization_code`、`_limited_env`。
- Numba 内核函数以 `_numba_kernel` 后缀：`_negll_exploration_batch_numba_kernel`。
- Numba 辅助函数以 `_numba` 后缀：`_sigmoid_numba`、`_compute_mean_std_1d_numba`。
- Wrapper 函数以 `_wrapper` 后缀：`negll_exploration_trial_wrapper`、`negll_choice_trial_wrapper`。
- 从参数字典键列表到优化器向量的转换用 `_pack`/`_unpack`。

### 文件
- `model/`：语义化单名 `constants.py`、`geometry.py`、`core.py`、`forward.py`、`batch.py`、`fit.py`、`simulate.py`、`utils.py`、`__init__.py`。
- `scripts/`：编号前缀 + 点号分隔 `1.preprocess_data.py`、`2.fit_subject_stages.py`、`3.1.plot_model_summary.py`。
- `scripts/` 公共代码提取到 `_common.py`（下划线前缀表示内部使用）。
- 测试文件 `tests/test_<module_or_script>.py`，与被测对象对应。

### 变量
- 局部变量 `snake_case`：`mu_array`、`sigma_sq_new`、`fix_prob_seq`。
- 语义化缩写被广泛接受：`mu`、`sigma`、`prob`、`negll`、`dist`、`geom`、`spec`、`traj`。
- 布尔标志用 `is_`/`use_` 前缀：`use_side`、`is_left`（在函数参数中）。
- NumPy 数组可在 annotation 中标注 array，但变量命名不附 dtype 后缀。

### 常量
- `UPPER_SNAKE_CASE`，定义在 `constants.py`：`NODE_COUNT`、`PATH_COUNT`、`LOG_EPS`、`EXP_CLIP`。
- 模块内部常量用 `_UPPER` 前缀：`_NORM_RAW`、`_NORM_STEPWISE_ZSCORE`、`_EXPLORATION_PARAM_ORDER`。
- 几何常量定义在 `geometry.py`：`LEGAL_PATHS`、`LEFT_NODE_IDS`、`RIGHT_NODE_IDS`、`POSITION_CLASS_IDS`。
- `fit.py` 中从常量生成的 `EXPLORE_KEYS`、`STOP_KEYS`、`CHOICE_KEYS` 也是模块级大写常量。

## 3. 函数签名模式

### docstring 格式
- Google 风格中文 docstring，结构为：
  ```
  一句话功能描述。

  公式:     （如有数学公式）
      ...

  参数:
      param1: 类型 — 说明
      ...

  返回:
      type — 说明

  异常:
      ValueError — 条件说明
  ```
- 数值保护、稳定性措施在 docstring 中单独说明。
- 简单函数可用单行 docstring。
- `_default_parallel_jobs` 等工具函数使用英文单行 docstring（存在中英混用）。

### 输入校验
- 函数入口处校验：shape、范围、有限性。
- 使用 `as_float64_vector()` 保证 shape 和 dtype。
- 使用 `as_fixation_list()` 校验节点 ID 范围。
- 使用 `validate_fixation_node()` 校验 0-14 范围。
- 非法输入抛出 `ValueError`，附带清晰错误消息（含期望值和实际值）。
- `normalize_model_spec()` 合并默认值 + 校验各维度合法性 + 规范化输出。

### 参数传递
- 几何信息通过 `geom` dict 传递（`build_geometry()` 的返回值），而非逐个传数组。
- `model_spec` 参数几乎在每个核心函数签名中存在，类型为 `dict | None = None`。
- 调用时若省略 `model_spec`，等效于使用 `DEFAULT_MODEL_SPEC`（`normalize_model_spec(None)` 返回默认值副本）。
- `model_spec` 中 `None` 隐式使用默认值的约定可能导致不直观行为——CLAUDE.md 建议显式传递 `DEFAULT_MODEL_SPEC`。

## 4. 错误处理与数值稳定性

### 安全函数（`utils.py` 提供）
| 函数 | 用途 | 保护机制 |
|------|------|----------|
| `safe_log(x)` | 防止 `log(0)` | 输入裁剪到 `LOG_EPS=1e-300` |
| `softmax(x)` | 数值稳定 softmax | 减去 `max` + `EXP_CLIP=700` 上限 + 分母合法性检查 |
| `sigmoid(x)` | 数值稳定 sigmoid | x≥0/x<0 分支避免 `exp(大正数)` |
| `zscore_vector(x)` | 稳定 z-score | `std ≤ ZSCORE_EPS=1e-12` 时返回全零 |
| `zscore_matrix_columns(x)` | 列级 z-score | 同上 + 零方差列输出 0 |

### 直接裁剪（不通过 safe 函数）
- `obs_noise_sq()` 内：`np.clip(alpha_obs * d_sq, a_max=EXP_CLIP)` + `np.clip(noise_sq, 1e-16, None)`。
- `bayesian_update()` 内：`np.clip(sigma_sq, 1e-16, None)` 防除零。
- Numba 内核（`batch.py`）直接用 `math.log(max(x, 1e-300))` 代替 `safe_log`，因 Numba 不支持调用 Python 的 `safe_log`。

### 异常策略
- 校验错误一律 `raise ValueError(msg)`，msg 包含期望值和实际值。
- `softmax` 分母非法时抛 `FloatingPointError`。
- 不静默捕获异常——校验失败必须显式报告。
- Numba 不可用时静默回退（`except ImportError: NUMBA_AVAILABLE = False`），不抛异常。

### 规范声明 vs 实际行为
- CLAUDE.md 要求"不要对模型输出直接调用 `np.log` 或 `np.exp` 而不加保护"，但 `batch.py` Numba 内核中直接使用 `math.log` 和 `math.exp`，原因是 Numba JIT 无法调用 Python 层的 `safe_log`——这是一个合理性偏离，内核已自行裁剪输入。

## 5. Import 约定

### 模块内部 import
- `from __future__ import annotations` 置首行（全仓库统一）。
- 标准库 → 第三方库 → 本包，三段式排序。
- `model/` 内部使用相对导入 `from .constants import ...`。
- `constants.py` 不导入其他 `model` 子模块，避免循环依赖。

### 测试 import
- 通过 `from model import ...` 或 `from model.core import ...` 导入公共 API。
- 脚本测试通过 `importlib.util.spec_from_file_location()` 动态加载脚本（因脚本无 `if __name__` 保护且不在包内）。
- 加载脚本后赋值模块级变量（如 `fit_script = importlib.util.module_from_spec(SPEC)`），测试通过该变量访问函数。

### scripts/ import
- 公共代码从 `_common.py` 导入：`from _common import THREAD_LIMIT_ENV, parse_biases, ...`。
- 需要先加 `sys.path`：`import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))`。

## 6. 文件组织模式

### 目录结构
```
model/          # 核心数学（纯函数）
  constants.py  # 编译时常量，不依赖其他 model 子模块
  geometry.py   # 几何常量 + build_geometry(l)
  utils.py      # 数值稳定性 + 输入校验 + model_spec 管理
  core.py       # 贝叶斯更新 + 注视/选择/停止概率
  forward.py    # 前向重放（trial replay）
  batch.py      # Numba NLL 内核 + 批量并行
  fit.py        # 三阶段拟合入口
  simulate.py   # 生成式仿真
  __init__.py   # 公共 API 聚合
scripts/        # 入口脚本（CLI + 绘图）
  _common.py    # 脚本层公共工具
  1.*.py        # 数据预处理/仿真数据生成
  2.*.py        # 拟合入口
  3.*.py        # 绘图/分析输出
tests/          # 单元测试
data/           # 数据文件（只读）
```

### 依赖方向
```
constants.py → geometry.py → core.py → forward.py → batch.py → fit.py → simulate.py
                  ↘            ↘          ↘
                   utils.py      utils.py   utils.py
```
所有模块最终依赖 `constants.py` 和 `utils.py`；`__init__.py` 仅做聚合导出。

### model_spec 传递模式
- `model_spec` 从脚本入口贯穿到底层内核：`scripts → fit → batch → core/forward`。
- 进入函数后首先调用 `normalize_model_spec(model_spec)` 规范化。
- Numba 内核不接受 dict，用整数编码替代字符串（`_NORM_RAW=0`、`_NORM_STEPWISE_ZSCORE=1`、`_NORM_GLOBAL_SCALING=2`）。

## 7. 常量与魔法数字

### 统一来源
- 所有数值常量定义在 `constants.py`：`NODE_COUNT=14`、`PATH_COUNT=8`、`EPS`、`LOG_EPS`、`EXP_CLIP`、`ZSCORE_EPS`。
- 参数边界全在 `EXPLORE_BOUNDS_BASE`、`STOP_BOUNDS`、`CHOICE_BOUNDS`。
- 不允许硬编码数组维度——使用常量引用。

### 已知的"魔法数字"
- `1e-16`：`obs_noise_sq` 和 `bayesian_update` 中的方差下界，直接硬编码而非引用常量。与 `EPS=1e-12` 不同，这是为了高斯更新精度而故意设计的更小阈值。
- `1e-300` / `700` / `1e-12`：对应 `LOG_EPS` / `EXP_CLIP` / `ZSCORE_EPS`，通过常量引用。
- 数字优先级标记 `P0` / `P1`：`test_core_math.py` 中用的测试优先级标记，非代码常量。

### 编译时校验
- `geometry.py` 在模块加载时校验 `len(LEGAL_PATHS) == PATH_COUNT`，若不一致抛 `ValueError`。

## 8. 不一致与偏离

### 中英混用
- `batch.py` 顶层 docstring 为英文（含 model_spec 使用示例），后续有中文模块概述——两种语言并存。
- `_default_parallel_jobs()` 的 docstring 为英文单行，与项目中文 docstring 规范不一致。
- `fit.py` 中部分注释为英文（如 `# Return the number of available CPU cores, minimum 1.`）。

### docstring 风格不一致
- 部分函数 docstring 格式严格（含"参数"/"返回"/"异常"小节），部分只有单行描述或缺失 docstring。
- `simulate_trial()` 的 docstring 仅有一行，与其复杂逻辑不相称。

### model_spec None 隐式默认
- 许多函数签名 `model_spec: dict | None = None`，`None` 隐式使用全默认值——CLAUDE.md 建议显式传 `DEFAULT_MODEL_SPEC`，但实际代码中大量使用 `None`，两种风格并存。

### 脚本测试模式
- 脚本通过 `importlib.util.spec_from_file_location()` 动态加载，因为脚本不在包内且有副作用式顶层代码——这是合理的适应性设计但绕过了标准 Python 导入机制。

### parse_biases 重复实现
- `scripts/_common.py` 中有 `parse_biases()` 函数，`model/utils.py` 中 `normalize_model_spec()` 内也有偏置解析逻辑。两者行为略有不同（`_common` 版不校验合法性，由 `model_spec` 校验）。

### test_plot_t0_belief_quality.py 已废弃
- 文件仅 5 行，声明对应脚本已不存在——残留的过期占位符。
