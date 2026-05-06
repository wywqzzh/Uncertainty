# STACK.md — 技术栈文档

## 语言与运行时

| 组件 | 版本 | 备注 |
|------|------|------|
| Python | 3.10.20 | `environment.yaml` 中锁定 `python=3.10`；conda 环境名 `uncertainty` |
| MATLAB | 未固定版本 | 仅用于数据预处理前置步骤（`.mat` → `.csv` 转换），非运行时依赖 |
| Bash | 系统 shell | 用于 conda 环境激活和脚本调度 |

## 核心依赖（运行时必需）

| 库 | 版本 | 用途 |
|----|------|------|
| numpy | 1.26.4 | 全模块核心数组计算；`float64` 为标准 dtype |
| scipy | 1.14.1 | `scipy.optimize.minimize`（L-BFGS-B）、`scipy.optimize.differential_evolution`（DE）、`scipy.spatial.distance_matrix`（几何） |
| numba | 0.60.0 | `@njit(cache=True)` JIT 编译 NLL 内核；包含三个阶段（exploration/stopping/choice）的批量 Numba 内核函数 |
| llvmlite | 0.43.0 | Numba 底层 LLVM 绑定，随 numba 安装 |
| joblib | 1.4.2 | 批量 NLL 的分块并行（`Parallel`+`delayed`）；belib 格式序列化（`.joblib` 文件存取） |
| pandas | 2.2.2 | 数据预处理的 DataFrame 处理（CSV 读取、列清洗、JSON 解析） |

## 可视化依赖

| 库 | 版本 | 用途 |
|----|------|------|
| matplotlib | 3.9.2 | 所有出图脚本（`scripts/3.*.py`）；使用 `matplotlib-inline` 后端 |
| matplotlib-inline | 0.1.6 | Jupyter 兼容的 inline 后端 |
| pillow | 10.4.0 | Matplotlib 图像导出的底层图像编解码 |

## 可选依赖

| 库 | 安装方式 | 用途 |
|----|----------|------|
| cma | `pip install cma` | CMA-ES 优化器（`optimizer="cmaes"` 时惰性导入；未安装时回退报错） |

## 构建/包管理工具

| 工具 | 版本 | 用途 |
|------|------|------|
| conda | — | 环境管理；`environment.yaml` 定义基础环境 |
| pip | 26.0.1 | 核心依赖和可选依赖的安装渠道（大部分包为 pypi_0 源） |
| setuptools | 82.0.1 | 随 conda 安装，未使用自定义 setup.py 或 pyproject.toml |

### 环境定义文件

- **`environment.yaml`**：conda 环境配置，仅声明 `python=3.10` + `pip`，其余依赖通过 pip 安装
- **无 `requirements.txt`**：项目未使用 pip requirements 文件
- **无 `pyproject.toml` / `setup.py` / `setup.cfg`**：项目未打包，纯脚本驱动

### 环境激活

```bash
conda activate uncertainty
```

## 并行/高性能计算配置

| 组件 | 配置 | 备注 |
|------|------|------|
| Numba JIT | `@njit(cache=True)` | 编译缓存到 `__pycache__/`；首次运行有编译开销 |
| joblib 后端 | `loky`（默认） | 跨进程并行；`DEFAULT_PARALLEL_BACKEND="loky"` 定义于 `constants.py` |
| 线程限制 | `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `NUMBA_NUM_THREADS=1` | 子进程环境中设置，防止底层线程竞争；定义于 `scripts/_common.py` |
| n_jobs | 默认 `os.cpu_count()`；子进程内强制 `n_jobs=1` | 避免嵌套并行导致线程爆炸 |

## 数值稳定性常量

| 常量 | 值 | 定义位置 | 用途 |
|------|----|----------|------|
| EPS | 1e-12 | `constants.py` | 通用零保护 |
| LOG_EPS | 1e-300 | `constants.py` | `safe_log` 的输入下限 |
| EXP_CLIP | 700.0 | `constants.py` | `exp` 输入上限裁剪 |
| ZSCORE_EPS | 1e-12 | `constants.py` | z-score 零标准差阈值 |
| NODE_COUNT | 14 | `constants.py` | 任务节点数 |
| PATH_COUNT | 8 | `constants.py` | 合法路径数 |
| DIST_MATRIX_DIM | 15 | `constants.py` | 距离矩阵维度（14 节点 + 中央 O） |

## 测试框架

| 工具 | 用途 |
|------|------|
| `unittest`（标准库） | 全部测试用例使用 `python -m unittest discover` 运行 |
| 无 pytest | 项目未使用 pytest |

测试文件位于 `tests/test_*.py`，共 17 个测试模块，覆盖核心数学、批量 NLL、拟合流程、预处理、仿真、绘图等。

## 代码风格与架构约束

- **过程式纯函数**：不使用类（`dataclass` 仅用于脚本层任务描述），无隐式状态，无副作用
- **Python 3.10 类型标注**：所有函数签名必须有参数和返回类型标注
- **导入规范**：`from __future__ import annotations` 作为各模块首行
- **无打包**：项目通过 `sys.path.insert` 将项目根目录加入路径，直接运行 scripts/ 下的脚本
