# -*- coding: utf-8 -*-
# constants.py — 全局编译时常量定义
#
# 本模块定义整个模型库中固定不变的常量，包括：
#   - 任务几何维度（节点数、路径数、距离矩阵维度）
#   - 固定模型参数（μ_prior = 3.5）
#   - 模型族默认配置（DEFAULT_MODEL_SPEC）
#   - 数值稳定性保护常量
#   - 参数拟合边界（bounds）
#   - 优化器选项与并行执行默认值
#
# 所有常量均不可在运行时修改；本模块不导入其他 model 子模块以避免循环依赖。

from __future__ import annotations

# ── 任务几何常量 ──────────────────────────────────────────────────────
# 从 task.md 定义：14 个任务节点组成的树状结构，外加中央白点 O。
# 8 条合法路径在 src/uncertainty/model/geometry.py 中定义，此处仅做计数校验。

NODE_COUNT = 14          # 任务节点数量 (1..14)
PATH_COUNT = 8           # 合法 3 节点路径数量
DIST_MATRIX_DIM = 15     # 距离矩阵维度 = 14 个任务节点 + 中央 O (索引 0)

# ── 固定模型参数 ──────────────────────────────────────────────────────
# μ_prior = 3.5 是六种图形奖励 (1,2,3,4,5,6) 的算术平均。
# 该值固定，不作为拟合参数。

EXPLORE_FIXED_MU_PRIOR = 3.5                  # 初始化阶段的先验均值
EXPLORE_FIXED_PARAMS = {"mu_prior": EXPLORE_FIXED_MU_PRIOR}  # dict 形式，方便合并

# ── 模型族默认配置 ────────────────────────────────────────────────────
# model_spec dict 控制以下四个维度的模型变体：
#   update_mode     → 初始化/探索参数分离程度
#   normalization   → 连续特征的归一化方式
#   enabled_biases  → 探索打分中激活的离散偏置项
#   sigma_prior_mode → σ_prior 是否作为自由参数（learn vs fixed）

DEFAULT_MODEL_SPEC = {
    "update_mode": "separate",          # 默认：初始化和探索参数完全独立
    "normalization": "stepwise_zscore", # 默认：每步在 14 节点内独立 z-score
    "enabled_biases": ("side", "switch", "class"),  # 默认：全部偏置激活
    "sigma_prior_mode": "learn",        # 默认：σ_prior 作为待拟合参数
    "sigma_prior_value": 10.0,          # fixed 模式下的 σ_prior 取值
}

# 各维度的合法取值集合
VALID_UPDATE_MODES = {"single", "init_sigma", "separate"}
#   single      → 初始化和探索共用一套 σ_min + α_obs（2 参数）
#   init_sigma  → σ_min 分开、α_obs 共享（3 参数）
#   separate    → 两套完全独立的 (σ_min, α_obs)（4 参数）

VALID_NORMALIZATION_MODES = {"raw", "global_scaling", "stepwise_zscore"}
#   raw              → 不归一化，直接用原始特征值
#   global_scaling   → 用全局 mean/std 缩放（两趟前向）
#   stepwise_zscore  → 每决策步在候选集合内独立 z-score

VALID_BIASES = {"side", "switch", "class"}
#   side   → 左侧节点偏好 β_side
#   switch → 左右侧切换偏好 β_switch
#   class  → 四类空间位置偏好 β_class1/2/3

VALID_SIGMA_PRIOR_MODES = {"learn", "fixed"}
#   learn → σ_prior 作为待拟合参数进入优化器
#   fixed → σ_prior 固定为 sigma_prior_value

VALID_OBSERVATION_MODES = {"expected", "sampled_mean"}
#   expected     → 使用当前 descriptive pipeline 的 obs = r 回放
#   sampled_mean → 每次更新采样 observation_samples 次 noisy observation 并取均值

# ── 数值稳定性常量 ────────────────────────────────────────────────────
# 在数值敏感操作（softmax、log、exp、z-score）中使用的裁剪/保护阈值。

EPS = 1e-12           # 通用 epsilon，用于零保护
LOG_EPS = 1e-300       # safe_log 的输入下限，防止 log(0)
EXP_CLIP = 700.0        # exp 输入的上限，防止溢出
ZSCORE_EPS = 1e-12      # z-score 的零标准差阈值：若 std ≤ 此值则返回全 0

# ── 参数拟合边界 ──────────────────────────────────────────────────────
# bounds 格式为 (lower, upper)，遵循 scipy.optimize 规范。
# EXPLORE_BOUNDS_BASE 是探索参数的完整边界字典；实际使用的键由
# exploration_param_keys(model_spec) 动态过滤，从而适配不同 model_spec。

EXPLORE_BOUNDS_BASE = {
    "sigma_prior": (0.2, 60.0),           # 先验标准差，> 0
    "sigma_min": (0.005, 10.0),           # single 模式的共用最小观测噪声
    "alpha_obs": (0.005, 10.0),           # single 模式的共用距离增长速率
    "sigma_min_init": (0.005, 3.0),      # 初始化阶段最小观测噪声
    "sigma_min_explore": (0.005, 10.0),   # 探索阶段最小观测噪声
    "alpha_obs_init": (0.005, 10.0),      # 初始化阶段距离增长速率
    "alpha_obs_explore": (0.00001, 10.0), # 探索阶段距离增长速率（下限更宽松）
    "beta_v": (0.0, 20.0),                # 相对 value 权重，≥ 0
    "beta_u": (-100.0, 100.0),            # 相对 uncertainty 权重，可为负
    "beta_d": (0.0, 3.0),                 # 相对距离成本，≥ 0
    "beta_side": (-3.0, 3.0),             # 左侧偏好
    "beta_switch": (-3.0, 3.0),           # 左右侧切换偏好
    "beta_class1": (-6.0, 6.0),           # 空间位置 class 1 偏好
    "beta_class2": (-6.0, 6.0),           # 空间位置 class 2 偏好
    "beta_class3": (-6.0, 6.0),           # 空间位置 class 3 偏好
}

# 停止参数边界
STOP_BOUNDS = {
    "theta_stop": (-8.0, 15.0),   # 停止阈值：D_t 超过此值时停止概率 > 0.5
    "beta_s": (0.01, 30.0),       # sigmoid 陡峭度，> 0
}

# 选择参数边界
CHOICE_BOUNDS = {
    "beta_choice_v": (0.0, 20.0),      # 路径 value 权重，≥ 0
    "beta_choice_u": (-100.0, 100.0),  # 路径 uncertainty 权重，可为负
}

# ── 优化器选项 ────────────────────────────────────────────────────────
# 当前支持的优化策略。lbfgsb 和 de 基于 scipy.optimize；cmaes 需要可选依赖 cma。

OPTIMIZER_CHOICES = ("lbfgsb", "de", "de_lbfgsb", "cmaes")
#   lbfgsb      → L-BFGS-B（拟牛顿法），支持多重启
#   de          → 差分演化（全局搜索），忽略多重启
#   de_lbfgsb   → 先 DE 全局搜索，再用 L-BFGS-B 局部 polish
#   cmaes       → CMA-ES 演化策略（需 pip install cma）

# ── 并行执行 ──────────────────────────────────────────────────────────
DEFAULT_PARALLEL_BACKEND = "loky"  # joblib 默认并行后端（跨进程）
