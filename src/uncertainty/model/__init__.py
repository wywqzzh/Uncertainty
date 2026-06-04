# uncertainty.model 包公开 API 聚合模块。
# 本文件将 src/uncertainty/model/ 下各子模块的核心常量、函数集中导出，形成统一的外部接口。
# 外部使用者只需 `from uncertainty.model import ...` 即可访问全部公共符号，无需关心内部模块拆分。
#
# 模块导出按功能分组如下：
#   Constants     — 全局常量与默认值（节点数、路径数、边界、数值稳定参数等）
#   Geometry      — 图表几何与合法路径定义
#   Utilities     — 数值稳定性工具、输入校验、模型规格归一化
#   Core Math     — 贝叶斯更新、注视概率、选择概率、停止概率等核心数学函数
#   Forward       — 前向重放：给定参数和观测数据，重算信念轨迹
#   Batch NLL     — 批量负对数似然计算（各阶段）
#   Fitting       — 拟合入口与辅助函数
#   Simulation    — 生成式仿真：从已拟合参数合成 trial
#
# 注意：本文件仅做聚合导出，不包含任何实现逻辑。

# ── Constants ──────────────────────────────────────────────────────────
# 全局常量：节点数、路径数、参数边界、默认模型规格、数值稳定参数等
from .constants import (
    CHOICE_BOUNDS,
    DEFAULT_MODEL_SPEC,
    DEFAULT_PARALLEL_BACKEND,
    DIST_MATRIX_DIM,
    EXPLORE_BOUNDS_BASE,
    EXPLORE_FIXED_MU_PRIOR,
    EXPLORE_FIXED_PARAMS,
    LOG_EPS,
    NODE_COUNT,
    OPTIMIZER_CHOICES,
    PATH_COUNT,
    STOP_BOUNDS,
    VALID_BIASES,
    VALID_NORMALIZATION_MODES,
    VALID_UPDATE_MODES,
    ZSCORE_EPS,
)

# ── Geometry ───────────────────────────────────────────────────────────
# 图表几何：中心点到各节点的距离矩阵、合法路径列表、左右侧标记、位置类别索引
from .geometry import (
    LEGAL_PATHS,
    LEFT_NODE_IDS,
    RIGHT_NODE_IDS,
    POSITION_CLASS_IDS,
    build_geometry,
)

# ── Utilities ───────────────────────────────────────────────────────────
# 数值稳定性工具：log/softmax/sigmoid 的安全版本、z-score、输入校验、模型规格归一化
from .utils import (
    apply_column_scaler,
    as_fixation_list,
    as_float64_vector,
    bias_flags_from_spec,
    model_spec_suffix,
    node_to_external,
    node_to_internal,
    normalize_model_spec,
    normalize_path,
    safe_log,
    sigmoid,
    softmax,
    validate_fixation_node,
    zscore_matrix_columns,
    zscore_vector,
)

# ── Core Math ───────────────────────────────────────────────────────────
# 核心数学函数：贝叶斯更新、注视概率与得分、选择概率、停止概率、路径统计
from .belief import (
    bayesian_update,
    compute_path_stats,
)
from .descriptive import (
    build_choice_continuous_regressors,
    build_exploration_bias_vector,
    build_exploration_continuous_regressors,
    choice_logits_from_regressors,
    choice_prob,
    decision_certainty,
    fixation_prob,
    fixation_prob_from_features,
    fixation_scores,
    fixation_scores_from_regressors,
    normalize_choice_continuous,
    normalize_exploration_continuous,
    stop_probability,
)
from .observation import obs_noise_sq

# ── Forward / Trial Replay ──────────────────────────────────────────────
# 前向重放：给定参数和数据，重算每个 trial 的信念轨迹和注视概率序列
from .forward import (
    compute_D_seq,
    finalize_trial_fix_prob_seq,
    init_belief,
    load_belief_trajs,
    run_trial_forward_raw,
    run_trials_forward,
    save_belief_trajs,
)

# ── Batch NLL ──────────────────────────────────────────────────────────
# 批量负对数似然：为 exploration / stopping / choice 三阶段分别计算 trial 级和 batch 级 NLL
from .batch import (
    negll_choice_batch,
    negll_choice_batch_numba,
    negll_choice_trial_wrapper as negll_choice,
    negll_exploration_batch,
    negll_exploration_batch_numba,
    negll_exploration_trial_wrapper as negll_exploration,
    negll_stopping_batch,
    negll_stopping_batch_numba,
    negll_stopping_trial_wrapper as negll_stopping,
    prepare_choice_data,
    prepare_exploration_data,
    prepare_stopping_data,
)

# ── Fitting ────────────────────────────────────────────────────────────
# 拟合入口：分阶段拟合（exploration → stopping → choice）或一键拟合整个 subject
from .fit import (
    CHOICE_KEYS,
    EXPLORE_BOUNDS,
    EXPLORE_KEYS,
    STOP_KEYS,
    _default_parallel_jobs,
    compute_belief_trajectories,
    fit_choice,
    fit_exploration,
    fit_stopping,
    fit_subject,
    fit_subject_from_saved,
    get_default_explore_params,
    get_explore_keys,
)

# ── Simulation ──────────────────────────────────────────────────────────
# 生成式仿真：从已拟合的三阶段模型参数合成 trial（单次 / 批量）
from .simulate import simulate_batch, simulate_trial

# ── Planning ────────────────────────────────────────────────────────────
# 最优主动注视 agent：在 belief-state POMDP 中计算 stop/fixate 动作价值
from .planning import (
    DEFAULT_AGENT_PARAMS,
    DEFAULT_PLANNING_CONFIG,
    action_values,
    normalize_agent_params,
    normalize_planning_config,
    optimal_action,
    planning_config_suffix,
    planning_update,
    predictive_observation_samples,
    run_optimal_batch,
    run_optimal_trial,
    sample_environment_observation,
    sampled_mean_environment_observation,
    stop_value,
    terminal_utility,
)

# ── Optimal-Agent Fitting ───────────────────────────────────────────────
# 用猴子注视序列拟合最优 agent 的观测核、成本和 softmax policy 参数
from .optimal_fit import (
    FIXED_PROB_BEST_TERMINAL_SCALE,
    OPTIMAL_FIT_BOUNDS,
    OPTIMAL_FIT_LOSS_MODES,
    UTILITY_MODE_CODES,
    default_optimal_fit_params,
    fit_optimal_policy,
    negll_optimal_actions_batch,
    negll_optimal_actions_numba,
    optimal_fit_bounds,
    optimal_fit_param_keys,
    prepare_optimal_fit_data,
    replay_optimal_fit_beliefs,
    save_optimal_fit_payload,
)

# ── Public API ──────────────────────────────────────────────────────────
# __all__ 显式列出所有公共导出符号，便于 IDE 提示和静态检查
__all__ = [
    "CHOICE_BOUNDS",
    "CHOICE_KEYS",
    "DEFAULT_MODEL_SPEC",
    "DEFAULT_AGENT_PARAMS",
    "DEFAULT_PARALLEL_BACKEND",
    "DEFAULT_PLANNING_CONFIG",
    "DIST_MATRIX_DIM",
    "EXPLORE_BOUNDS",
    "EXPLORE_BOUNDS_BASE",
    "EXPLORE_FIXED_MU_PRIOR",
    "EXPLORE_FIXED_PARAMS",
    "EXPLORE_KEYS",
    "FIXED_PROB_BEST_TERMINAL_SCALE",
    "LEGAL_PATHS",
    "LEFT_NODE_IDS",
    "LOG_EPS",
    "NODE_COUNT",
    "OPTIMAL_FIT_BOUNDS",
    "OPTIMAL_FIT_LOSS_MODES",
    "OPTIMIZER_CHOICES",
    "PATH_COUNT",
    "POSITION_CLASS_IDS",
    "RIGHT_NODE_IDS",
    "STOP_BOUNDS",
    "STOP_KEYS",
    "VALID_BIASES",
    "VALID_NORMALIZATION_MODES",
    "VALID_UPDATE_MODES",
    "UTILITY_MODE_CODES",
    "ZSCORE_EPS",
    "_default_parallel_jobs",
    "apply_column_scaler",
    "as_fixation_list",
    "as_float64_vector",
    "action_values",
    "bayesian_update",
    "bias_flags_from_spec",
    "build_choice_continuous_regressors",
    "build_exploration_bias_vector",
    "build_exploration_continuous_regressors",
    "build_geometry",
    "choice_logits_from_regressors",
    "choice_prob",
    "compute_D_seq",
    "compute_belief_trajectories",
    "compute_path_stats",
    "decision_certainty",
    "default_optimal_fit_params",
    "finalize_trial_fix_prob_seq",
    "fit_choice",
    "fit_exploration",
    "fit_optimal_policy",
    "fit_stopping",
    "fit_subject",
    "fit_subject_from_saved",
    "fixation_prob",
    "fixation_prob_from_features",
    "fixation_scores",
    "fixation_scores_from_regressors",
    "get_default_explore_params",
    "get_explore_keys",
    "init_belief",
    "load_belief_trajs",
    "model_spec_suffix",
    "negll_optimal_actions_batch",
    "negll_optimal_actions_numba",
    "negll_choice",
    "negll_choice_batch",
    "negll_choice_batch_numba",
    "negll_exploration",
    "negll_exploration_batch",
    "negll_exploration_batch_numba",
    "negll_stopping",
    "negll_stopping_batch",
    "negll_stopping_batch_numba",
    "node_to_external",
    "node_to_internal",
    "normalize_choice_continuous",
    "normalize_exploration_continuous",
    "normalize_agent_params",
    "normalize_model_spec",
    "normalize_planning_config",
    "normalize_path",
    "obs_noise_sq",
    "optimal_action",
    "optimal_fit_bounds",
    "optimal_fit_param_keys",
    "planning_config_suffix",
    "planning_update",
    "predictive_observation_samples",
    "prepare_choice_data",
    "prepare_exploration_data",
    "prepare_optimal_fit_data",
    "prepare_stopping_data",
    "replay_optimal_fit_beliefs",
    "run_trial_forward_raw",
    "run_trials_forward",
    "run_optimal_batch",
    "run_optimal_trial",
    "safe_log",
    "sample_environment_observation",
    "sampled_mean_environment_observation",
    "save_belief_trajs",
    "save_optimal_fit_payload",
    "sigmoid",
    "simulate_batch",
    "simulate_trial",
    "softmax",
    "stop_probability",
    "stop_value",
    "terminal_utility",
    "validate_fixation_node",
    "zscore_matrix_columns",
    "zscore_vector",
]
