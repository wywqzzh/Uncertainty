# model 包公开 API 聚合模块。
# 本文件将 model/ 下各子模块的核心常量、函数集中导出，形成统一的外部接口。
# 外部使用者只需 `from model import ...` 即可访问全部公共符号，无需关心内部模块拆分。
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
from .core import (
    bayesian_update,
    build_choice_continuous_regressors,
    build_exploration_bias_vector,
    build_exploration_continuous_regressors,
    choice_logits_from_regressors,
    choice_prob,
    compute_path_stats,
    decision_certainty,
    fixation_prob,
    fixation_prob_from_features,
    fixation_scores,
    fixation_scores_from_regressors,
    normalize_choice_continuous,
    normalize_exploration_continuous,
    obs_noise_sq,
    stop_probability,
)

# ── Forward / Trial Replay ──────────────────────────────────────────────
# 前向重放：给定参数和数据，重算每个 trial 的信念轨迹和注视概率序列
from .forward import (
    compute_D_seq,
    finalize_trial_fix_prob_seq,
    get_update_params,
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

# ── VOI (Value of Information) ────────────────────────────────────────────
# VOI 闭式解析解：myopic VOI 计算、后验 σ 辅助、argmax 选择、2-step 前瞻 VOI、成本扫描配置
from .voi import (
    all_node_voi,
    cost_sweep_configs,
    compute_posterior_sigma,
    single_node_voi,
    two_step_voi,
    voi_argmax,
    voi_depth_argmax,
)

# ── Optimal Agent ────────────────────────────────────────────────────────
# 最优 Agent 策略：VOI 停止检查、D_t 停止检查、确定性路径选择、准最优概率、仿真
from .optimal import (
    dt_stop_check,
    simulate_voi_batch,
    simulate_voi_trial,
    voi_choose_path,
    voi_path_probs,
    voi_stop_check,
)

# ── Comparison Analysis ──────────────────────────────────────────────────
# VOI agent 与猴子模型对比分析：隐含成本搜索、偏置分解、轨迹对比、效率差距、路径正确率
from .comparison import (
    build_trial_configs_from_trials,
    compute_efficiency_metrics,
    compute_path_accuracy,
    compute_uncertainty_trajectories,
    extract_fit_params,
    find_best_path,
    find_implicit_cost,
    make_no_bias_explore_params,
    run_bias_decomposition,
)

# ── Validation ────────────────────────────────────────────────────────────
# 猴子模型仿真验证：model_spec 笛卡尔积、破坏性对照、多 seed 仿真、统计检验
from .validation import (
    compute_validation_metrics,
    generate_destructive_controls,
    generate_model_spec_cartesian,
    simulate_monkey_multi_seed,
)

# ── Distribution Comparison ────────────────────────────────────────────────
# 行为分布对比：探索长度 KS/Wasserstein/ECDF、注视概率 χ²/热图、路径选择 χ²/柱状图、BH-FDR、多 seed 稳健性
from .distribution import (
    bh_fdr_correct,
    compare_exploration_length,
    compare_fixation_probability,
    compare_path_choice,
    compute_multi_seed_robustness,
)

# ── Plot Style ────────────────────────────────────────────────────────────
# 论文级可视化风格配置：rcParams、颜色常量、尺寸常量
from .plot_style import (
    ALPHA_BAR,
    ALPHA_FILL,
    COLOR_DATA,
    COLOR_MODEL,
    COLOR_MODEL_LIGHT,
    COLOR_OPTIMAL,
    COLOR_OPTIMAL_LIGHT,
    DOUBLE_COL_WIDTH,
    PAPER_RCPARAMS,
    SINGLE_COL_WIDTH,
    setup_paper_style,
)

# ── Public API ──────────────────────────────────────────────────────────
# __all__ 显式列出所有公共导出符号，便于 IDE 提示和静态检查
__all__ = [
    "CHOICE_BOUNDS",
    "CHOICE_KEYS",
    "DEFAULT_MODEL_SPEC",
    "DEFAULT_PARALLEL_BACKEND",
    "DIST_MATRIX_DIM",
    "EXPLORE_BOUNDS",
    "EXPLORE_BOUNDS_BASE",
    "EXPLORE_FIXED_MU_PRIOR",
    "EXPLORE_FIXED_PARAMS",
    "EXPLORE_KEYS",
    "LEFT_NODE_IDS",
    "LEGAL_PATHS",
    "LOG_EPS",
    "NODE_COUNT",
    "OPTIMIZER_CHOICES",
    "PATH_COUNT",
    "POSITION_CLASS_IDS",
    "RIGHT_NODE_IDS",
    "STOP_BOUNDS",
    "STOP_KEYS",
    "VALID_BIASES",
    "VALID_NORMALIZATION_MODES",
    "VALID_UPDATE_MODES",
    "ZSCORE_EPS",
    "_default_parallel_jobs",
    "all_node_voi",
    "apply_column_scaler",
    "as_fixation_list",
    "as_float64_vector",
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
    "compute_posterior_sigma",
    "cost_sweep_configs",
    "decision_certainty",
    "dt_stop_check",
    "finalize_trial_fix_prob_seq",
    "fit_choice",
    "fit_exploration",
    "fit_stopping",
    "fit_subject",
    "fit_subject_from_saved",
    "fixation_prob",
    "fixation_prob_from_features",
    "fixation_scores",
    "fixation_scores_from_regressors",
    "get_default_explore_params",
    "get_explore_keys",
    "get_update_params",
    "init_belief",
    "load_belief_trajs",
    "model_spec_suffix",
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
    "normalize_model_spec",
    "normalize_path",
    "obs_noise_sq",
    "prepare_choice_data",
    "prepare_exploration_data",
    "prepare_stopping_data",
    "run_trial_forward_raw",
    "run_trials_forward",
    "safe_log",
    "save_belief_trajs",
    "sigmoid",
    "simulate_batch",
    "simulate_trial",
    "simulate_voi_batch",
    "simulate_voi_trial",
    "single_node_voi",
    "softmax",
    "stop_probability",
    "two_step_voi",
    "validate_fixation_node",
    "voi_argmax",
    "voi_choose_path",
    "voi_depth_argmax",
    "voi_path_probs",
    "voi_stop_check",
    "zscore_matrix_columns",
    "zscore_vector",
    # Comparison analysis
    "build_trial_configs_from_trials",
    "compute_efficiency_metrics",
    "compute_path_accuracy",
    "compute_uncertainty_trajectories",
    "extract_fit_params",
    "find_best_path",
    "find_implicit_cost",
    "make_no_bias_explore_params",
    "run_bias_decomposition",
    # Validation
    "compute_validation_metrics",
    "generate_destructive_controls",
    "generate_model_spec_cartesian",
    "simulate_monkey_multi_seed",
    # Distribution comparison
    "bh_fdr_correct",
    "compare_exploration_length",
    "compare_fixation_probability",
    "compare_path_choice",
    "compute_multi_seed_robustness",
    # Plot style
    "ALPHA_BAR",
    "ALPHA_FILL",
    "COLOR_DATA",
    "COLOR_MODEL",
    "COLOR_MODEL_LIGHT",
    "COLOR_OPTIMAL",
    "COLOR_OPTIMAL_LIGHT",
    "DOUBLE_COL_WIDTH",
    "PAPER_RCPARAMS",
    "SINGLE_COL_WIDTH",
    "setup_paper_style",
]
