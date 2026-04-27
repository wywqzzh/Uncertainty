from __future__ import annotations

# ── Task geometry constants ──────────────────────────────────────────
# Derived from task.md: 14 task nodes on a tree structure with center O.
# Legal paths are defined in model/geometry.py and validated here.
NODE_COUNT = 14          # Number of task nodes (1..14)
PATH_COUNT = 8           # Number of legal 3-node paths
DIST_MATRIX_DIM = 15     # 14 task nodes + center O (index 0)

# ── Fixed model parameters ───────────────────────────────────────────
EXPLORE_FIXED_MU_PRIOR = 3.5
EXPLORE_FIXED_PARAMS = {"mu_prior": EXPLORE_FIXED_MU_PRIOR}

# ── Model spec defaults ──────────────────────────────────────────────
DEFAULT_MODEL_SPEC = {
    "update_mode": "separate",
    "normalization": "stepwise_zscore",
    "enabled_biases": ("side", "switch", "class"),
    "sigma_prior_mode": "learn",
    "sigma_prior_value": 10.0,
}
VALID_UPDATE_MODES = {"single", "init_sigma", "separate"}
VALID_NORMALIZATION_MODES = {"raw", "global_scaling", "stepwise_zscore"}
VALID_BIASES = {"side", "switch", "class"}
VALID_SIGMA_PRIOR_MODES = {"learn", "fixed"}

# ── Numerical stability constants ────────────────────────────────────
EPS = 1e-12
LOG_EPS = 1e-300
EXP_CLIP = 700.0
ZSCORE_EPS = 1e-12

# ── Parameter bounds ─────────────────────────────────────────────────
EXPLORE_BOUNDS_BASE = {
    "sigma_prior": (0.2, 60.0),
    "sigma_min": (0.005, 10.0),
    "alpha_obs": (0.005, 10.0),
    "sigma_min_init": (0.005, 10.0),
    "sigma_min_explore": (0.005, 10.0),
    "alpha_obs_init": (0.005, 10.0),
    "alpha_obs_explore": (0.00001, 10.0),
    "beta_v": (0.0, 20.0),
    "beta_u": (-100.0, 100.0),
    "beta_d": (0.0, 3.0),
    "beta_side": (-3.0, 3.0),
    "beta_switch": (-3.0, 3.0),
    "beta_class1": (-6.0, 6.0),
    "beta_class2": (-6.0, 6.0),
    "beta_class3": (-6.0, 6.0),
}

STOP_BOUNDS = {
    "theta_stop": (-8.0, 15.0),
    "beta_s": (0.01, 30.0),
}

CHOICE_BOUNDS = {
    "beta_choice_v": (0.0, 20.0),
    "beta_choice_u": (-100.0, 100.0),
}

# ── Optimizer ────────────────────────────────────────────────────────
OPTIMIZER_CHOICES = ("lbfgsb", "de", "de_lbfgsb", "cmaes")

# ── Parallel execution ───────────────────────────────────────────────
DEFAULT_PARALLEL_BACKEND = "loky"
