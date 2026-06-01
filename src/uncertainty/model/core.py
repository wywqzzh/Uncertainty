# -*- coding: utf-8 -*-
"""旧 ``model.core`` 公共入口的兼容层。

重构后，核心计算已经按职责拆到三个模块：

- ``observation.py``：观测噪声与 update 参数选择；
- ``belief.py``：节点 belief 更新与路径 belief 聚合；
- ``descriptive.py``：exploration / stopping / choice 的描述性策略计算。

本文件不再承载新的数值实现，只做 re-export。这样旧代码中的
``from uncertainty.model.core import ...`` 仍然可用，同时新的代码可以直接依赖更清晰的
模块边界。保持这个薄兼容层有助于让重构不改变外部 import 语义。
"""

from __future__ import annotations

from .belief import bayesian_update, compute_path_stats
from .descriptive import (
    _class_bias_vector,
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


__all__ = [
    "_class_bias_vector",
    "bayesian_update",
    "build_choice_continuous_regressors",
    "build_exploration_bias_vector",
    "build_exploration_continuous_regressors",
    "choice_logits_from_regressors",
    "choice_prob",
    "compute_path_stats",
    "decision_certainty",
    "fixation_prob",
    "fixation_prob_from_features",
    "fixation_scores",
    "fixation_scores_from_regressors",
    "normalize_choice_continuous",
    "normalize_exploration_continuous",
    "obs_noise_sq",
    "stop_probability",
]
