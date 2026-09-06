#!/usr/bin/env python
"""Canonical model registry for predict-single exploration experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from scripts.descriptive.core import fit_multiseed as multiseed
from scripts.descriptive.predict_single import result_structure


POLICY_LABELS = {
    "dir": "Direct",
    "lav": "Lookahead value",
    "lac": "Lookahead confidence",
}
DATASET_LABELS = {
    "Xixi5": "Xixi 5",
    "Xixi15": "Xixi 15",
    "Yaya20": "Yaya 20",
    "Yaya_mask_3": "Yaya mask 3",
    "Xixi_mask_8": "Xixi mask 8",
}
GROUP_LABELS = {
    "dir_no-forget_free-u": "Direct",
    "dir_forget_free-u": "Direct + forgetting",
    "dir_forget_fixed-u": "Direct + forgetting, fixed beta_u",
    "lav_no-forget_no-u": "Lookahead value",
    "lav_forget_no-u": "Lookahead value + forgetting",
    "lac_no-forget_no-u": "Lookahead confidence",
    "lac_forget_no-u": "Lookahead confidence + forgetting",
}
BIAS_LABELS = {
    "none": "none",
    "d-sd-sw-cl-tr": "d sd sw cl tr",
    "d-sw-cl-tr": "d sw cl tr",
    "d-sd-cl-tr": "d sd cl tr",
    "d-cl-tr": "d cl tr",
    "sd-sw-cl-tr": "sd sw cl tr",
    "d-sd-sw-tr": "d sd sw tr",
    "d-sd-sw-cl": "d sd sw cl",
}
GROUP_COLORS = {
    "dir_no-forget_free-u": "#315E7D",
    "dir_forget_free-u": "#C58A1A",
    "dir_forget_fixed-u": "#8A6818",
    "lav_no-forget_no-u": "#3F8C95",
    "lav_forget_no-u": "#A35D5D",
    "lac_no-forget_no-u": "#6C7EBF",
    "lac_forget_no-u": "#7D68A6",
}
MODEL_COLORS = (
    "#607D8B",
    "#315E7D",
    "#C58A1A",
    "#4E8A71",
    "#3F8C95",
    "#A35D5D",
    "#7D68A6",
    "#B06F3C",
)


@dataclass(frozen=True)
class ModelConfig:
    """One registered predict-single exploration model."""

    name: str
    policy: str
    forgetting: bool
    u_mode: str
    enabled_biases: tuple[str, ...]
    fixed_gamma_obs: float | None = 1.0
    sigma_max_cap: float = 200.0
    bound_preset: str = "wide_noise_single_bias4"
    optimizer: str = "de_lbfgsb"

    @property
    def key(self) -> str:
        return self.name

    @property
    def group_id(self) -> str:
        return self.name.rsplit("_", 1)[0]

    @property
    def bias_id(self) -> str:
        return self.name.rsplit("_", 1)[1]

    @property
    def label(self) -> str:
        return f"{GROUP_LABELS[self.group_id]} | {BIAS_LABELS[self.bias_id]}"

    @property
    def data_dir(self) -> Path:
        return result_structure.model_data_dir(self.name)

    @property
    def figs_dir(self) -> Path:
        return result_structure.model_figs_dir(self.name)

    def model_spec(
        self,
        *,
        fixed_beta_u: float | None = None,
        fixed_gamma_obs: float | None = None,
        sigma_max_cap: float | None = None,
    ) -> dict:
        """Return a current descriptive model_spec for this registered model."""
        if self.policy == "dir":
            exploration_policy = "direct"
            lookahead_objective = "sigma_confidence"
        elif self.policy == "lav":
            exploration_policy = "lookahead_focal"
            lookahead_objective = "expected_reward"
        elif self.policy == "lac":
            exploration_policy = "lookahead_focal"
            lookahead_objective = "sigma_confidence"
        else:
            raise ValueError(f"Unknown policy token in model {self.name}: {self.policy}.")

        if self.u_mode == "fixed-u" and fixed_beta_u is None:
            raise ValueError(
                f"Model {self.name} requires fixed beta_u; pass --fixed-beta-u explicitly."
            )
        if self.u_mode != "fixed-u" and fixed_beta_u is not None:
            raise ValueError(
                f"Model {self.name} does not use fixed beta_u; remove --fixed-beta-u."
            )

        gamma = self.fixed_gamma_obs if fixed_gamma_obs is None else fixed_gamma_obs
        cap = self.sigma_max_cap if sigma_max_cap is None else sigma_max_cap
        return multiseed.experiment_model_spec(
            forgetting=self.forgetting,
            fixed_beta_u=fixed_beta_u,
            exploration_policy=exploration_policy,
            lookahead_objective=lookahead_objective,
            enabled_biases=self.enabled_biases,
            fixed_gamma_obs=gamma,
            sigma_max_cap=cap,
        )


def enabled_biases_from_token(token: str) -> tuple[str, ...]:
    """Parse a short bias token such as d-sw-cl-tr into canonical bias names."""
    text = str(token).strip()
    if text == "none":
        return ()
    pieces = tuple(part for part in text.split("-") if part)
    names = tuple(result_structure.BIAS_TOKEN_TO_NAME[piece] for piece in pieces)
    expected = tuple(
        bias
        for bias in result_structure.BIAS_ORDER
        if result_structure.BIAS_NAME_TO_TOKEN[bias] in pieces
    )
    if names != expected or len(set(names)) != len(names):
        raise ValueError(f"Invalid bias token order: {token!r}.")
    return names


def _config(policy: str, forgetting: bool, u_mode: str, bias_token: str) -> ModelConfig:
    biases = enabled_biases_from_token(bias_token)
    name = result_structure.model_name(
        policy=policy,
        forgetting=forgetting,
        u_mode=u_mode,
        enabled_biases=biases,
    )
    return ModelConfig(
        name=name,
        policy=policy,
        forgetting=forgetting,
        u_mode=u_mode,
        enabled_biases=biases,
    )


DIRECT_BIASES = (
    "none",
    "d-sd-sw-cl-tr",
    "d-sw-cl-tr",
    "d-sd-cl-tr",
    "d-cl-tr",
    "d-sd-sw-tr",
    "d-sd-sw-cl",
    "sd-sw-cl-tr",
)
REDUCED_BIASES = ("d-sw-cl-tr", "d-sd-cl-tr", "d-cl-tr")
MODEL_CONFIGS = (
    *(_config("dir", False, "free-u", bias) for bias in DIRECT_BIASES),
    *(_config("dir", True, "free-u", bias) for bias in REDUCED_BIASES),
    _config("dir", True, "fixed-u", "d-sd-sw-cl-tr"),
    *(_config("dir", True, "fixed-u", bias) for bias in REDUCED_BIASES),
    *(_config("lav", False, "no-u", bias) for bias in REDUCED_BIASES),
    *(_config("lav", True, "no-u", bias) for bias in REDUCED_BIASES),
    *(_config("lac", False, "no-u", bias) for bias in REDUCED_BIASES),
    *(_config("lac", True, "no-u", bias) for bias in REDUCED_BIASES),
)
CONFIG_BY_NAME = {config.name: config for config in MODEL_CONFIGS}
if len(CONFIG_BY_NAME) != len(MODEL_CONFIGS):
    raise RuntimeError("Predict-single model registry contains duplicate names.")


def model_configs(value: str = "all") -> tuple[ModelConfig, ...]:
    """Return registered configs by comma-separated model name or 'all'."""
    text = str(value).strip()
    if text.lower() == "all":
        return MODEL_CONFIGS
    names = tuple(part.strip() for part in text.split(",") if part.strip())
    invalid = [name for name in names if name not in CONFIG_BY_NAME]
    if not names or invalid or len(set(names)) != len(names):
        raise ValueError(f"Invalid or repeated model names: {invalid}.")
    return tuple(CONFIG_BY_NAME[name] for name in names)


def group_ids() -> tuple[str, ...]:
    """Return registered group ids in display order."""
    ids: list[str] = []
    for config in MODEL_CONFIGS:
        if config.group_id not in ids:
            ids.append(config.group_id)
    return tuple(ids)


def group_configs(value: str = "all") -> dict[str, tuple[ModelConfig, ...]]:
    """Return configs grouped by group id."""
    requested = group_ids() if str(value).strip().lower() == "all" else tuple(
        part.strip() for part in str(value).split(",") if part.strip()
    )
    invalid = [group for group in requested if group not in group_ids()]
    if invalid or len(set(requested)) != len(requested):
        raise ValueError(f"Invalid or repeated group ids: {invalid}.")
    return {
        group: tuple(config for config in MODEL_CONFIGS if config.group_id == group)
        for group in requested
    }


def model_entries() -> tuple[ModelConfig, ...]:
    """Compatibility name for plotting code."""
    return MODEL_CONFIGS
