"""Candidate definitions; experimental IDs stay outside model code."""

from copy import deepcopy
from pathlib import Path

from scripts.descriptive.bayesian_dynamic_decision.common import default_config


DATASET = "Xixi_mask_bhv-c0.0625_dedup"
OUTPUT_DIR = Path(__file__).resolve().parents[4] / "exploration" / "bayesian_dynamic_decision_readout_search"

FIXATION = {
    "E0": {"kind": "linear"},
    "E1": {"kind": "mlp", "hidden_size": 8},
    "E2": {"kind": "mlp", "hidden_size": 16},
    "E3": {"kind": "mlp", "hidden_size": 32},
    "E4": {"kind": "mlp", "hidden_size": 16, "activation": "silu"},
    "E5": {"kind": "residual", "hidden_size": 16},
    "E6": {"kind": "separate_position", "hidden_size": 16},
    "E7": {"kind": "position_interaction", "rank": 4},
    "E8": {"kind": "quadratic"},
}
CHOICE = {
    "C0": {"kind": "linear", "bias": False},
    "C1": {"kind": "linear", "bias": True},
    "C2": {"kind": "mlp", "hidden_size": 8, "bias": False},
    "C3": {"kind": "mlp", "hidden_size": 16, "bias": False},
    "C4": {"kind": "mlp", "hidden_size": 32, "bias": False},
    "C5": {"kind": "mlp", "hidden_size": 16, "activation": "silu", "bias": False},
    "C6": {"kind": "residual", "hidden_size": 16, "bias": False},
    "C7": {"kind": "quadratic", "bias": False},
    "C8": {"kind": "separate_value_uncertainty", "hidden_size": 16, "bias": False},
    "C9": {"kind": "uncertainty_gate", "hidden_size": 16, "bias": False},
}


def make_config(fixation, choice, dataset=DATASET):
    config = default_config("linear", "node_linear")
    config["dataset"] = dataset
    config["experiment"] = {"fixation": fixation, "choice": choice}
    config["model"]["decision_readouts"] = {
        "fixation": deepcopy(FIXATION[fixation]),
        "choice": deepcopy(CHOICE[choice]),
    }
    return config


def screening_pairs():
    return [(name, "C0") for name in FIXATION] + [("E0", name) for name in CHOICE if name != "C0"]


def result_path(root, pair, seed=1234, dataset=DATASET):
    return Path(root) / "candidates" / "_".join(pair) / "data" / dataset / f"{dataset}_seed-{seed}.joblib"
