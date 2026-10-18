"""Parameter accounting and nominal information-criterion diagnostics.

Saved checkpoints minimize a weighted, regularized objective with validation
early stopping. These values are NOT classical MLE AIC/BIC or Bayes factors.
"""

from collections import defaultdict
import math

import numpy as np

from scripts.descriptive.bayesian_dynamic_decision.common import build_model
from uncertainty.task import make_geometry


COMPONENTS = ("fixation", "stop", "choice")
PARAMETER_KEYS = ("belief_parameters", "fixation_parameters", "stop_network_parameters",
                  "stop_time_parameters", "choice_parameters")
IC_KEYS = ("aic_checkpoint_nominal", "bic_checkpoint_nominal")
LIKELIHOOD_KEYS = [f"{part}_joint_nll_per_trial" for part in ("train", "validation", "test")]
FIELDS = [
    "candidate", "seed", "seed_group", "max_epochs", "epochs", "best_epoch", "train_trials",
    "train_fixation_events", "k_nominal", *PARAMETER_KEYS,
    "validation_selection_score", "pareto_validation_within_seed",
    *[f"train_{part}_nll" for part in COMPONENTS], "train_joint_nll", "train_joint_loglik",
    *LIKELIHOOD_KEYS, "aic_penalty", "bic_penalty", *IC_KEYS,
    *[f"delta_{key}_vs_baseline" for key in IC_KEYS],
    *[f"delta_{key}_within_seed" for key in IC_KEYS],
]


def joint_nll(metrics):
    """Raw conditional sequence NLL: fixation + full stopping time + choice."""
    return sum(float(metrics[f"{part}_nll"]) for part in COMPONENTS)


def parameter_counts(model):
    """Count every trained scalar, excluding fixed belief/task buffers."""
    counts = dict.fromkeys(PARAMETER_KEYS, 0)
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("belief."):
            key = "belief_parameters"
        elif name.startswith("fixation_head."):
            key = "fixation_parameters"
        elif name == "stop_baseline":
            key = "stop_time_parameters"
        elif name.startswith(("stop_encoder.", "stop_head.")):
            key = "stop_network_parameters"
        elif name.startswith("choice_head."):
            key = "choice_parameters"
        else:
            raise ValueError(f"Unaccounted search parameter: {name}")
        counts[key] += parameter.numel()
    return {"k_nominal": sum(counts.values()), **counts}


def checkpoint_criteria(metrics, k):
    n = int(metrics["trial_count"])
    nll = joint_nll(metrics)
    return {
        "train_trials": n, "train_joint_nll": nll, "train_joint_loglik": -nll,
        "aic_penalty": 2. * k, "bic_penalty": k * math.log(n),
        "aic_checkpoint_nominal": 2. * nll + 2. * k,
        "bic_checkpoint_nominal": 2. * nll + k * math.log(n),
    }


def comparison_rows(saved, discovery_seed, fresh_seeds):
    """Read saved metrics only; no test evaluation or change to model selection."""
    rows = []
    reference_trials = None
    for (pair, seed), result in sorted(saved.items()):
        metrics = result["train"]
        trial_ids = np.asarray(metrics["trial_ids"])
        if reference_trials is None:
            reference_trials = trial_ids
        if not np.array_equal(trial_ids, reference_trials):
            raise ValueError("Information criteria require identical training trials.")
        config = result["config"]
        model = build_model(config, make_geometry(**config["task"]))
        counts = parameter_counts(model)
        if counts["k_nominal"] != result["parameter_count"]:
            raise ValueError(f"Parameter count differs for {pair}, seed {seed}.")
        group = "discovery" if seed == discovery_seed else "fresh" if seed in fresh_seeds else "other"
        row = dict(candidate="_".join(pair), seed=seed, seed_group=group,
                   max_epochs=config["training"]["max_epochs"], epochs=result["epochs"],
                   best_epoch=result["best_epoch"], **counts,
                   validation_selection_score=result["validation"]["selection_score"],
                   train_fixation_events=metrics["fixation_prediction_count"],
                   **{f"train_{part}_nll": metrics[f"{part}_nll"] for part in COMPONENTS},
                   **checkpoint_criteria(metrics, counts["k_nominal"]))
        for subset in ("train", "validation", "test"):
            part = result.get(subset)
            row[f"{subset}_joint_nll_per_trial"] = joint_nll(part) / part["trial_count"] if part else ""
        rows.append(row)
    # Each seed and training budget is a separate comparison, never extra data.
    groups = defaultdict(list)
    for row in rows:
        groups[row["seed"], row["max_epochs"]].append(row)
    for group in groups.values():
        baseline = next((row for row in group if row["candidate"] == "E0_C0"), None)
        for row in group:
            row["pareto_validation_within_seed"] = not any(
                other["k_nominal"] <= row["k_nominal"]
                and other["validation_selection_score"] <= row["validation_selection_score"]
                and (other["k_nominal"] < row["k_nominal"]
                     or other["validation_selection_score"] < row["validation_selection_score"])
                for other in group)
        for metric in IC_KEYS:
            minimum = min(row[metric] for row in group)
            for row in group:
                row[f"delta_{metric}_within_seed"] = row[metric] - minimum
                row[f"delta_{metric}_vs_baseline"] = row[metric] - baseline[metric] if baseline else ""
    return rows


def aggregate_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["candidate"], row["seed_group"], row["max_epochs"]].append(row)
    result = []
    for (candidate, group, budget), selected in sorted(groups.items()):
        row = dict(candidate=candidate, seed_group=group, max_epochs=budget,
                   n_seeds=len(selected), k_nominal=selected[0]["k_nominal"])
        for metric in (*IC_KEYS, *LIKELIHOOD_KEYS):
            values = [item[metric] for item in selected if item[metric] != ""]
            row[f"{metric}_mean"] = float(np.mean(values)) if values else ""
            row[f"{metric}_seed_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else ""
        result.append(row)
    return result
