#!/usr/bin/env python
"""Validation-only comparison of geometry-corrected and history-aware models."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import os
from pathlib import Path
import sys
from time import perf_counter

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np
import torch

from scripts.descriptive.bayesian_dynamic_decision.common import (
    build_model, evaluate_model, load_dataset, load_result, make_tensors, save_result,
)
from scripts.descriptive.bayesian_dynamic_decision.fit import train_epoch
from scripts.descriptive.bayesian_dynamic_decision.fit_joint import config_for as joint_config, predictive_score

DATASET = "Xixi_mask_bhv-c0.0625_dedup"
OUTPUT = ROOT / "exploration/bayesian_dynamic_decision_optimization"
SCHEMA = "bayesian-dynamic-decision-history-validation-v1"
VARIANTS = ("baseline", "memory", "leaky", "adaptive")
PLANNERS = ("lookahead1", "lookahead2", "lookahead2_mlp")
MEMORY_VARIANTS = ("posterior", "recurrent", "recurrent_plan", "recurrent_residual", "recurrent_separate")
PRIOR_VARIANTS = ("leaky_prior", "lookahead2_prior", "path_utility_prior", "path_attention") + MEMORY_VARIANTS
CANDIDATES = VARIANTS + PLANNERS + ("leaky_mask", "path_utility") + PRIOR_VARIANTS


def config_for(variant, seed, dataset=DATASET):
    config = joint_config("state", 11, seed)
    config["dataset"] = dataset
    config["task"]["layout"] = "bhv"
    config["model"]["trainable_threshold"] = True
    if variant in MEMORY_VARIANTS:
        config["model"] = dict(kind="posterior_commitment" if variant == "posterior" else "recurrent_commitment",
                               belief=config["model"]["belief"], plan_attention=variant == "recurrent_plan",
                               residual=variant in ("recurrent_residual", "recurrent_separate"),
                               independent_stop=variant == "recurrent_separate")
    elif variant in ("path_utility", "path_utility_prior", "path_attention"):
        config["model"] = dict(kind="path_utility", belief=config["model"]["belief"], attention=variant == "path_attention")
    elif variant in PLANNERS or variant == "lookahead2_prior":
        config["model"] = dict(kind="observation_value", belief=config["model"]["belief"],
                               horizon=1 if variant == "lookahead1" else 2,
                               fixation_mlp=variant in ("lookahead2_mlp", "lookahead2_prior"))
    elif variant != "baseline":
        config["model"].update(kind="history_commitment", leaky=variant in ("leaky", "adaptive", "leaky_mask", "leaky_prior"),
                               adaptive=variant == "adaptive", exclude_repeats=variant in ("leaky_mask", "leaky_prior"))
    return config


def result_path(output, variant, dataset, seed):
    return output / variant / "data" / dataset / f"{dataset}_seed-{seed}.joblib"


def fit(variant, dataset, seed, output, device, smoke=False):
    path = result_path(output, variant, dataset, seed)
    if path.exists() and not smoke:
        saved = load_result(path, SCHEMA)
        return variant, seed, saved["validation_score"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    config = config_for(variant, seed, dataset)
    training = config["training"]
    if smoke:
        training["max_epochs"] = 2
    # Never construct test tensors or inspect test predictions during fitting.
    prepared = load_dataset(dataset, config, trial_limit=32 if smoke else None,
                            subsets_to_load=("train", "validation"))
    if variant in PRIOR_VARIANTS:
        # Only training task rewards initialize the prior; no held-out histogram.
        node_values = prepared["subsets"]["train"]["trials"].node_values.astype(int)
        groups = [0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2]
        prior = []
        for group in range(3):
            counts = np.bincount(node_values[:, np.array(groups) == group].ravel(), minlength=7)[1:]
            probability = (counts + 1.) / (counts.sum() + 6.)
            prior.append(probability.tolist())
        config["model"]["belief"].update(prior=prior, prior_groups=groups, learn_prior=True)
    tensors = make_tensors(prepared, config, device)
    mean_length = float(prepared["subsets"]["train"]["trials"].lengths.mean())
    model = build_model(config, prepared["geometry"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=training["learning_rate"])
    best_score, meaningful = np.inf, np.inf
    stale, best_epoch = 0, 0
    history = []
    started = perf_counter()
    for epoch in range(1, training["max_epochs"] + 1):
        row = {"epoch": epoch, **train_epoch(model, optimizer, tensors["train"], mean_length, training, rng)}
        validation = evaluate_model(model, tensors["validation"], prepared["subsets"]["validation"],
                                    prepared["geometry"], training["batch_size"])
        score = predictive_score(validation, mean_length)
        row["validation_score"] = score
        for key in ("fixation_top1", "terminal_stop_top1", "continue_top1", "choice_top1"):
            row[key] = validation[key]
        history.append(row)
        if score < best_score:
            best_score, best_epoch = score, epoch
            best_state = {key: value.detach().cpu().numpy().copy() for key, value in model.state_dict().items()}
            best_validation = validation
        if not np.isfinite(meaningful) or score < meaningful * (1 - training["relative_improvement"]):
            meaningful, stale = score, 0
        else:
            stale += 1
        if epoch % 25 == 0 or smoke:
            print(f"{variant} seed={seed} epoch={epoch} val={best_score:.5f} elapsed={perf_counter()-started:.0f}s", flush=True)
        if stale >= training["patience"]:
            break
    result = dict(schema_version=SCHEMA, dataset=dataset, model=variant, fit_seed=seed,
                  config=config, split=prepared["split"], state_dict=best_state,
                  data_path=str(prepared["path"].relative_to(ROOT)), train_mean_length=mean_length,
                  history=history, best_epoch=best_epoch, epochs=epoch,
                  validation_score=best_score, validation=best_validation,
                  fit_seconds=perf_counter()-started, device=device,
                  parameter_count=sum(p.numel() for p in model.parameters()))
    if not smoke:
        save_result(path, result)
    return variant, seed, best_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--variants", nargs="+", choices=CANDIDATES, default=VARIANTS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1234])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-workers", type=int, default=3)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.max_workers, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(fit, variant, args.dataset, seed, args.output_dir, args.device, args.smoke_test)
                   for variant in args.variants for seed in args.seeds]
        for future in as_completed(futures):
            print("FINISHED", future.result(), flush=True)


if __name__ == "__main__":
    main()
