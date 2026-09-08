#!/usr/bin/env python
"""Read-only hierarchical kernel benchmarks and optional three-trial smoke fits."""

from __future__ import annotations

import argparse
from copy import deepcopy
import os
from pathlib import Path
import resource
import sys
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[variable] = "1"

import joblib
import numpy as np
from numba import njit
import yaml

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "src"))

from uncertainty.task import make_geometry, prepare_trials
from uncertainty.categorical_hierarchical import (
    HierarchicalData, prepare_data, parse_model_config, parse_fit_config, decode_parameters,
    score_model, fit_exploration,
)
from uncertainty.categorical_hierarchical.generative import (
    _fill_state_features, _fill_policy_probabilities, _prepare_structure, _pack_params,
)
from uncertainty.categorical_hierarchical.fitting import _prepare_objective


@njit(cache=True)
def _state_benchmark(beliefs, structure, shared):
    paths, prefixes, prefix_index, _, _ = structure
    pairs, distributions = np.empty((4, 11)), np.empty((8, 16))
    features, entropies, means = np.empty((8, 2)), np.empty(14), np.empty(14)
    pair = np.empty(11)
    checksum = 0.0
    for belief in beliefs:
        if shared:
            _fill_state_features(belief, paths, prefixes, prefix_index, pairs,
                                 distributions, features, entropies, means)
        else:
            for node in range(14):
                means[node], entropies[node] = 0.0, 0.0
                for value in range(6):
                    probability = belief[node, value]
                    means[node] += (value + 1) * probability
                    if probability > 0:
                        entropies[node] -= probability * np.log(probability) / np.log(6)
            for p in range(8):
                pair[:] = 0
                for a in range(6):
                    for b in range(6):
                        pair[a + b] += belief[paths[p, 0], a] * belief[paths[p, 1], b]
                distributions[p] = 0
                for a in range(11):
                    for b in range(6):
                        distributions[p, a + b] += pair[a] * belief[paths[p, 2], b]
                features[p, 0], features[p, 1] = 0.0, 0.0
                for value in range(16):
                    probability = distributions[p, value]
                    features[p, 0] += (value + 3) * probability
                    if probability > 0:
                        features[p, 1] -= probability * np.log(probability) / np.log(16)
        checksum += features.sum() + entropies.sum() + means.sum()
    return checksum


@njit(cache=True)
def _decision_benchmark(beliefs, structure, params):
    paths, prefixes, prefix_index, path_bias, node_bias = structure
    pairs, distributions = np.empty((4, 11)), np.empty((8, 16))
    features, entropy, means = np.empty((8, 2)), np.empty(14), np.empty(14)
    path_log, conditional_log, node_log = np.empty(8), np.empty((8, 3)), np.empty(14)
    checksum = 0.0
    for belief in beliefs:
        _fill_state_features(belief, paths, prefixes, prefix_index, pairs, distributions, features, entropy, means)
        _fill_policy_probabilities(features, entropy, 3, paths, path_bias, node_bias,
                                   params, path_log, conditional_log, node_log)
        checksum += node_log[0]
    return checksum


def timed(function, repeats):
    function()
    durations = []
    for _ in range(repeats):
        start = perf_counter()
        function()
        durations.append(perf_counter() - start)
    return np.median(durations)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Xixi_mask_8_mask-20_width-0.050_dedup")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--smoke-test", action="store_true", help="Run two short fits on at most three trials; never save results")
    args = parser.parse_args(argv)
    mapping = yaml.safe_load((root / "scripts/descriptive/categorical_hierarchical.yaml").read_text())
    model, geometry = parse_model_config(mapping["model"]), make_geometry(mapping["task"]["scale"])
    fit = parse_fit_config(mapping["fit"], model)
    vector = np.array([.2 if p.name.startswith("beta_") else
                       {"q_near": .82, "a_far": .12, "gamma": 2.3}[p.name] for p in fit.free_parameters])
    params = decode_parameters(vector, model, fit)
    frame = joblib.load(root / "data/processed" / f"{args.dataset}.joblib")
    frame = frame.loc[frame.choice_valid]
    trials = [{"trial_id": int(row.trial_uid), "node_values": row.node_values,
               "fixation_seq": row.fixation_seq, "chosen_path": row.chosen_path,
               "optimal_path": row.optimal_path} for row in frame.itertuples(index=False)]
    data = prepare_data(prepare_trials(trials, geometry), model)
    structure = _prepare_structure(geometry)
    beliefs = np.random.default_rng(25).dirichlet(np.ones(6), size=(256, 14))
    start = perf_counter()
    initial_score = score_model(data, geometry, model, params, include_ranking=True)
    print(f"first_full_call_including_JIT_or_cache_load_s={perf_counter() - start:.6f}", flush=True)
    reference = _state_benchmark(beliefs, structure, False)
    np.testing.assert_allclose(reference, _state_benchmark(beliefs, structure, True), atol=1e-9)
    simple = timed(lambda: _state_benchmark(beliefs, structure, False), args.repeats) / len(beliefs)
    shared = timed(lambda: _state_benchmark(beliefs, structure, True), args.repeats) / len(beliefs)
    decision = timed(lambda: _decision_benchmark(beliefs, structure, _pack_params(model, params)), args.repeats) / len(beliefs)
    print(f"state_simple_us={simple * 1e6:.3f} state_shared_us={shared * 1e6:.3f} speedup={simple / shared:.3f}")
    print(f"state_plus_hierarchical_policy_us={decision * 1e6:.3f}")
    for count in dict.fromkeys((100, 1000, data.trial_count)):
        subset = HierarchicalData(data.value_indices[:count], data.fixations[:count], data.lengths[:count], data.trial_ids[:count])
        replay = timed(lambda: score_model(subset, geometry, model, params, include_ranking=True), args.repeats)
        evaluate, stats = _prepare_objective(subset, geometry, model, fit)
        cached = timed(lambda: evaluate(vector), args.repeats)
        gradient = timed(lambda: evaluate(vector, True, policy_only=True), args.repeats)
        replay_score = score_model(subset, geometry, model, params, include_ranking=True)
        expected = replay_score.exploration_nll + replay_score.ranking_loss + replay_score.prediction_count * .01 * params.gamma
        np.testing.assert_allclose(evaluate(vector), expected, atol=1e-8, rtol=0)
        print(f"trials={subset.trial_count} predictions={subset.lengths.sum()} replay_s={replay:.6f} "
              f"cached_policy_s={cached:.6f} cached_policy_gradient_s={gradient:.6f} "
              f"reuse_speedup={replay / cached:.3f} replays={stats['belief_replays']}", flush=True)
    print(f"full_NLL={initial_score.exploration_nll:.12f}")
    if args.smoke_test:
        indices = np.flatnonzero(data.lengths > 0)[:3]
        small = HierarchicalData(data.value_indices[indices], data.fixations[indices], data.lengths[indices], data.trial_ids[indices])
        for optimizer in ("de_lbfgsb", "profile_de_lbfgsb"):
            settings = deepcopy(mapping["fit"])
            settings["optimizer"] = optimizer
            settings["optimizer_options"].update(population_size=1, de_maxiter=0, lbfgsb_maxiter=2)
            result = fit_exploration(small, geometry, model, parse_fit_config(settings, model))
            print(f"smoke={optimizer} trials={small.trial_count} predictions={result.score.prediction_count} "
                  f"free={len(result.free_parameter_names)} nll={result.score.exploration_nll:.8f} "
                  f"objective={result.objective_value:.8f} seconds={result.seconds:.6f} "
                  f"converged={result.success} saved=False", flush=True)
    print(f"peak_process_RSS_MiB={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.1f}")


if __name__ == "__main__":
    main()
