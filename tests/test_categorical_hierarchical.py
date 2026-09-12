"""Independent mathematical references and small fits for the hierarchical model."""

from copy import deepcopy
from dataclasses import replace
from itertools import product
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import softmax, logsumexp
import yaml

from uncertainty.task import make_geometry, prepare_trials
from uncertainty.categorical_hierarchical import (
    HierarchicalConfig, HierarchicalData, HierarchicalParams,
    prepare_data, observation_matrix, enumerated_update, path_statistics,
    policy_probabilities, score_model, run_model, simulate_model,
    parse_model_config, parse_fit_config, parameter_names, decode_parameters,
    exploration_objective, fit_exploration,
    generate_lbfgsb_starts,
)
from uncertainty.categorical_hierarchical import fitting
from uncertainty.categorical_hierarchical.generative import (
    _prepare_structure, _pack_params, _replay_trials, _cached_policy_loss_gradient,
    _fill_policy_probabilities, _loss_terms,
)
from uncertainty.categorical_hierarchical.fitting import (
    _prepare_objective, _prepare_profile_objective, _optimizer_options,
)


def example():
    root = Path(__file__).resolve().parents[1]
    source = yaml.safe_load(
        (root / "scripts/descriptive/categorical_entropy_static_normalized.yaml").read_text()
    )
    mapping = {
        "task": source["task"],
        "model": {key: source["model"][key] for key in ("value_levels", "prior", "confusion_matrix")},
        "fit": {"optimizer": "de_lbfgsb", "seed": 1234,
                "regularization": {"gamma_lambda": .01, "rank_lambda": 1.},
                "optimizer_options": dict(population_init="latinhypercube", population_size=15,
                                          de_maxiter=1000, lbfgsb_maxiter=1000, policy_starts=5),
                "parameters": {key: source["fit"]["parameters"][key] for key in ("q_near", "a_far", "gamma")}},
    }
    mapping["model"].update(normalize_features=False,
                            path_biases=["side", "branch", "leaf", "same_side", "same_branch", "same_path"],
                            node_biases=["distance", "class", "tree", "descendant", "ancestor", "same_level"])
    for name in ("beta_path_value", "beta_path_entropy", "beta_node_entropy"):
        mapping["fit"]["parameters"][name] = {"bounds": [-100., 100.]}
    for suffix in ("side", "branch", "leaf", "same_side", "same_branch", "same_path"):
        mapping["fit"]["parameters"]["beta_path_" + suffix] = {"bounds": [-10., 10.]}
    for suffix in ("class1", "class2", "class3", "tree", "descendant", "ancestor", "same_level"):
        mapping["fit"]["parameters"]["beta_node_" + suffix] = {"bounds": [-10., 10.]}
    mapping["fit"]["parameters"]["beta_node_distance"] = {"bounds": [0., 20.]}
    config = parse_model_config(mapping["model"])
    geometry = make_geometry(1.0)
    rng = np.random.default_rng(21)
    sequences = ([3, 7, 8, 1], [2, 5], [], [14])
    trials = [{"node_values": rng.integers(1, 7, size=14), "fixation_seq": sequence,
               "chosen_path": geometry.paths[0], "optimal_path": geometry.paths[-1],
               "trial_id": 100 + i} for i, sequence in enumerate(sequences)]
    batch = prepare_trials(trials, geometry)
    data = prepare_data(batch, config)
    params = HierarchicalParams(
        0.82, 0.12, 2.3, 0.7, 1.1, 1.3,
        beta_path_side=0.11, beta_path_branch=-0.21, beta_path_leaf=0.17,
        beta_path_same_side=0.3, beta_path_same_branch=-0.2, beta_path_same_path=0.4,
        beta_node_distance=0.15, beta_node_class=(0.12, -0.4, 0.21), beta_node_tree=-0.17,
        beta_node_descendant=0.8, beta_node_ancestor=-0.3, beta_node_same_level=0.5,
    )
    return mapping, config, geometry, batch, data, params


def parameter_values(params):
    values = vars(params).copy()
    classes = values.pop("beta_node_class")
    if classes is not None:
        values.update((f"beta_node_class{k + 1}", v) for k, v in enumerate(classes))
    return {name: value for name, value in values.items() if value is not None}


def policy_reference(belief, current, geometry, params):
    """Small NumPy implementation, not the production feature builder or softmax."""
    means = belief @ np.arange(1, 7)
    node_entropy = -np.sum(np.where(belief > 0, belief * np.log(np.maximum(belief, 1e-300)), 0), axis=1) / np.log(6)
    path_logits = []
    roots = {j: row[0] for row in geometry.paths for j in row}
    branches = {j: row[1] for row in geometry.paths for j in row[1:]}
    leaves = set(geometry.paths[:, 2])
    for path in geometry.paths:
        a, b, c = path
        distribution = np.convolve(np.convolve(belief[a - 1], belief[b - 1]), belief[c - 1])
        entropy = -sum(p * np.log(p) for p in distribution if p > 0) / np.log(16)
        static = (geometry.side[a] - .5,
                  .5 if geometry.coordinates[b, 1] > geometry.coordinates[a, 1] else -.5,
                  .5 if geometry.coordinates[c, 1] > geometry.coordinates[b, 1] else -.5)
        relative = (roots.get(current) == a, branches.get(current) == b, current == c and current in leaves)
        coeffs = (params.beta_path_side, params.beta_path_branch, params.beta_path_leaf,
                  params.beta_path_same_side, params.beta_path_same_branch, params.beta_path_same_path)
        path_logits.append(params.beta_path_value * sum(means[path - 1]) + params.beta_path_entropy * entropy
                           + sum((coefficient or 0) * x for coefficient, x in zip(coeffs, static + relative)))
    node_logits = params.beta_node_entropy * node_entropy
    node_logits -= (params.beta_node_distance or 0) * geometry.distances[current, 1:]
    if params.beta_node_class is not None:
        for k, coefficient in enumerate(params.beta_node_class):
            node_logits += coefficient * ((geometry.node_class[1:] == k) - np.mean(geometry.node_class[1:] == k))
    for field, matrix in (("tree", geometry.tree_distances), ("descendant", geometry.descendants),
                          ("ancestor", geometry.ancestors), ("same_level", geometry.same_level)):
        node_logits += (getattr(params, f"beta_node_{field}") or 0) * matrix[current, 1:]
    paths = softmax(path_logits)
    conditional = softmax(node_logits[geometry.paths - 1], axis=1)
    nodes = np.zeros(14)
    np.add.at(nodes, (geometry.paths - 1).ravel(), (paths[:, None] * conditional).ravel())
    return paths, conditional, nodes


class HierarchicalMathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mapping, cls.config, cls.geometry, cls.batch, cls.data, cls.params = example()

    def test_probability_and_data_validation(self):
        with self.assertRaises(ValueError):
            replace(self.config, value_levels=np.arange(0, 6))
        with self.assertRaises(ValueError):
            replace(self.config, path_biases=("distance",))
        with self.assertRaises(ValueError):
            replace(self.data, fixations=np.zeros_like(self.data.fixations))
        with self.assertRaises(ValueError):
            replace(self.data, value_indices=np.full_like(self.data.value_indices, 6))
        bad = replace(self.batch, node_values=np.full_like(self.batch.node_values, 1.5))
        with self.assertRaises(ValueError):
            prepare_data(bad, self.config)
        assert_array_equal(self.data.fixations, self.batch.fixations)
        assert_array_equal(self.data.trial_ids, self.batch.trial_ids)
        assert_array_equal(self.data.value_indices + 1, self.batch.node_values)

    def test_observation_and_mean_posterior(self):
        belief = np.arange(1, 7, dtype=float) / 21
        for distance in (0.0, 1.2, self.geometry.distances.max()):
            for q_near, a_far in ((.82, .12), (1.0, 0.0), (1.0, 1.0)):
                kernel = observation_matrix(distance, self.geometry.distances.max(),
                                            self.config.confusion, q_near, a_far, 2.3)
                assert_allclose(kernel.sum(axis=0), 1, atol=1e-14)
                for value in range(6):
                    expected = np.zeros(6)
                    for observation in range(6):
                        if kernel[observation, value] > 0:
                            posterior = belief * kernel[observation]
                            expected += kernel[observation, value] * posterior / posterior.sum()
                    actual = enumerated_update(belief, value, kernel)
                    assert_allclose(actual, expected, atol=1e-14)
        uniform = observation_matrix(self.geometry.distances.max(), self.geometry.distances.max(),
                                     self.config.confusion, .9, 0.0, 3)
        assert_allclose(uniform, 1 / 6)
        assert_allclose(enumerated_update(belief, 4, uniform), belief)

    def test_path_convolution(self):
        belief = np.random.default_rng(8).dirichlet(np.ones(6), size=14)
        distributions, means, entropies = path_statistics(belief, self.geometry)
        reference = np.zeros((8, 16))
        for p, path in enumerate(self.geometry.paths - 1):
            for values in product(range(6), repeat=3):
                reference[p, sum(values)] += np.prod([belief[node, v] for node, v in zip(path, values)])
        assert_allclose(distributions, reference, atol=1e-14)
        assert_allclose(distributions.sum(axis=1), 1, atol=1e-14)
        assert_allclose(means, (belief @ np.arange(1, 7))[self.geometry.paths - 1].sum(axis=1), atol=1e-14)
        assert_allclose(entropies, -np.sum(reference * np.log(reference), axis=1) / np.log(16), atol=1e-14)
        deterministic = np.eye(6)[np.arange(14) % 6]
        assert_allclose(path_statistics(deterministic, self.geometry)[2], 0)
        prior = np.tile(self.config.prior, (14, 1))
        self.assertTrue(np.all(path_statistics(prior, self.geometry)[2] < 1))

    def test_static_and_relative_biases(self):
        _, _, _, path_bias, node_bias = _prepare_structure(self.geometry)
        signs = np.array([[1, 1, -1], [1, 1, 1], [1, -1, -1], [1, -1, 1],
                          [-1, 1, 1], [-1, 1, -1], [-1, -1, 1], [-1, -1, -1]]) / 2
        assert_array_equal(path_bias[0, :, :3], signs)
        assert_array_equal(path_bias[0, :, 3:], 0)
        assert_array_equal(path_bias[1, :4, 3:], np.tile([1, 0, 0], (4, 1)))
        assert_array_equal(path_bias[3, :2, 3:], [[1, 1, 0], [1, 1, 0]])
        assert_array_equal(path_bias[7, :4, 3:], [[1, 1, 1], [1, 1, 0], [1, 0, 0], [1, 0, 0]])
        assert_array_equal(path_bias[7, 4:, 3:], 0)
        assert_array_equal(node_bias[:, :, 0], -self.geometry.distances[:, 1:])
        assert_array_equal(node_bias[:, :, 4], self.geometry.tree_distances[:, 1:])
        assert_array_equal(node_bias[0, :, 4:], 0)

    def test_policy_reference_and_mixture(self):
        belief = np.random.default_rng(4).dirichlet(np.ones(6), size=14)
        for current in range(15):
            actual = policy_probabilities(belief, current, self.geometry, self.config, self.params)
            expected = policy_reference(belief, current, self.geometry, self.params)
            for a, b in zip(actual, expected):
                assert_allclose(a, b, atol=1e-12, rtol=0)
            assert_allclose(actual[0].sum(), 1)
            assert_allclose(actual[1].sum(axis=1), 1)
            assert_allclose(actual[2].sum(), 1)
        assert_allclose(belief.sum(axis=1), 1)

    def test_path_order_is_preserved(self):
        belief = np.random.default_rng(51).dirichlet(np.ones(6), size=14)
        order = np.array([7, 2, 0, 6, 5, 1, 3, 4])
        geometry = replace(self.geometry, paths=self.geometry.paths[order], path_mask=self.geometry.path_mask[order])
        original = policy_probabilities(belief, 7, self.geometry, self.config, self.params)
        reordered = policy_probabilities(belief, 7, geometry, self.config, self.params)
        assert_allclose(reordered[0], original[0][order], atol=1e-14)
        assert_allclose(reordered[1], original[1][order], atol=1e-14)
        assert_allclose(reordered[2], original[2], atol=1e-14)

    def test_zero_policy_and_disabled_biases(self):
        config = replace(self.config, path_biases=(), node_biases=())
        params = HierarchicalParams(.82, .12, 2.3, 0, 0, 0)
        belief = np.tile(self.config.prior, (14, 1))
        paths, conditional, nodes = policy_probabilities(belief, 0, self.geometry, config, params)
        assert_allclose(paths, 1 / 8)
        assert_allclose(conditional, 1 / 3)
        assert_allclose(nodes[:2], 1 / 6)
        assert_allclose(nodes[2:6], 1 / 12)
        assert_allclose(nodes[6:], 1 / 24)
        with self.assertRaises(ValueError):
            policy_probabilities(belief, 0, self.geometry, config, self.params)

    def test_stable_loss_and_rank_ties(self):
        structure = _prepare_structure(self.geometry)
        path_log, conditional_log, node_log = np.empty(8), np.empty((8, 3)), np.empty(14)
        params = _pack_params(self.config, self.params)
        params[3:] *= 1e4
        _fill_policy_probabilities(np.arange(16).reshape(8, 2) * .1, np.linspace(0, 1, 14), 7,
                                   structure[0], structure[3], structure[4], params,
                                   path_log, conditional_log, node_log)
        self.assertTrue(np.all(np.isfinite(node_log)))
        assert_allclose(logsumexp(node_log), 0, atol=1e-12)
        nll, ranking, rival = _loss_terms(np.zeros(14), 0, True)
        self.assertEqual(rival, 1)
        self.assertAlmostEqual(ranking, np.log(2))

    def test_replay_against_direct_belief(self):
        from uncertainty.categorical import generative as old
        config = old.CategoricalConfig(self.config.value_levels, self.config.prior, self.config.confusion, ())
        params = old.CategoricalParams(.82, .12, 2.3, 0.1, .2, None, None, None, None, None)
        previous = old.run_model(old.prepare_data(self.batch, config), self.geometry, config, params)
        current = run_model(self.data, self.geometry, self.config, self.params)
        for field in ("belief_trajectory", "value_trajectory", "uncertainty_trajectory"):
            assert_allclose(getattr(current, field), getattr(previous, field), atol=1e-12, rtol=0)
        score = score_model(self.data, self.geometry, self.config, self.params, include_ranking=True)
        self.assertAlmostEqual(current.score.exploration_nll, score.exploration_nll, places=12)
        self.assertEqual(score.prediction_count, 7)
        expected_loss, expected_rank = 0.0, 0.0
        for trial, length in enumerate(self.data.lengths):
            for step in range(length):
                current_node = 0 if step == 0 else self.data.fixations[trial, step - 1]
                probabilities = policy_reference(current.belief_trajectory[trial, step + 1], current_node,
                                                 self.geometry, self.params)[2]
                assert_allclose(current.fixation_probabilities[trial, step], probabilities, atol=1e-12)
                target = self.data.fixations[trial, step] - 1
                expected_loss -= np.log(probabilities[target])
                rival = max(probabilities[j] for j in range(14) if j != target)
                expected_rank += np.log1p(rival / probabilities[target])
        self.assertAlmostEqual(expected_loss, score.exploration_nll, places=12)
        self.assertAlmostEqual(expected_rank, score.ranking_loss, places=12)
        self.assertTrue(np.isnan(current.belief_trajectory[2, 2:]).all())

    def test_simulation_reproducibility_and_observation_updates(self):
        first = simulate_model(self.batch.node_values[:2], self.geometry, self.config, self.params, 4, 19)
        second = simulate_model(self.batch.node_values[:2], self.geometry, self.config, self.params, 4, 19)
        assert_array_equal(first.fixations, second.fixations)
        assert_array_equal(first.observations, second.observations)
        assert_array_equal(first.belief_trajectory, second.belief_trajectory)
        nll = 0.0
        for trial in range(2):
            belief = np.tile(self.config.prior, (14, 1))
            for state in range(5):
                current = 0 if state == 0 else first.fixations[trial, state - 1]
                for node in range(14):
                    kernel = observation_matrix(self.geometry.distances[current, node + 1],
                                                self.geometry.distances.max(), self.config.confusion, .82, .12, 2.3)
                    posterior = belief[node] * kernel[first.observations[trial, state, node]]
                    belief[node] = posterior / posterior.sum()
                assert_allclose(belief, first.belief_trajectory[trial, state + 1], atol=1e-12)
                if state < 4:
                    expected = policy_reference(belief, current, self.geometry, self.params)
                    assert_allclose(first.fixation_probabilities[trial, state], expected[2], atol=1e-12)
                    nll -= np.log(expected[2][first.fixations[trial, state] - 1])
        self.assertAlmostEqual(nll, first.score.exploration_nll, places=12)
        zero = simulate_model(self.batch.node_values[0], self.geometry, self.config, self.params, 0, 1)
        self.assertEqual(zero.belief_trajectory.shape, (1, 2, 14, 6))
        self.assertEqual(zero.score.exploration_nll, 0)

    def test_empty_batch(self):
        data = HierarchicalData(np.empty((0, 14)), np.empty((0, 0)), np.empty(0), np.empty(0))
        self.assertEqual(score_model(data, self.geometry, self.config, self.params).exploration_nll, 0)
        self.assertEqual(run_model(data, self.geometry, self.config, self.params).belief_trajectory.shape, (0, 2, 14, 6))

    @unittest.skipIf(os.environ.get("NUMBA_DISABLE_JIT") == "1", "tested from the JIT-enabled suite")
    def test_jit_switch_numerical_equivalence(self):
        root = Path(__file__).resolve().parents[1]
        program = """
import sys
import numpy as np
from test_categorical_hierarchical import example
from uncertainty.categorical_hierarchical import run_model, score_model, simulate_model
_, config, geometry, batch, data, params = example()
run = run_model(data, geometry, config, params)
score = score_model(data, geometry, config, params, include_ranking=True)
sim = simulate_model(batch.node_values[:1], geometry, config, params, 3, 49)
np.savez(sys.argv[1], belief=run.belief_trajectory, nodes=run.fixation_probabilities,
         paths=run.path_probabilities, conditional=run.conditional_probabilities,
         loss=[score.exploration_nll, score.ranking_loss],
         sim_belief=sim.belief_trajectory, sim_fixations=sim.fixations, observations=sim.observations)
"""
        with tempfile.TemporaryDirectory() as temporary:
            files = []
            for disabled in ("0", "1"):
                path = Path(temporary) / f"jit-{disabled}.npz"
                env = {**os.environ, "NUMBA_DISABLE_JIT": disabled,
                       "PYTHONPATH": os.pathsep.join((str(root / "src"), str(root / "tests")))}
                subprocess.run([sys.executable, "-c", program, str(path)], env=env, check=True, capture_output=True)
                files.append(path)
            with np.load(files[0]) as compiled, np.load(files[1]) as plain:
                for name in compiled.files:
                    assert_allclose(compiled[name], plain[name], rtol=0, atol=1e-12)


class HierarchicalFitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mapping, cls.config, cls.geometry, cls.batch, cls.data, cls.params = example()

    def fit_config(self, free_names, optimizer="de_lbfgsb", rank=1.0):
        mapping = deepcopy(self.mapping["fit"])
        mapping["optimizer"] = optimizer
        mapping["regularization"]["rank_lambda"] = rank
        mapping["optimizer_options"].update(population_size=1, de_maxiter=0, lbfgsb_maxiter=2, policy_starts=2)
        values = parameter_values(self.params)
        for name in mapping["parameters"]:
            if name not in free_names:
                mapping["parameters"][name] = {"fixed": values[name]}
        return parse_fit_config(mapping, self.config)

    def vector(self, fit):
        values = parameter_values(self.params)
        return np.array([values[p.name] for p in fit.free_parameters])

    def test_configuration_and_parameter_order(self):
        fit = parse_fit_config(self.mapping["fit"], self.config)
        self.assertEqual(len(fit.free_parameters), 20)
        self.assertEqual(tuple(p.name for p in fit.free_parameters), parameter_names(self.config))
        self.assertEqual(decode_parameters(self.vector(fit), self.config, fit), self.params)
        bad = deepcopy(self.mapping["fit"])
        bad["parameters"]["gamma"]["fixed"] = 1
        with self.assertRaises(ValueError):
            parse_fit_config(bad, self.config)
        bad["parameters"]["gamma"] = {"initial": 1, "bounds": [.1, 5]}
        with self.assertRaises(ValueError):
            parse_fit_config(bad, self.config)
        del bad["parameters"]["gamma"]
        with self.assertRaises(ValueError):
            parse_fit_config(bad, self.config)
        disabled = replace(self.config, path_biases=(), node_biases=())
        self.assertEqual(len(parameter_names(disabled)), 6)
        with self.assertRaises(ValueError):
            parse_fit_config(self.mapping["fit"], disabled)

    def test_feature_cache_and_gradient(self):
        for rank in (0.0, 1.0):
            fit = self.fit_config(parameter_names(self.config), rank=rank)
            evaluate, stats = _prepare_objective(self.data, self.geometry, self.config, fit)
            vector = self.vector(fit)
            loss, gradient = evaluate(vector, True)
            self.assertAlmostEqual(loss, exploration_objective(vector, self.data, self.geometry, self.config, fit), places=12)
            for i in range(len(vector)):
                plus, minus = vector.copy(), vector.copy()
                plus[i] += 1e-5
                minus[i] -= 1e-5
                expected = (exploration_objective(plus, self.data, self.geometry, self.config, fit)
                            - exploration_objective(minus, self.data, self.geometry, self.config, fit)) / 2e-5
                assert_allclose(gradient[i], expected, atol=2e-5 if i < 3 else 1e-8, rtol=1e-5)
            replays = stats["belief_replays"]
            vector[-1] += .1
            evaluate(vector)
            self.assertEqual(stats["belief_replays"], replays)
            vector[0] += .01
            evaluate(vector)
            self.assertEqual(stats["belief_replays"], replays + 1)

    def test_cached_row_order(self):
        count = int(self.data.lengths.sum())
        features = (np.empty((count, 8, 2)), np.empty((count, 14)), np.empty(count, dtype=np.int64), np.empty(count, dtype=np.int64))
        structure = _prepare_structure(self.geometry)
        _replay_trials(self.data.value_indices, self.data.fixations, self.data.lengths, self.config.prior,
                       self.config.confusion, self.geometry.distances, structure, _pack_params(self.config, self.params),
                       False, features=features, compute_score=False)
        assert_array_equal(features[2], [0, 3, 7, 8, 0, 2, 0])
        assert_array_equal(features[3], [2, 6, 7, 0, 1, 4, 13])
        run = run_model(self.data, self.geometry, self.config, self.params)
        prediction = 0
        for trial, length in enumerate(self.data.lengths):
            for step in range(length):
                _, means, entropy = path_statistics(run.belief_trajectory[trial, step + 1], self.geometry)
                assert_allclose(features[0][prediction, :, 0], means)
                assert_allclose(features[0][prediction, :, 1], entropy)
                assert_allclose(features[1][prediction], run.uncertainty_trajectory[trial, step + 1])
                prediction += 1

    def test_profile_order_and_no_observation_probes(self):
        fit = self.fit_config(("q_near", "gamma", "beta_node_entropy", "beta_path_entropy"), "profile_de_lbfgsb")
        evaluate, stats = _prepare_objective(self.data, self.geometry, self.config, fit)
        _, local, starts = _optimizer_options(fit.optimizer_options)
        profile, indices, best = _prepare_profile_objective(evaluate, fit, local, starts)
        first = self.vector(fit)[indices]
        a = profile(first)
        self.assertEqual(stats["belief_replays"], 1)
        profile(first + np.array([.01, .1]))
        b = profile(first)
        self.assertAlmostEqual(a, b, places=12)
        self.assertEqual(stats["belief_replays"], 3)
        self.assertEqual(best["inner_calls"], 3 * starts)

    def test_optimizer_smokes_and_fixed_subsets(self):
        for optimizer in ("de_lbfgsb", "profile_de_lbfgsb", "lbfgsb"):
            for free in ((), ("gamma",), ("beta_node_entropy",), ("gamma", "beta_node_entropy")):
                with self.subTest(optimizer=optimizer, free=free):
                    fit = self.fit_config(free, optimizer)
                    first = fit_exploration(self.data, self.geometry, self.config, fit)
                    second = fit_exploration(self.data, self.geometry, self.config, fit)
                    self.assertTrue(np.isfinite(first.objective_value))
                    assert_array_equal(first.free_parameter_values, second.free_parameter_values)
                    self.assertEqual(first.score.prediction_count, 7)
                    self.assertEqual(len(first.free_parameter_names), len(free))
                    assert_allclose(first.objective_value, exploration_objective(
                        first.free_parameter_values, self.data, self.geometry, self.config, fit), atol=1e-10)
                    for value, parameter in zip(first.free_parameter_values, fit.free_parameters):
                        self.assertTrue(parameter.lower <= value <= parameter.upper)
                    if first.stages:
                        self.assertEqual(first.success, next(stage["success"] for stage in first.stages if stage["name"] == first.selected_stage))

    def test_paired_lhs_starts_cover_ranges_and_preserve_pairs(self):
        fit = self.fit_config(parameter_names(self.config), "lbfgsb")
        starts = generate_lbfgsb_starts(fit, 220)
        self.assertEqual(starts.shape, (220, 20))
        assert_array_equal(starts, generate_lbfgsb_starts(fit, 220))
        self.assertFalse(np.array_equal(starts, generate_lbfgsb_starts(replace(fit, seed=fit.seed + 1), 220)))
        for i, parameter in enumerate(fit.free_parameters):
            lower, upper = parameter.lower, parameter.upper
            self.assertTrue(np.all((starts[:, i] >= lower) & (starts[:, i] <= upper)))
            full = starts[1::2, i]
            if parameter.name == "gamma":
                unit = (np.log(full) - np.log(lower)) / (np.log(upper) - np.log(lower))
            else:
                unit = (full - lower) / (upper - lower)
            assert_array_equal(np.sort(np.floor(unit * 110).astype(int)), np.arange(110))
            if parameter.name.startswith("beta_"):
                lo, hi = np.clip([-2., 2.], lower, upper)
                assert_allclose(starts[0::2, i], lo + (hi - lo) * unit, atol=1e-12)
            else:
                assert_array_equal(starts[0::2, i], full)

    def test_lhs_fixed_and_one_sided_bounds(self):
        fixed = self.fit_config((), "lbfgsb")
        self.assertEqual(generate_lbfgsb_starts(fixed, 3).shape, (3, 0))
        fit = self.fit_config(("beta_node_entropy",), "lbfgsb")
        parameter = replace(fit.free_parameters[0], lower=4., upper=10.)
        fit = replace(fit, free_parameters=(parameter,))
        starts = generate_lbfgsb_starts(fit, 5)
        assert_array_equal(starts[0::2, 0], [4., 4., 4.])
        self.assertTrue(np.all((starts[:, 0] >= 4) & (starts[:, 0] <= 10)))

    def test_lbfgsb_runs_exactly_one_start_with_existing_gradient(self):
        fit = self.fit_config(("gamma", "beta_path_value", "beta_node_entropy"), "lbfgsb")
        config = replace(self.config, normalize_features=True)
        initial = generate_lbfgsb_starts(fit, 4)[1]
        original = initial.copy()
        initial_loss = exploration_objective(initial, self.data, self.geometry, config, fit)
        with patch.object(fitting, "differential_evolution", side_effect=AssertionError("DE must not run")), \
                patch.object(fitting, "minimize", wraps=fitting.minimize) as optimizer:
            result = fit_exploration(self.data, self.geometry, config, fit, initial_values=initial)
        self.assertEqual(optimizer.call_count, 1)
        self.assertTrue(optimizer.call_args.kwargs["jac"])
        assert_array_equal(optimizer.call_args.args[1], original)
        assert_array_equal(initial, original)
        assert_array_equal(result.initial_parameter_values, original)
        self.assertLessEqual(result.objective_value, initial_loss + 1e-10)
        self.assertEqual([stage["name"] for stage in result.stages], ["initial", "lbfgsb"])
        with self.assertRaisesRegex(ValueError, "in-bounds"):
            fit_exploration(self.data, self.geometry, config, fit, initial_values=np.full(3, -1000.))

    def test_boundary_observation_gradient(self):
        fit = self.fit_config(("q_near", "a_far", "gamma"), rank=0)
        evaluate, _ = _prepare_objective(self.data, self.geometry, self.config, fit)
        for vector in (np.array([p.lower for p in fit.free_parameters]),
                       np.array([p.upper for p in fit.free_parameters])):
            value, gradient = evaluate(vector, True)
            self.assertTrue(np.isfinite(value))
            self.assertTrue(np.all(np.isfinite(gradient)))

    def test_gradient_with_no_biases_and_fixed_gamma(self):
        config = replace(self.config, path_biases=(), node_biases=())
        mapping = deepcopy(self.mapping["fit"])
        names = parameter_names(config)
        mapping["parameters"] = {name: rule for name, rule in mapping["parameters"].items() if name in names}
        mapping["parameters"]["gamma"] = {"fixed": 1.0}
        fit = parse_fit_config(mapping, config)
        vector = self.vector(fit)
        evaluate, _ = _prepare_objective(self.data, self.geometry, config, fit)
        loss, gradient = evaluate(vector, True)
        self.assertAlmostEqual(loss, exploration_objective(vector, self.data, self.geometry, config, fit), places=12)
        for index, parameter in enumerate(fit.free_parameters):
            if parameter.name in {"q_near", "a_far"}:
                continue
            plus, minus = vector.copy(), vector.copy()
            plus[index] += 1e-5
            minus[index] -= 1e-5
            numerical = (evaluate(plus) - evaluate(minus)) / 2e-5
            assert_allclose(gradient[index], numerical, atol=1e-8, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
