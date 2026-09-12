from __future__ import annotations

import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import yaml

from uncertainty.categorical import (
    CategoricalParams,
    bayesian_update,
    belief_statistics,
    decode_parameters,
    enumerated_update,
    fit_exploration,
    observation_matrix,
    parameter_names,
    path_mutual_information,
    policy_logits,
    parse_fit_config,
    parse_model_config,
    prepare_data,
    run_model,
    score_model,
    simulate_model,
)
from uncertainty.task import make_geometry, prepare_trials
from uncertainty.categorical.fitting import FitResult, exploration_objective
from uncertainty.categorical.generative import (
    _nll_from_logits,
    _probabilities_and_nll,
    _prepare_score,
    observation_accuracy,
    _accuracy_loss_from_logits,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "scripts" / "descriptive" / "categorical_entropy_static_normalized.yaml"


def _configuration() -> dict:
    with CONFIG_PATH.open(encoding="utf-8") as stream:
        configuration = yaml.safe_load(stream)
    # The small regression model is independent of the retained experiment's biases and optimizer.
    configuration["model"]["normalize_features"] = False
    configuration["model"]["enabled_biases"] = ["distance", "side", "switch", "class", "tree"]
    for name in ("beta_descendant", "beta_ancestor", "beta_same_level",
                 "beta_vertical_left", "beta_vertical_right"):
        configuration["fit"]["parameters"].pop(name)
    configuration["fit"]["optimizer"] = "de_lbfgsb"
    configuration["fit"]["regularization"]["accuracy_lambda"] = 0.0
    configuration["fit"]["optimizer_options"] = dict(
        population_init="latinhypercube", population_size=15, de_maxiter=1000, lbfgsb_maxiter=1000)
    # Keep existing numerical regression cases on the legacy static switch.
    for field in ("switch_mode", "switch_center", "switch_tau"):
        configuration["model"].pop(field, None)
    return configuration


def _trials() -> list[dict[str, object]]:
    return [
        {
            "trial_id": 1,
            "node_values": np.resize(np.arange(1, 7, dtype=np.float64), 14),
            "fixation_seq": [1, 3, 7],
            "chosen_path": (1, 3, 7),
            "optimal_path": (1, 3, 7),
        },
        {
            "trial_id": 2,
            "node_values": np.resize(np.arange(6, 0, -1, dtype=np.float64), 14),
            "fixation_seq": [2, 5],
            "chosen_path": (2, 5, 11),
            "optimal_path": (2, 5, 11),
        },
    ]


def _params() -> CategoricalParams:
    return CategoricalParams(
        q_near=0.85,
        a_far=0.35,
        gamma=1.2,
        beta_value=0.8,
        beta_uncertainty=1.1,
        beta_distance=0.3,
        beta_side=0.2,
        beta_switch=-0.1,
        beta_class=(0.1, -0.2, 0.05),
        beta_tree=0.15,
    )


class CategoricalProbabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = _configuration()
        cls.model = parse_model_config(cls.raw["model"])

    def test_confusion_and_observation_columns_sum_to_one(self) -> None:
        np.testing.assert_allclose(np.sum(self.model.confusion, axis=0), 1.0, atol=1e-15)
        for distance in (0.0, 1.7, 5.0):
            kernel = observation_matrix(
                distance,
                5.0,
                self.model.confusion,
                q_near=0.85,
                a_far=0.35,
                gamma=1.3,
            )
            self.assertTrue(np.all(kernel >= 0.0))
            np.testing.assert_allclose(np.sum(kernel, axis=0), 1.0, atol=1e-15)

    def test_uniform_mixture_endpoints_and_residual_information(self) -> None:
        near = 0.85 * np.eye(6) + 0.15 * self.model.confusion
        for a_far in (0.0, 0.4, 1.0):
            np.testing.assert_allclose(
                observation_matrix(0.0, 5.0, self.model.confusion, 0.85, a_far, 1.3), near
            )
            far = observation_matrix(5.0, 5.0, self.model.confusion, 0.85, a_far, 1.3)
            np.testing.assert_allclose(far, a_far * near + (1 - a_far) / 6)

    def test_uniform_observation_provides_no_information(self) -> None:
        kernel = observation_matrix(5.0, 5.0, self.model.confusion, 0.85, 0.0, 2.0)
        belief = np.array([0.05, 0.1, 0.15, 0.2, 0.2, 0.3])
        np.testing.assert_allclose(kernel, 1 / 6)
        for category in range(6):
            np.testing.assert_allclose(bayesian_update(belief, category, kernel), belief, atol=1e-15)
            np.testing.assert_allclose(enumerated_update(belief, category, kernel), belief, atol=1e-15)

    def test_correct_category_stays_maximal_and_matrix_approaches_uniform(self) -> None:
        largest = self.model.confusion.max()
        for q_near in (largest / (1 + largest), 0.8, 1.0):
            for a_far in (0.0, 0.3, 1.0):
                errors = []
                for d in np.linspace(0, 5, 15):
                    kernel = observation_matrix(d, 5.0, self.model.confusion, q_near, a_far, 1.5)
                    np.testing.assert_allclose(kernel.sum(axis=0), 1.0, atol=1e-15)
                    self.assertTrue(np.all(kernel >= 0.0))
                    self.assertTrue(np.all(np.diag(kernel)[None, :] >= kernel - 1e-15))
                    errors.append(np.linalg.norm(kernel - 1 / 6))
                self.assertTrue(np.all(np.diff(errors) <= 1e-14))
        with self.assertRaises(ValueError):
            observation_matrix(0.0, 5.0, self.model.confusion, 0.1, 0.0, 1.0)

    def test_uncertainty_is_normalized_entropy(self) -> None:
        beliefs = np.array([[1 / 6] * 6, [1, 0, 0, 0, 0, 0], [0.5, 0.5, 0, 0, 0, 0], [0.5, 0, 0, 0, 0, 0.5]])
        means, uncertainty = belief_statistics(beliefs, self.model.value_levels)
        np.testing.assert_allclose(means, [3.5, 1, 1.5, 3.5])
        np.testing.assert_allclose(
            uncertainty, [1, 0, np.log(2) / np.log(6), np.log(2) / np.log(6)], atol=1e-15
        )

    def test_standard_bayes_update_matches_manual_calculation(self) -> None:
        kernel = observation_matrix(1.0, 5.0, self.model.confusion, 0.9, 0.3, 1.0)
        belief = np.asarray([0.05, 0.1, 0.15, 0.2, 0.2, 0.3])
        expected = belief * kernel[2]
        expected /= expected.sum()
        np.testing.assert_allclose(bayesian_update(belief, 2, kernel), expected, atol=1e-15)

    def test_enumerated_update_matches_six_explicit_posteriors(self) -> None:
        kernel = observation_matrix(2.0, 5.0, self.model.confusion, 0.8, 0.25, 1.5)
        belief = np.asarray([0.12, 0.13, 0.14, 0.16, 0.2, 0.25])
        expected = np.zeros(6)
        for observation in range(6):
            expected += kernel[observation, 4] * bayesian_update(belief, observation, kernel)
        actual = enumerated_update(belief, 4, kernel)
        np.testing.assert_allclose(actual, expected, atol=1e-15)
        self.assertAlmostEqual(float(actual.sum()), 1.0, places=15)

    def test_enumerated_update_matches_monte_carlo_average(self) -> None:
        kernel = observation_matrix(3.0, 5.0, self.model.confusion, 0.75, 0.3, 1.0)
        belief = np.full(6, 1.0 / 6.0)
        exact = enumerated_update(belief, 1, kernel)
        rng = np.random.default_rng(42)
        observations = rng.choice(6, size=100_000, p=kernel[:, 1])
        counts = np.bincount(observations, minlength=6) / observations.size
        estimate = sum(
            counts[observation] * bayesian_update(belief, observation, kernel) for observation in range(6)
        )
        np.testing.assert_allclose(estimate, exact, atol=3e-3)


class CategoricalFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        raw = _configuration()
        cls.model = parse_model_config(raw["model"])
        cls.geometry = make_geometry(float(raw["task"]["scale"]))
        cls.batch = prepare_trials(_trials(), cls.geometry)
        cls.data = prepare_data(cls.batch, cls.model)
        cls.params = _params()

    def test_prepare_data_keeps_fixation_ids_and_encodes_values(self) -> None:
        np.testing.assert_array_equal(self.data.fixations[0], [1, 3, 7])
        np.testing.assert_array_equal(self.data.fixations[1], [2, 5, -1])
        np.testing.assert_array_equal(self.data.value_indices[0, :6], np.arange(6))
        self.assertFalse(self.data.value_indices.flags.writeable)

    def test_score_and_run_match_with_explicit_time_axis(self) -> None:
        score = score_model(self.data, self.geometry, self.model, self.params)
        run = run_model(self.data, self.geometry, self.model, self.params)
        self.assertAlmostEqual(run.score.exploration_nll, score.exploration_nll, places=12)
        self.assertEqual(score.prediction_count, 5)
        self.assertEqual(run.belief_trajectory.shape, (2, 5, 14, 6))
        self.assertEqual(run.fixation_probabilities.shape, (2, 3, 14))
        expected_prior = np.broadcast_to(self.model.prior, (2, 14, 6))
        np.testing.assert_allclose(run.belief_trajectory[:, 0], expected_prior)
        beliefs = run.belief_trajectory
        log_probabilities = np.zeros_like(beliefs)
        np.log(beliefs, out=log_probabilities, where=beliefs > 0)
        entropy = -(beliefs * log_probabilities).sum(axis=-1) / np.log(6)
        np.testing.assert_allclose(run.uncertainty_trajectory, entropy, atol=1e-15)
        self.assertTrue(np.isnan(run.belief_trajectory[1, 4]).all())
        np.testing.assert_allclose(
            np.sum(run.belief_trajectory, axis=3),
            np.where(np.isnan(run.belief_trajectory[..., 0]), np.nan, 1.0),
            equal_nan=True,
        )

    def test_center_observation_changes_belief_before_first_prediction(self) -> None:
        run = run_model(self.data, self.geometry, self.model, self.params)
        self.assertFalse(np.allclose(run.belief_trajectory[0, 0], run.belief_trajectory[0, 1]))
        self.assertTrue(np.all(np.isfinite(run.fixation_probabilities[0, 0])))

    def test_policy_uses_entropy_and_not_value_standard_deviation(self) -> None:
        model = replace(self.model, enabled_biases=())
        params = replace(
            self.params, beta_distance=None, beta_side=None, beta_switch=None, beta_class=None, beta_tree=None
        )
        run = run_model(self.data, self.geometry, model, params)
        beliefs = run.belief_trajectory[0, 1]
        entropy = -np.sum(beliefs * np.log(beliefs), axis=1) / np.log(6)
        logits = params.beta_value * (beliefs @ model.value_levels) + params.beta_uncertainty * entropy
        np.testing.assert_allclose(
            policy_logits(beliefs, 0, self.geometry, model, params), logits, atol=1e-12
        )
        probabilities = np.exp(logits - logits.max())
        probabilities /= probabilities.sum()
        np.testing.assert_allclose(run.fixation_probabilities[0, 0], probabilities, atol=1e-12)

    def test_policy_relation_biases_are_independently_optional(self) -> None:
        model = replace(
            self.model,
            enabled_biases=("tree", "descendant", "ancestor", "same_level"),
        )
        params = replace(
            self.params,
            beta_distance=None,
            beta_side=None,
            beta_switch=None,
            beta_class=None,
            beta_tree=0.0,
            beta_descendant=2.0,
            beta_ancestor=3.0,
            beta_same_level=5.0,
        )
        belief = np.full((14, 6), 1.0 / 6.0)
        logits = policy_logits(belief, 3, self.geometry, model, params)
        baseline = logits[1]
        np.testing.assert_allclose(logits[[6, 7]] - baseline, 2.0)
        np.testing.assert_allclose(logits[[0]] - baseline, 3.0)
        np.testing.assert_allclose(logits[[3, 4, 5]] - baseline, 5.0)
        center_logits = policy_logits(belief, 0, self.geometry, model, params)
        np.testing.assert_allclose(center_logits, np.full(14, center_logits[0]))

    def test_zero_relation_coefficients_preserve_existing_model(self) -> None:
        baseline = run_model(self.data, self.geometry, self.model, self.params)
        model = replace(
            self.model,
            enabled_biases=self.model.enabled_biases + ("descendant", "ancestor", "same_level"),
        )
        params = replace(
            self.params,
            beta_descendant=0.0,
            beta_ancestor=0.0,
            beta_same_level=0.0,
        )
        actual = run_model(self.data, self.geometry, model, params)
        self.assertEqual(actual.score, baseline.score)
        np.testing.assert_array_equal(actual.fixation_probabilities, baseline.fixation_probabilities)
        np.testing.assert_array_equal(actual.belief_trajectory, baseline.belief_trajectory)

    def test_path_information_is_optional_and_uses_the_current_belief(self) -> None:
        baseline = run_model(self.data, self.geometry, self.model, self.params)
        model = replace(self.model, path_information=True)
        zero_params = replace(self.params, beta_path_information=0.0)
        zero_run = run_model(self.data, self.geometry, model, zero_params)
        np.testing.assert_allclose(
            zero_run.fixation_probabilities,
            baseline.fixation_probabilities,
            rtol=0,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            zero_run.belief_trajectory,
            baseline.belief_trajectory,
            rtol=0,
            atol=1e-12,
            equal_nan=True,
        )
        self.assertAlmostEqual(
            score_model(self.data, self.geometry, model, zero_params).exploration_nll,
            baseline.score.exploration_nll,
            places=12,
        )

        params = replace(zero_params, beta_path_information=2.5)
        belief = baseline.belief_trajectory[0, 1]
        expected = policy_logits(belief, 0, self.geometry, self.model, self.params)
        expected += 2.5 * path_mutual_information(belief, self.geometry.paths)
        np.testing.assert_allclose(
            policy_logits(belief, 0, self.geometry, model, params),
            expected,
            rtol=0,
            atol=1e-12,
        )
        run = run_model(self.data, self.geometry, model, params)
        score = score_model(self.data, self.geometry, model, params, include_accuracy=True)
        self.assertAlmostEqual(run.score.exploration_nll, score.exploration_nll, places=12)
        accuracy = 0.0
        for trial, length in enumerate(self.data.lengths):
            previous = 0
            for step in range(length):
                target = int(self.data.fixations[trial, step]) - 1
                logits = policy_logits(
                    run.belief_trajectory[trial, step + 1], previous, self.geometry, model, params
                )
                difference = (np.max(np.delete(logits, target)) - logits[target]) / 0.02
                accuracy += 1.0 / (1.0 + np.exp(-difference))
                previous = target + 1
        self.assertAlmostEqual(score.accuracy_loss, accuracy, places=12)

    def test_simulation_is_reproducible_and_returns_external_observations(self) -> None:
        values = self.batch.node_values[:2]
        first = simulate_model(values, self.geometry, self.model, self.params, 4, 123)
        second = simulate_model(values, self.geometry, self.model, self.params, 4, 123)
        np.testing.assert_array_equal(first.fixations, second.fixations)
        np.testing.assert_array_equal(first.observations, second.observations)
        self.assertEqual(first.observations.shape, (2, 5, 14))
        self.assertTrue(np.all(np.isin(first.observations, self.model.value_levels)))

        model = replace(self.model, path_information=True)
        params = replace(self.params, beta_path_information=2.0)
        first = simulate_model(values, self.geometry, model, params, 2, 456)
        second = simulate_model(values, self.geometry, model, params, 2, 456)
        np.testing.assert_array_equal(first.fixations, second.fixations)
        np.testing.assert_allclose(first.fixation_probabilities, second.fixation_probabilities)


class CategoricalFittingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = _configuration()
        cls.model = parse_model_config(cls.raw["model"])

    def test_parameter_order_and_free_fixed_recognition(self) -> None:
        expected = (
            "q_near",
            "a_far",
            "gamma",
            "beta_value",
            "beta_uncertainty",
            "beta_distance",
            "beta_side",
            "beta_switch",
            "beta_class1",
            "beta_class2",
            "beta_class3",
            "beta_tree",
        )
        self.assertEqual(parameter_names(self.model), expected)
        mapping = {**self.raw["fit"], "parameters": dict(self.raw["fit"]["parameters"])}
        mapping["parameters"]["q_near"] = {"fixed": 0.8}
        fit = parse_fit_config(mapping, self.model)
        self.assertEqual(fit.fixed_parameters["q_near"], 0.8)
        self.assertNotIn("q_near", tuple(parameter.name for parameter in fit.free_parameters))

    def test_path_information_config_controls_its_parameter(self) -> None:
        legacy = dict(self.raw["model"])
        legacy.pop("path_information")
        self.assertFalse(parse_model_config(legacy).path_information)

        model = parse_model_config({**self.raw["model"], "path_information": True})
        expected = list(parameter_names(self.model))
        expected.insert(5, "beta_path_information")
        self.assertEqual(parameter_names(model), tuple(expected))
        mapping = {
            **self.raw["fit"],
            "parameters": {
                **self.raw["fit"]["parameters"],
                "beta_path_information": {"bounds": [0.0, 100.0]},
            },
        }
        fit = parse_fit_config(mapping, model)
        self.assertIn(
            "beta_path_information",
            tuple(parameter.name for parameter in fit.free_parameters),
        )
        values = np.array([(p.lower + p.upper) / 2 for p in fit.free_parameters])
        self.assertEqual(decode_parameters(values, model, fit).beta_path_information, 50.0)

        with self.assertRaisesRegex(ValueError, "inactive or unknown"):
            parse_fit_config(mapping, self.model)
        for bounds in ([-1.0, 10.0], [0.0, 101.0]):
            invalid = {**mapping, "parameters": dict(mapping["parameters"])}
            invalid["parameters"]["beta_path_information"] = {"bounds": bounds}
            with self.assertRaisesRegex(ValueError, "beta_path_information"):
                parse_fit_config(invalid, model)

    def test_relation_biases_control_their_parameters(self) -> None:
        model = parse_model_config({
            **self.raw["model"],
            "enabled_biases": ["tree", "descendant", "ancestor", "same_level"],
        })
        expected = (
            "q_near", "a_far", "gamma", "beta_value", "beta_uncertainty",
            "beta_tree", "beta_descendant", "beta_ancestor", "beta_same_level",
        )
        self.assertEqual(parameter_names(model), expected)
        rules = {
            name: self.raw["fit"]["parameters"].get(name, {"bounds": [-10.0, 10.0]})
            for name in expected
        }
        fit = parse_fit_config({**self.raw["fit"], "parameters": rules}, model)
        values = np.array([(parameter.lower + parameter.upper) / 2 for parameter in fit.free_parameters])
        params = decode_parameters(values, model, fit)
        self.assertEqual(params.beta_descendant, 0.0)
        self.assertEqual(params.beta_ancestor, 0.0)
        self.assertEqual(params.beta_same_level, 0.0)

    def test_far_information_is_independent_of_near_correctness(self) -> None:
        mapping = {**self.raw["fit"], "parameters": dict(self.raw["fit"]["parameters"])}
        mapping["parameters"]["q_near"] = {"fixed": 0.3}
        mapping["parameters"]["a_far"] = {"fixed": 0.8}
        fit = parse_fit_config(mapping, self.model)
        values = np.asarray([(parameter.lower + parameter.upper) / 2.0 for parameter in fit.free_parameters])
        params = decode_parameters(values, self.model, fit)
        self.assertLess(params.q_near, params.a_far)

    def test_fit_rejects_anti_informative_near_bounds_and_old_far_parameter(self) -> None:
        for rule in ({"fixed": 0.1}, {"bounds": [0.0, 1.0]}):
            mapping = {**self.raw["fit"], "parameters": dict(self.raw["fit"]["parameters"])}
            mapping["parameters"]["q_near"] = rule
            with self.assertRaises(ValueError):
                parse_fit_config(mapping, self.model)
        mapping = {**self.raw["fit"], "parameters": dict(self.raw["fit"]["parameters"])}
        mapping["parameters"]["q_far"] = mapping["parameters"].pop("a_far")
        with self.assertRaises(ValueError):
            parse_fit_config(mapping, self.model)

    def test_all_fixed_fit_scores_once(self) -> None:
        geometry = make_geometry(1.0)
        data = prepare_data(prepare_trials(_trials()[:1], geometry), self.model)
        values = {
            "q_near": 0.85,
            "a_far": 0.35,
            "gamma": 1.2,
            "beta_value": 0.8,
            "beta_uncertainty": 1.1,
            "beta_distance": 0.3,
            "beta_side": 0.2,
            "beta_switch": -0.1,
            "beta_class1": 0.1,
            "beta_class2": -0.2,
            "beta_class3": 0.05,
            "beta_tree": 0.15,
        }
        mapping = {
            "optimizer": "de_lbfgsb",
            "seed": 9,
            "optimizer_options": {},
            "parameters": {name: {"fixed": value} for name, value in values.items()},
        }
        fit = parse_fit_config(mapping, self.model)
        result = fit_exploration(data, geometry, self.model, fit)
        self.assertTrue(result.success)
        self.assertIsNone(result.converged)
        self.assertEqual(result.selected_stage, "fixed")
        self.assertEqual(result.evaluations, 1)
        self.assertEqual(result.free_parameter_names, ())
        self.assertTrue(np.isfinite(result.score.exploration_nll))
        self.assertEqual(result.regularization_penalty, 0.0)
        self.assertEqual(result.objective_value, result.score.exploration_nll)
        penalized = fit_exploration(data, geometry, self.model, replace(fit, gamma_lambda=0.01))
        self.assertEqual(penalized.score, result.score)
        self.assertAlmostEqual(penalized.regularization_penalty, 3 * 0.01 * 1.2)
        self.assertAlmostEqual(
            penalized.objective_value, result.score.exploration_nll + penalized.regularization_penalty
        )

    def test_gamma_regularization_parsing(self) -> None:
        mapping = dict(self.raw["fit"])
        mapping.pop("regularization", None)
        self.assertEqual(parse_fit_config(mapping, self.model).gamma_lambda, 0.0)
        for value in (0.0, 0.01):
            mapping["regularization"] = {"gamma_lambda": value}
            self.assertEqual(parse_fit_config(mapping, self.model).gamma_lambda, value)
        for value in (-0.01, np.inf, np.nan):
            mapping["regularization"] = {"gamma_lambda": value}
            with self.assertRaises(ValueError):
                parse_fit_config(mapping, self.model)
        mapping["regularization"] = {"beta_lambda": 0.01}
        with self.assertRaises(ValueError):
            parse_fit_config(mapping, self.model)

    def test_accuracy_settings_and_zero_default(self):
        mapping = dict(self.raw["fit"])
        mapping.pop("regularization", None)
        self.assertEqual(parse_fit_config(mapping, self.model).accuracy_lambda, 0.0)
        self.assertEqual(parse_fit_config(mapping, self.model).accuracy_tau, 0.02)
        for value in (0.0, 0.1, 1.0):
            mapping["regularization"] = {
                "gamma_lambda": 0.01, "accuracy_lambda": value, "accuracy_tau": 0.02}
            fit = parse_fit_config(mapping, self.model)
            self.assertEqual(fit.accuracy_lambda, value)
            self.assertEqual(fit.accuracy_tau, 0.02)
            self.assertEqual(fit.gamma_lambda, 0.01)
        for value in (-0.1, np.inf, np.nan):
            mapping["regularization"] = {"accuracy_lambda": value}
            with self.assertRaisesRegex(ValueError, "accuracy_lambda"):
                parse_fit_config(mapping, self.model)
        for value in (0.0, -0.1, np.inf, np.nan):
            mapping["regularization"] = {"accuracy_tau": value}
            with self.assertRaisesRegex(ValueError, "accuracy_tau"):
                parse_fit_config(mapping, self.model)

    def test_accuracy_loss_excludes_target_and_is_stable_at_extremes(self):
        for logits, target, difference in (
            ([3.0, 1.0, 2.0], 0, -1.0),
            ([3.0, 1.0, 2.0], 1, 2.0),
            ([2.0, 2.0, 0.0], 0, 0.0),
            ([0.0, 3.0, 2.0], 0, 3.0),
            ([1000.0, -1000.0], 0, -2000.0),
            ([1000.0, -1000.0], 1, 2000.0),
        ):
            logits = np.array(logits)
            scaled = difference / 0.02
            expected = (1.0 / (1.0 + np.exp(-scaled)) if scaled >= 0
                        else np.exp(scaled) / (1.0 + np.exp(scaled)))
            self.assertAlmostEqual(_accuracy_loss_from_logits(logits, target), expected)
            self.assertAlmostEqual(_accuracy_loss_from_logits(logits + 500.0, target), expected)

    def test_accuracy_score_matches_stepwise_replay_and_preserves_nll(self):
        geometry = make_geometry(1.0)
        trials = _trials() + [{**_trials()[0], "trial_id": 3, "fixation_seq": []}]
        data = prepare_data(prepare_trials(trials, geometry), self.model)
        params = _params()
        raw = score_model(data, geometry, self.model, params)
        ranked = score_model(data, geometry, self.model, params, include_accuracy=True)
        run = run_model(data, geometry, self.model, params)
        expected = 0.0
        for trial, length in enumerate(data.lengths):
            previous = 0
            for step in range(length):
                target = int(data.fixations[trial, step]) - 1
                logits = policy_logits(
                    run.belief_trajectory[trial, step + 1], previous, geometry, self.model, params
                )
                difference = (np.max(np.delete(logits, target)) - logits[target]) / 0.02
                expected += 1.0 / (1.0 + np.exp(-difference))
                previous = target + 1
        self.assertIsNone(raw.accuracy_loss)
        self.assertEqual(raw.exploration_nll, ranked.exploration_nll)
        self.assertEqual(ranked.prediction_count, 5)
        self.assertAlmostEqual(ranked.exploration_nll, run.score.exploration_nll, places=12)
        self.assertAlmostEqual(ranked.accuracy_loss, expected, places=12)
        fit = parse_fit_config(self.raw["fit"], self.model)
        values = np.array([(p.lower + p.upper) / 2 for p in fit.free_parameters])
        decoded = decode_parameters(values, self.model, fit)
        score = score_model(data, geometry, self.model, decoded, include_accuracy=True)
        fit = replace(fit, accuracy_lambda=0.3)
        expected = score.exploration_nll + 0.3 * score.accuracy_loss + 5 * fit.gamma_lambda * decoded.gamma
        self.assertAlmostEqual(exploration_objective(values, data, geometry, self.model, fit), expected)
        scorer = _prepare_score(data, geometry, self.model, include_accuracy=True)
        self.assertAlmostEqual(
            exploration_objective(values, data, geometry, self.model, fit, scorer=scorer), expected
        )

    def test_optimizers_select_by_combined_accuracy_objective(self):
        geometry = make_geometry(1.0)
        data = prepare_data(prepare_trials(_trials(), geometry), self.model)
        fit = replace(parse_fit_config(self.raw["fit"], self.model), gamma_lambda=0.0, accuracy_lambda=2.0)
        values = np.array([(p.lower + p.upper) / 2 for p in fit.free_parameters])
        gamma_index = [p.name for p in fit.free_parameters].index("gamma")
        score_type = type(score_model(data, geometry, self.model, _params()))
        calls = []

        def optimizer(objective, *args, **kwargs):
            candidate = values.copy()
            candidate[gamma_index] = 3.0 if not calls else 1.0
            loss = objective(candidate)
            if kwargs.get("jac") is True:
                loss = loss[0]
            calls.append(loss)
            return SimpleNamespace(x=candidate, fun=loss, success=True, message="ok", nfev=1)

        with patch(
            "uncertainty.categorical.fitting._prepare_score",
            return_value=lambda p: score_type(100.0 - p.gamma, 5, p.gamma),
        ), patch("uncertainty.categorical.fitting.differential_evolution", side_effect=optimizer), patch(
            "uncertainty.categorical.fitting.minimize", side_effect=optimizer
        ), patch(
            "uncertainty.categorical.fitting._prepare_local_objective",
            side_effect=lambda data, geometry, model, fit, scorer: lambda x: (
                exploration_objective(x, data, geometry, model, fit, scorer=scorer), np.zeros_like(x)
            ),
        ):
            result = fit_exploration(data, geometry, self.model, fit)
        self.assertEqual(calls, [103.0, 101.0])
        self.assertEqual(result.score.exploration_nll, 99.0)
        self.assertEqual(result.score.accuracy_loss, 1.0)
        self.assertEqual(result.accuracy_penalty, 2.0)
        self.assertEqual(result.objective_value, 101.0)

    def test_penalty_counts_predictions_and_preserves_raw_score(self) -> None:
        geometry = make_geometry(1.0)
        data = prepare_data(prepare_trials(_trials(), geometry), self.model)
        fit = parse_fit_config(self.raw["fit"], self.model)
        values = np.array([(p.lower + p.upper) / 2 for p in fit.free_parameters])
        params = decode_parameters(values, self.model, fit)
        score = score_model(data, geometry, self.model, params)
        self.assertEqual(score.prediction_count, 5)
        self.assertEqual(
            exploration_objective(values, data, geometry, self.model, replace(fit, gamma_lambda=0.0)),
            score.exploration_nll,
        )
        actual = exploration_objective(values, data, geometry, self.model, replace(fit, gamma_lambda=0.01))
        self.assertAlmostEqual(actual, score.exploration_nll + 5 * 0.01 * params.gamma)

    def test_de_and_local_search_compare_penalized_loss(self) -> None:
        geometry = make_geometry(1.0)
        data = prepare_data(prepare_trials(_trials(), geometry), self.model)
        fit = replace(parse_fit_config(self.raw["fit"], self.model), gamma_lambda=1.0)
        values = np.array([(p.lower + p.upper) / 2 for p in fit.free_parameters])
        gamma_index = [p.name for p in fit.free_parameters].index("gamma")
        score_type = type(score_model(data, geometry, self.model, decode_parameters(values, self.model, fit)))
        calls = []

        def optimizer(objective, *args, **kwargs):
            candidate = values.copy()
            candidate[gamma_index] = 3.0 if not calls else 1.0
            loss = objective(candidate)
            if kwargs.get("jac") is True:
                loss = loss[0]
            calls.append(loss)
            return SimpleNamespace(x=candidate, fun=loss, success=False, message="iteration limit", nfev=1)

        with patch(
            "uncertainty.categorical.fitting._prepare_score",
            return_value=lambda params: score_type(100.0 - params.gamma, 5),
        ), patch("uncertainty.categorical.fitting.differential_evolution", side_effect=optimizer), patch(
            "uncertainty.categorical.fitting.minimize", side_effect=optimizer
        ), patch(
            "uncertainty.categorical.fitting._prepare_local_objective",
            side_effect=lambda data, geometry, model, fit, scorer: lambda x: (
                exploration_objective(x, data, geometry, model, fit, scorer=scorer), np.zeros_like(x)
            ),
        ):
            result = fit_exploration(data, geometry, self.model, fit)
        self.assertEqual(calls, [112.0, 104.0])
        self.assertEqual(result.params.gamma, 1.0)
        self.assertEqual(result.score.exploration_nll, 99.0)
        self.assertEqual(result.regularization_penalty, 5.0)
        self.assertEqual(result.objective_value, 104.0)
        self.assertTrue(result.success)
        self.assertFalse(result.converged)
        self.assertFalse(result.de_converged)
        self.assertFalse(result.lbfgsb_converged)
        self.assertEqual(result.selected_stage, "lbfgsb")
        self.assertEqual(result.lbfgsb_message, "iteration limit")
        old_fields = asdict(result)
        old_fields["params"], old_fields["score"] = result.params, result.score
        for name in (
            "converged",
            "de_converged",
            "lbfgsb_converged",
            "de_message",
            "lbfgsb_message",
            "selected_stage",
        ):
            old_fields.pop(name)
        self.assertIsNone(FitResult(**old_fields).converged)

    def test_stable_nll_even_when_target_probability_underflows(self):
        logits = np.array([0.0, -1000.0])
        probabilities = np.empty(2)
        self.assertEqual(_nll_from_logits(logits, 1), 1000.0)
        self.assertEqual(_probabilities_and_nll(logits, 1, probabilities), 1000.0)
        self.assertEqual(probabilities[1], 0.0)

    def test_prepared_score_and_observation_curve_share_model_math(self):
        geometry = make_geometry(1.0)
        data = prepare_data(prepare_trials(_trials(), geometry), self.model)
        fit = parse_fit_config(self.raw["fit"], self.model)
        values = np.array([(p.lower + p.upper) / 2 for p in fit.free_parameters])
        params = decode_parameters(values, self.model, fit)
        prepared = _prepare_score(data, geometry, self.model)
        self.assertEqual(prepared(params), score_model(data, geometry, self.model, params))
        distances = np.unique(geometry.distances)
        curve = observation_accuracy(distances, distances.max(), params.q_near, params.a_far, params.gamma)
        for distance, probability in zip(distances, curve):
            kernel = observation_matrix(
                distance, distances.max(), self.model.confusion, params.q_near, params.a_far, params.gamma
            )
            np.testing.assert_allclose(np.diag(kernel), probability, atol=1e-15)

    def test_fitting_does_not_hide_programming_errors(self):
        geometry = make_geometry(1.0)
        data = prepare_data(prepare_trials(_trials(), geometry), self.model)
        fit = parse_fit_config(self.raw["fit"], self.model)

        def evaluate(objective, bounds, **kwargs):
            return objective(np.array([np.mean(bound) for bound in bounds]))

        with patch(
            "uncertainty.categorical.fitting._prepare_score",
            return_value=Mock(side_effect=ValueError("invalid input")),
        ), patch("uncertainty.categorical.fitting.differential_evolution", side_effect=evaluate):
            with self.assertRaisesRegex(ValueError, "invalid input"):
                fit_exploration(data, geometry, self.model, fit)


if __name__ == "__main__":
    unittest.main()
