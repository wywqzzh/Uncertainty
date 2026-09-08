"""Memory decay timing and fitting-cache regression."""

from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np
import yaml

from test_categorical_model import _configuration, _params, _trials
import test_categorical_gradient as gradient_tests
from uncertainty.categorical import generative as gen, fitting as fit
from uncertainty.task import make_geometry, prepare_trials


class CategoricalForgettingTests(unittest.TestCase):
    def setUp(self):
        self.geometry = make_geometry(1.)
        self.model = replace(fit.parse_model_config(_configuration()["model"]),
                             forgetting=True, switch_mode="exponential",
                             switch_center=2.66, switch_tau=1.762726437)
        trials = _trials() + [dict(_trials()[0], trial_id=3, fixation_seq=[])]
        self.data = gen.prepare_data(prepare_trials(trials, self.geometry), self.model)

    def test_mixture_endpoints_and_entropy(self):
        belief = np.random.default_rng(1).dirichlet(np.ones(6), size=14)
        prior = self.model.prior
        for retention in (0., .7, 1.):
            updated = belief.copy()
            gen._forget_unfixated(updated, 3, prior, retention)
            expected = retention * belief + (1 - retention) * prior
            expected[2] = belief[2]
            np.testing.assert_allclose(updated, expected, atol=1e-15, rtol=0)
            np.testing.assert_array_equal(updated[2], belief[2])
            np.testing.assert_allclose(updated.sum(axis=1), 1., atol=1e-15)
            self.assertTrue(np.all(updated >= 0))
            before = gen.belief_statistics(belief, self.model.value_levels)[1]
            after = gen.belief_statistics(updated, self.model.value_levels)[1]
            self.assertTrue(np.all(after >= before - 1e-14))
            if retention == 1.:
                np.testing.assert_array_equal(updated, belief)
            if retention == 0.:
                np.testing.assert_array_equal(updated[0], prior)

    def test_configuration_free_fixed_and_inactive_parameter(self):
        raw = _configuration()
        raw["model"]["forgetting"] = True
        raw["fit"]["parameters"]["retention"] = {"bounds": [0., 1.]}
        model = fit.parse_model_config(raw["model"])
        config = fit.parse_fit_config(raw["fit"], model)
        self.assertIn("retention", [p.name for p in config.free_parameters])
        vector = np.array([(p.lower + p.upper) / 2 for p in config.free_parameters])
        self.assertEqual(fit.decode_parameters(vector, model, config).retention, .5)
        raw["fit"]["parameters"]["retention"] = {"fixed": .8}
        config = fit.parse_fit_config(raw["fit"], model)
        self.assertNotIn("retention", [p.name for p in config.free_parameters])
        vector = np.array([(p.lower + p.upper) / 2 for p in config.free_parameters])
        self.assertEqual(fit.decode_parameters(vector, model, config).retention, .8)
        for rule in ({"fixed": -1}, {"fixed": np.nan}, {"bounds": [0, 2]}):
            raw["fit"]["parameters"]["retention"] = rule
            with self.assertRaises(ValueError):
                fit.parse_fit_config(raw["fit"], model)
        with self.assertRaises(ValueError):
            gen.validate_parameters(model, _params())
        with self.assertRaises(ValueError):
            gen.validate_parameters(replace(model, forgetting=False), replace(_params(), retention=.5))
        raw["fit"]["parameters"]["retention"] = {"fixed": .5}
        with self.assertRaises(ValueError):
            fit.parse_fit_config(raw["fit"], replace(model, forgetting=False))
        with self.assertRaises(TypeError):
            replace(model, forgetting="true")
        path = Path(__file__).resolve().parents[1] / "scripts/descriptive/categorical_exploration_dynamic_switch_forgetting.yaml"
        raw = yaml.safe_load(path.read_text())
        fit.parse_fit_config(raw["fit"], fit.parse_model_config(raw["model"]))

    def test_manual_replay_and_simulation_update_order(self):
        for mi in (False, True):
            model = replace(self.model, path_information=mi)
            for retention in (0., .7, 1.):
                params = replace(_params(), retention=retention, beta_path_information=2. if mi else None)
                replay = gen.run_model(self.data, self.geometry, model, params)
                score = gen.score_model(self.data, self.geometry, model, params, include_accuracy=True)
                self.assertEqual(score.exploration_nll, replay.score.exploration_nll)
                simulation = gen.simulate_model(
                    np.resize(np.arange(1., 7.), (2, 14)), self.geometry, model, params, 3, 42)
                repeat = gen.simulate_model(
                    np.resize(np.arange(1., 7.), (2, 14)), self.geometry, model, params, 3, 42)
                np.testing.assert_array_equal(simulation.belief_trajectory, repeat.belief_trajectory)
                np.testing.assert_array_equal(simulation.fixations, repeat.fixations)
                maximum = self.geometry.distances.max()
                for run in (replay, simulation):
                    for trial, length in enumerate(run.lengths):
                        belief = np.tile(model.prior, (14, 1))
                        current = same_run = 0
                        for state in range(length + 1):
                            fixation = 0 if state == 0 else int(run.fixations[trial, state - 1])
                            for node in range(14):
                                kernel = gen.observation_matrix(
                                    self.geometry.distances[fixation, node + 1], maximum,
                                    model.confusion, params.q_near, params.a_far, params.gamma)
                                if run is replay:
                                    belief[node] = gen.enumerated_update(
                                        belief[node], self.data.value_indices[trial, node], kernel)
                                else:
                                    belief[node] = gen.bayesian_update(
                                        belief[node], int(np.searchsorted(
                                            model.value_levels, run.observations[trial, state, node])), kernel)
                            if state:
                                other = np.arange(14) != fixation - 1
                                belief[other] = retention * belief[other] + (1 - retention) * model.prior
                                same_run = same_run + 1 if current and self.geometry.side[current] == self.geometry.side[fixation] else 1
                                current = fixation
                            np.testing.assert_allclose(
                                belief, run.belief_trajectory[trial, state + 1], atol=1e-14, rtol=0)
                            if state < length:
                                logits = gen.policy_logits(belief, current, self.geometry, model,
                                                           params, same_side_run=same_run)
                                probabilities = np.exp(logits - logits.max())
                                probabilities /= probabilities.sum()
                                np.testing.assert_allclose(
                                    probabilities, run.fixation_probabilities[trial, state], atol=1e-12, rtol=0)
                if retention == 1.:
                    legacy = gen.run_model(self.data, self.geometry, replace(model, forgetting=False),
                                           replace(params, retention=None))
                    np.testing.assert_array_equal(replay.belief_trajectory, legacy.belief_trajectory)
                    np.testing.assert_array_equal(replay.fixation_probabilities, legacy.fixation_probabilities)
                    self.assertEqual(replay.score, legacy.score)

    def test_cache_gradients_profile_partition_and_smoke(self):
        for mi in (False, True):
            data, geometry, model, config, vector = gradient_tests.CategoricalGradientTests().setup_case(
                information=mi, rank=1.)
            model = replace(model, forgetting=True, switch_mode="exponential",
                            switch_center=2.66, switch_tau=1.762726437)
            config = replace(config, free_parameters=config.free_parameters +
                             (fit.FreeParameter("retention", 0., 1.),))
            vector = np.r_[vector, .7]
            scorer = gen._prepare_score(data, geometry, model, include_accuracy=True)
            local = fit._prepare_local_objective(data, geometry, model, config, scorer)
            loss, gradient = local(vector)
            self.assertAlmostEqual(loss, fit.exploration_objective(
                vector, data, geometry, model, config, scorer=scorer), delta=1e-8)
            for index in range(vector.size):
                plus, minus = vector.copy(), vector.copy()
                plus[index] += 1e-5
                minus[index] -= 1e-5
                numerical = (local(plus)[0] - local(minus)[0]) / 2e-5
                self.assertAlmostEqual(gradient[index], numerical, delta=5e-5)
            changed = vector.copy()
            changed[-1] = .4
            self.assertAlmostEqual(local(changed)[0], fit.exploration_objective(
                changed, data, geometry, model, config), delta=1e-8)
            objective, outer, _ = fit._prepare_profile_objective(data, geometry, model, config, scorer)
            self.assertEqual({config.free_parameters[i].name for i in outer},
                             {"q_near", "a_far", "gamma", "retention"})
            fixed = replace(config, free_parameters=config.free_parameters[:-1],
                            fixed_parameters={**config.fixed_parameters, "retention": .7})
            _, outer, _ = fit._prepare_profile_objective(data, geometry, model, fixed, scorer)
            self.assertEqual(len(outer), 3)
            for optimizer in ("de_lbfgsb", "profile_de_lbfgsb"):
                small = replace(config, optimizer=optimizer, optimizer_options={
                    "population_size": 1, "de_maxiter": 0, "lbfgsb_maxiter": 1})
                result = fit.fit_exploration(data, geometry, model, small)
                self.assertTrue(np.isfinite(result.objective_value))
                self.assertIn("retention", result.free_parameter_names)
                self.assertEqual(result.score.prediction_count, int(data.lengths.sum()))


if __name__ == "__main__":
    unittest.main()
