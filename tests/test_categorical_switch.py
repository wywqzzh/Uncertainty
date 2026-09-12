"""Dynamic switch timing, replay, gradients, and legacy configuration regression."""

from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np
import yaml

import test_categorical_gradient as gradient_tests
from test_categorical_model import _configuration, _params, _trials
from uncertainty.categorical import generative as gen, fitting as fit
from uncertainty.task import make_geometry, prepare_trials


def dynamic(model):
    return replace(model, switch_mode="exponential", switch_center=2.66, switch_tau=1.762726437)


class DynamicSwitchTests(unittest.TestCase):
    def setUp(self):
        self.geometry = make_geometry(1.0)
        self.static = fit.parse_model_config(_configuration()["model"])
        self.model = dynamic(self.static)
        sequences = [[1, 3, 2, 5, 6, 1], [], [2], [1, 1, 1, 1, 3, 4, 7, 8, 9, 10]]
        trials = [dict(_trials()[0], trial_id=i, fixation_seq=sequence)
                  for i, sequence in enumerate(sequences)]
        self.data = gen.prepare_data(prepare_trials(trials, self.geometry), self.model)

    def test_formula_and_trial_major_sequence(self):
        table = gen._switch_feature_table(self.model, self.data.max_fixations)
        np.testing.assert_allclose(table[1:10], np.expm1((np.arange(1, 10) - 2.66) / 1.762726437),
                                   rtol=0, atol=1e-12)
        self.assertEqual(table[0], 0)
        self.assertTrue(np.all(np.diff(table[1:]) > 0))
        self.assertGreater(table[9], 30)
        self.assertEqual(gen._switch_feature_table(replace(self.model, switch_center=3.0), 3)[3], 0)
        values = gen._prediction_switch_values(
            self.data.fixations, self.data.lengths, self.geometry.side, table)
        np.testing.assert_array_equal(values, table[[0, 1, 2, 1, 2, 3, 0, *range(10)]])
        np.testing.assert_array_equal(gen._switch_feature_table(self.static, 3), [0, 1., 1., 1.])

    def test_configuration_and_required_history(self):
        self.assertEqual(self.static.switch_mode, "static")
        raw = _configuration()
        raw["model"].update(switch_mode="exponential", switch_center=2.66, switch_tau=1.762726437)
        model = fit.parse_model_config(raw["model"])
        self.assertEqual(fit.parameter_names(model), fit.parameter_names(self.static))
        for changes in ({"switch_mode": "unknown"}, {"switch_center": np.inf},
                        {"switch_tau": 0}, {"switch_tau": np.nan}, {"switch_tau": None}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(model, **changes)
        belief = np.tile(model.prior, (14, 1))
        for r in (None, 0, 1.5):
            with self.assertRaisesRegex(ValueError, "same_side_run"):
                gen.policy_logits(belief, 1, self.geometry, model, _params(), same_side_run=r)
        gen.policy_logits(belief, 0, self.geometry, model, _params())
        gen.policy_logits(belief, 1, self.geometry, self.static, _params())
        path = (Path(__file__).resolve().parents[1]
                / "scripts/descriptive/categorical_entropy_static_normalized.yaml")
        current = fit.parse_model_config(yaml.safe_load(path.read_text())["model"])
        self.assertEqual(current.switch_mode, "static")

    def test_policy_difference_sign_and_zero_coefficient(self):
        belief = np.tile(self.model.prior, (14, 1))
        for beta in (-.3, 0., .3):
            params = replace(_params(), beta_switch=beta)
            for r in (1, 3, 9):
                old = gen.policy_logits(belief, 1, self.geometry, self.static, params)
                new = gen.policy_logits(belief, 1, self.geometry, self.model, params, same_side_run=r)
                signs = np.where(self.geometry.side[1:] != self.geometry.side[1], 1., -1.)
                expected = beta * (np.expm1((r - 2.66) / 1.762726437) - 1.) * signs
                np.testing.assert_allclose(new - old, expected, atol=1e-12, rtol=0)
        for disabled in (False, True):
            model = self.static
            params = replace(_params(), beta_switch=0)
            if disabled:
                model = replace(model, enabled_biases=tuple(b for b in model.enabled_biases if b != "switch"))
                params = replace(params, beta_switch=None)
            a = gen.run_model(self.data, self.geometry, model, params)
            b = gen.run_model(self.data, self.geometry, dynamic(model), params)
            np.testing.assert_array_equal(a.fixation_probabilities, b.fixation_probabilities)
            self.assertEqual(a.score, b.score)

    def test_replay_score_and_simulation_follow_observed_history(self):
        for mi in (False, True):
            model = replace(self.model, path_information=mi)
            params = replace(_params(), beta_path_information=.7 if mi else None)
            replay = gen.run_model(self.data, self.geometry, model, params)
            old = gen.run_model(self.data, self.geometry, replace(model, switch_mode="static"), params)
            np.testing.assert_array_equal(replay.belief_trajectory, old.belief_trajectory)
            score = gen.score_model(self.data, self.geometry, model, params, include_accuracy=True)
            self.assertAlmostEqual(score.exploration_nll, replay.score.exploration_nll, delta=1e-8)
            sim = gen.simulate_model(np.resize(np.arange(1., 7.), (3, 14)), self.geometry,
                                     model, params, 8, 95)
            repeat = gen.simulate_model(np.resize(np.arange(1., 7.), (3, 14)), self.geometry,
                                        model, params, 8, 95)
            np.testing.assert_array_equal(sim.fixations, repeat.fixations)
            np.testing.assert_array_equal(sim.belief_trajectory, repeat.belief_trajectory)
            for run in (replay, sim):
                nll = accuracy = 0.
                for trial, length in enumerate(run.lengths):
                    current = r = 0
                    for step in range(length):
                        logits = gen.policy_logits(run.belief_trajectory[trial, step + 1], current,
                                                   self.geometry, model, params, same_side_run=r)
                        probabilities = np.exp(logits - logits.max())
                        probabilities /= probabilities.sum()
                        np.testing.assert_allclose(run.fixation_probabilities[trial, step], probabilities,
                                                   atol=1e-12, rtol=0)
                        target = int(run.fixations[trial, step])
                        nll += gen._nll_from_logits(logits, target - 1)
                        accuracy += gen._accuracy_loss_from_logits(logits, target - 1)
                        r = r + 1 if current and self.geometry.side[current] == self.geometry.side[target] else 1
                        current = target
                self.assertAlmostEqual(run.score.exploration_nll, nll, delta=1e-8)
                if run is replay:
                    self.assertAlmostEqual(score.accuracy_loss, accuracy, delta=1e-8)

    def test_cached_policy_and_gradient_with_rank_and_mi(self):
        for mi in (False, True):
            for rank in (0., 1.):
                for beta in (-.4, .4):
                    with self.subTest(mi=mi, rank=rank, beta=beta):
                        data, geometry, model, config, vector = gradient_tests.CategoricalGradientTests().setup_case(
                            information=mi, rank=rank)
                        model = dynamic(model)
                        names = [p.name for p in config.free_parameters]
                        vector[names.index("beta_switch")] = beta
                        scorer = gen._prepare_score(data, geometry, model, include_accuracy=rank > 0)
                        local = fit._prepare_local_objective(data, geometry, model, config, scorer)
                        loss, gradient = local(vector)
                        self.assertAlmostEqual(loss, fit.exploration_objective(
                            vector, data, geometry, model, config, scorer=scorer), delta=1e-8)
                        for i, name in enumerate(names):
                            if not name.startswith("beta_"):
                                continue
                            plus, minus = vector.copy(), vector.copy()
                            plus[i] += 1e-5
                            minus[i] -= 1e-5
                            numerical = (local(plus)[0] - local(minus)[0]) / 2e-5
                            self.assertAlmostEqual(gradient[i], numerical, delta=2e-6)

    def test_two_optimizer_smoke_fits(self):
        for optimizer in ("de_lbfgsb", "profile_de_lbfgsb"):
            data, geometry, model, config, _ = gradient_tests.CategoricalGradientTests().setup_case(information=False, rank=1.)
            config = replace(config, optimizer=optimizer, optimizer_options={
                "population_size": 1, "de_maxiter": 0, "lbfgsb_maxiter": 2})
            result = fit.fit_exploration(data, geometry, dynamic(model), config)
            self.assertTrue(np.isfinite(result.objective_value))
            self.assertEqual(result.score.prediction_count, int(data.lengths.sum()))
            self.assertEqual(result.free_parameter_names, tuple(p.name for p in config.free_parameters))


if __name__ == "__main__":
    unittest.main()
