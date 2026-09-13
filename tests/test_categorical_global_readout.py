"""Global readouts share real observation replay, optional features and simulation."""

from dataclasses import replace
import unittest

import numpy as np
from scipy.special import softmax

from uncertainty.categorical import generative as cg
from uncertainty.categorical.readout import (
    parameter_count, summary_inputs, fill_global_logits, accumulate_global_gradient,
)
from uncertainty.categorical.fitting import parse_model_config
from uncertainty.task import make_geometry, prepare_trials
from test_categorical_model import _configuration, _params, _trials


class GlobalReadoutTests(unittest.TestCase):
    def setUp(self):
        self.geometry = make_geometry(1.)
        self.model = parse_model_config(_configuration()["model"])
        trials = _trials() + [dict(_trials()[0], trial_id=8, fixation_seq=[])]
        self.batch = prepare_trials(trials, self.geometry)
        self.rng = np.random.default_rng(247)

    def test_linear_embeds_local_with_information_gain_and_forgetting(self):
        for information, gain, forgetting in ((False, False, False), (True, True, True)):
            model = replace(self.model, path_information=information,
                            path_choice_gain=gain, forgetting=forgetting,
                            switch_mode="exponential", switch_center=2.66, switch_tau=1.762726437)
            params = replace(_params(), beta_path_information=2. if information else None,
                             beta_path_gain=.3 if gain else None, retention=.7 if forgetting else None)
            data = cg.prepare_data(self.batch, model)
            reference = cg.run_model(data, self.geometry, model, params)
            weights = np.zeros((28, 14))
            for j in range(14):
                weights[j, j] = 6 * params.beta_value
                weights[14 + j, j] = params.beta_uncertainty
            global_params = replace(params, beta_value=None, beta_uncertainty=None,
                                    readout_parameters=np.r_[weights.ravel(), np.zeros(14)])
            global_model = replace(model, readout="linear")
            result = cg.run_model(data, self.geometry, global_model, global_params)
            np.testing.assert_allclose(result.fixation_probabilities, reference.fixation_probabilities,
                                       rtol=0, atol=1e-12)
            np.testing.assert_array_equal(result.belief_trajectory, reference.belief_trajectory)
            self.assertAlmostEqual(result.score.exploration_nll, reference.score.exploration_nll, places=10)

    def test_mlp_policy_score_replay_and_simulation(self):
        model = replace(self.model, readout="mlp", readout_hidden_size=3)
        weights = self.rng.normal(scale=.1, size=parameter_count("mlp", 3))
        params = replace(_params(), beta_value=None, beta_uncertainty=None, readout_parameters=weights)
        data = cg.prepare_data(self.batch, model)
        run = cg.run_model(data, self.geometry, model, params)
        self.assertEqual(cg.score_model(data, self.geometry, model, params).exploration_nll,
                         run.score.exploration_nll)
        for trial, length in enumerate(data.lengths):
            current = 0
            for step in range(length):
                logits = cg.policy_logits(run.belief_trajectory[trial, step + 1], current,
                                          self.geometry, model, params)
                np.testing.assert_allclose(softmax(logits), run.fixation_probabilities[trial, step],
                                           rtol=0, atol=1e-12)
                current = data.fixations[trial, step]
        first = cg.simulate_model(self.batch.node_values, self.geometry, model, params, 3, 392)
        second = cg.simulate_model(self.batch.node_values, self.geometry, model, params, 3, 392)
        np.testing.assert_array_equal(first.fixations, second.fixations)
        np.testing.assert_array_equal(first.belief_trajectory, second.belief_trajectory)
        for trial in range(data.trial_count):
            current = 0
            for step in range(3):
                logits = cg.policy_logits(first.belief_trajectory[trial, step + 1], current,
                                          self.geometry, model, params)
                np.testing.assert_allclose(softmax(logits), first.fixation_probabilities[trial, step],
                                           rtol=0, atol=1e-12)
                current = first.fixations[trial, step]

    def test_global_jacobians_and_numpy_reference(self):
        means = self.rng.uniform(1, 6, 14)
        entropy = self.rng.uniform(0, 1, 14)
        inputs = summary_inputs(means, entropy)
        residual = self.rng.normal(size=14)
        for kind, code in (("linear", 1), ("mlp", 2)):
            weights = self.rng.normal(scale=.1, size=parameter_count(kind, 3))
            logits = np.empty(14)
            fill_global_logits(means, entropy, weights, code, 3, logits)
            if kind == "linear":
                reference = inputs @ weights[:392].reshape(28, 14) + weights[392:]
            else:
                hidden = np.tanh(inputs @ weights[:84].reshape(28, 3) + weights[84:87])
                reference = hidden @ weights[87:129].reshape(3, 14) + weights[129:]
            np.testing.assert_allclose(logits, reference, rtol=0, atol=1e-12)
            gradient = np.zeros_like(weights)
            accumulate_global_gradient(means, entropy, weights, code, 3, residual, gradient)
            for i in range(len(weights)):
                plus, minus = weights.copy(), weights.copy()
                plus[i] += 1e-5
                minus[i] -= 1e-5
                fill_global_logits(means, entropy, plus, code, 3, logits)
                upper = logits @ residual
                fill_global_logits(means, entropy, minus, code, 3, logits)
                lower = logits @ residual
                self.assertAlmostEqual(gradient[i], (upper - lower) / 2e-5, places=8)

    def test_invalid_configuration_rejected(self):
        with self.assertRaises(ValueError):
            replace(self.model, readout="gru")
        with self.assertRaises(ValueError):
            replace(self.model, readout="mlp", readout_hidden_size=0)
        with self.assertRaises(ValueError):
            cg.validate_parameters(replace(self.model, readout="linear"), _params())


if __name__ == "__main__":
    unittest.main()
