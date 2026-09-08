from __future__ import annotations

import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from test_categorical_model import _configuration, _params
from test_categorical_path_information import enumerate_joint
from uncertainty.categorical import (
    enumerated_update, observation_matrix, parse_model_config, policy_logits,
    prepare_data, run_model, score_model,
)
from uncertainty.categorical.generative import _nll_from_logits, _accuracy_loss_from_logits
from uncertainty.categorical.path_information import (
    fill_path_information_batch, information_batch_kernel, path_mutual_information,
)
from uncertainty.task import make_geometry, prepare_trials


class InformationBatchTests(unittest.TestCase):
    def test_native_batch_matches_reference_and_exhaustive_ties(self):
        rng = np.random.default_rng(703)
        geometry = make_geometry(1.0)
        cases = [np.full((14, 6), 1 / 6)]
        for concentration in (0.005, 0.1, 1.0, 100.0):
            cases.extend(rng.dirichlet(np.full(6, concentration), size=(4, 14)))
        cases.append(np.eye(6)[np.zeros(14, dtype=int)])
        sparse = np.zeros((14, 6))
        for node in range(14):
            sparse[node, rng.choice(6, 2, replace=False)] = rng.dirichlet([1, 1])
        cases.append(sparse)
        beliefs = np.array(cases)
        original = beliefs.copy()
        expected = np.array([path_mutual_information(b, geometry.paths) for b in beliefs])
        function, _ = information_batch_kernel()
        for count in (0, 1, 3, 4, 7, 8, 9, len(cases)):
            out = np.empty((count, 14))
            fill_path_information_batch(beliefs[:count], out, function)
            np.testing.assert_allclose(out, expected[:count], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(beliefs, original)
        joint = enumerate_joint(sparse, geometry.paths)
        denominator = sparse[:, :, None] * joint[0].sum(axis=0)
        terms = np.zeros_like(joint)
        positive = joint > 0
        terms[positive] = joint[positive] * np.log(joint[positive] / denominator[positive])
        np.testing.assert_allclose(expected[-1], terms.sum(axis=(1, 2)) / np.log(8), atol=1e-12, rtol=0)


class TrialBatchReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geometry = make_geometry(1.0)
        cls.model = parse_model_config(_configuration()["model"])
        rng = np.random.default_rng(704)
        sequences = [[], [1], [2, 5, 11, 1], [1, 1], [14, 6, 2], [3], [], [4, 10]]
        trials = [dict(
            trial_id=index + 50, node_values=rng.integers(1, 7, size=14),
            fixation_seq=sequence, chosen_path=(1, 3, 7), optimal_path=(1, 3, 7),
        ) for index, sequence in enumerate(sequences)]
        cls.data = prepare_data(prepare_trials(trials, cls.geometry), cls.model)

    def test_time_batches_match_independent_trial_replay(self):
        for information in (False, True):
            for q_near, a_far, gamma in ((0.85, 0.35, 1.2), (1.0, 0.0, 80.0), (1.0, 1.0, 1.0)):
                with self.subTest(information=information, q_near=q_near, a_far=a_far, gamma=gamma):
                    model = replace(self.model, path_information=information)
                    params = replace(_params(), q_near=q_near, a_far=a_far, gamma=gamma,
                                     beta_path_information=10.0 if information else None)
                    run = run_model(self.data, self.geometry, model, params)
                    score = score_model(self.data, self.geometry, model, params, include_accuracy=True)
                    nll = accuracy = 0.0
                    kernels = np.array([
                        [observation_matrix(distance, self.geometry.distances.max(), model.confusion,
                                            q_near, a_far, gamma)
                         for distance in self.geometry.distances[fixation, 1:]]
                        for fixation in range(15)
                    ])
                    for trial, length in enumerate(self.data.lengths):
                        belief = np.tile(model.prior, (14, 1))
                        np.testing.assert_array_equal(run.belief_trajectory[trial, 0], belief)
                        current = 0
                        for step in range(length + 1):
                            for node in range(14):
                                belief[node] = enumerated_update(
                                    belief[node], int(self.data.value_indices[trial, node]), kernels[current, node]
                                )
                            np.testing.assert_allclose(run.belief_trajectory[trial, step + 1], belief,
                                                       atol=1e-12, rtol=0)
                            if step == length:
                                break
                            logits = policy_logits(belief, current, self.geometry, model, params)
                            target = int(self.data.fixations[trial, step]) - 1
                            nll += _nll_from_logits(logits, target)
                            accuracy += _accuracy_loss_from_logits(logits, target)
                            probabilities = np.exp(logits - logits.max())
                            probabilities /= probabilities.sum()
                            np.testing.assert_allclose(run.fixation_probabilities[trial, step], probabilities,
                                                       atol=1e-12, rtol=0)
                            current = target + 1
                        self.assertTrue(np.isnan(run.belief_trajectory[trial, length + 2:]).all())
                    self.assertAlmostEqual(score.exploration_nll, nll, delta=1e-10)
                    self.assertAlmostEqual(score.accuracy_loss, accuracy, delta=1e-10)
                    self.assertEqual(score.exploration_nll, run.score.exploration_nll)
                    self.assertEqual(score.prediction_count, self.data.lengths.sum())

    def test_disabled_information_does_not_load_native_library(self):
        with patch("uncertainty.categorical.generative.information_batch_kernel", side_effect=AssertionError):
            score_model(self.data, self.geometry, self.model, _params())
            run_model(self.data, self.geometry, self.model, _params())

    def test_zero_coefficient_preserves_scores_and_trajectories(self):
        base = run_model(self.data, self.geometry, self.model, _params())
        model = replace(self.model, path_information=True)
        params = replace(_params(), beta_path_information=0.0)
        actual = run_model(self.data, self.geometry, model, params)
        for name in ("belief_trajectory", "fixation_probabilities", "value_trajectory", "uncertainty_trajectory"):
            np.testing.assert_array_equal(getattr(actual, name), getattr(base, name))
        self.assertEqual(base.score, actual.score)

    def test_noncanonical_paths_are_rejected_only_for_information(self):
        geometry = replace(self.geometry, paths=self.geometry.paths[::-1].copy())
        score_model(self.data, geometry, self.model, _params())
        with self.assertRaisesRegex(ValueError, "canonical"):
            score_model(self.data, geometry, replace(self.model, path_information=True),
                        replace(_params(), beta_path_information=1.0))

    def test_empty_data_and_zero_length_trials(self):
        for information in (False, True):
            model = replace(self.model, path_information=information)
            params = replace(_params(), beta_path_information=1.0 if information else None)
            for indices in (np.array([], dtype=int), np.array([0, 6])):
                data = replace(self.data, value_indices=self.data.value_indices[indices],
                               fixations=self.data.fixations[indices, :0], lengths=self.data.lengths[indices],
                               trial_ids=self.data.trial_ids[indices])
                run = run_model(data, self.geometry, model, params)
                self.assertEqual(run.score.exploration_nll, 0.0)
                self.assertEqual(score_model(data, self.geometry, model, params).prediction_count, 0)
                if len(indices):
                    self.assertTrue(np.isfinite(run.belief_trajectory).all())


if __name__ == "__main__":
    unittest.main()
