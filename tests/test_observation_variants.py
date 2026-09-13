"""Observation replay equivalence, causal timing, and tempered-evidence checks."""

from dataclasses import replace
import unittest

import numpy as np

from uncertainty.categorical import generative as core
from uncertainty.categorical.observation_variants import (
    _tempered_update_inplace, replay_beliefs,
)
from uncertainty.task import make_geometry


class ObservationVariantTests(unittest.TestCase):
    def setUp(self):
        confusion = np.arange(1, 37, dtype=np.float64).reshape(6, 6)
        np.fill_diagonal(confusion, 0.0)
        confusion /= confusion.sum(axis=0)
        self.config = core.CategoricalConfig(
            value_levels=np.arange(1, 7, dtype=np.float64),
            prior=np.array([1, 2, 3, 4, 5, 6], dtype=np.float64) / 21,
            confusion=confusion, enabled_biases=(),
        )
        self.params = core.CategoricalParams(
            q_near=0.78, a_far=0.16, gamma=1.3,
            beta_value=0.8, beta_uncertainty=-0.2,
            beta_distance=None, beta_side=None, beta_switch=None,
            beta_class=None, beta_tree=None,
        )
        self.geometry = make_geometry(1.0)
        self.data = self.make_data([[], [1, 3, 1, 1, 14], [2], [1, 4, 1, 2]])

    def make_data(self, sequences):
        width = max((len(sequence) for sequence in sequences), default=0)
        fixations = np.full((len(sequences), width), -1, dtype=np.int64)
        for row, sequence in enumerate(sequences):
            fixations[row, :len(sequence)] = sequence
        return core.CategoricalData(
            value_indices=np.tile(np.arange(14) % 6, (len(sequences), 1)),
            fixations=fixations, lengths=np.array([len(sequence) for sequence in sequences]),
            trial_ids=np.arange(len(sequences)) + 91,
        )

    def replay(self, variant="O0", strength=1.0, data=None, config=None, params=None):
        return replay_beliefs(
            self.data if data is None else data, self.geometry,
            self.config if config is None else config,
            self.params if params is None else params, variant, strength,
        )

    def kernels(self, config=None, params=None):
        config = self.config if config is None else config
        params = self.params if params is None else params
        kernels = np.empty((15, 14, 6, 6), dtype=np.float64)
        core._fill_observation_kernels(self.geometry.distances, config.confusion,
                                       core._pack_params(config, params), kernels)
        return kernels

    def assert_matches_core(self, replay, data=None, config=None, params=None):
        data = self.data if data is None else data
        reference = core.run_model(data, self.geometry,
                                   self.config if config is None else config,
                                   self.params if params is None else params)
        for actual, trajectory in (
            (replay.beliefs, reference.belief_trajectory),
            (replay.means, reference.value_trajectory),
            (replay.entropy, reference.uncertainty_trajectory),
        ):
            expected = np.concatenate([trajectory[row, 1:length + 1]
                                       for row, length in enumerate(data.lengths)])
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        terminal = reference.belief_trajectory[np.arange(data.trial_count), data.lengths + 1]
        np.testing.assert_allclose(replay.terminal_beliefs, terminal, rtol=0, atol=1e-12)

    def test_original_and_all_nested_endpoints_match_current_replay(self):
        for normalized in (False, True):
            config = replace(self.config, normalize_features=normalized)
            for variant, strength in (("O0", 0), ("O0", 1), ("Oc", 1),
                                      ("Op", 1), ("Oconf", 0), ("Orep", 0)):
                with self.subTest(normalized=normalized, variant=variant, strength=strength):
                    replay = self.replay(variant, strength, config=config)
                    self.assert_matches_core(replay, config=config)

    def test_shapes_dtypes_trial_major_current_and_empty_terminal(self):
        replay = self.replay()
        self.assertEqual(replay.beliefs.shape, (10, 14, 6))
        self.assertEqual(replay.means.shape, (10, 14))
        self.assertEqual(replay.entropy.shape, (10, 14))
        self.assertEqual(replay.terminal_beliefs.shape, (4, 14, 6))
        np.testing.assert_array_equal(replay.current, [0, 1, 3, 1, 1, 0, 0, 1, 4, 1])
        self.assertEqual(replay.current.dtype, np.int64)
        for array in (replay.beliefs, replay.means, replay.entropy, replay.terminal_beliefs):
            self.assertEqual(array.dtype, np.float64)
            self.assertTrue(array.flags.c_contiguous)
        np.testing.assert_array_equal(replay.terminal_beliefs[0], replay.beliefs[0])
        self.assertFalse(np.shares_memory(replay.terminal_beliefs, replay.beliefs))

    def test_all_empty_trials_and_zero_trials(self):
        for sequences in ([[], []], []):
            with self.subTest(sequences=sequences):
                replay = self.replay(data=self.make_data(sequences))
                self.assertEqual(replay.beliefs.shape, (0, 14, 6))
                self.assertEqual(replay.means.shape, (0, 14))
                self.assertEqual(replay.entropy.shape, (0, 14))
                self.assertEqual(replay.current.shape, (0,))
                self.assertEqual(replay.terminal_beliefs.shape, (len(sequences), 14, 6))
                self.assertTrue(np.isfinite(replay.terminal_beliefs).all())

    def test_center_mixture_changes_only_center_kernel(self):
        data = self.make_data([[1]])
        kernels = self.kernels()
        for strength in (0.0, 0.4, 1.0):
            with self.subTest(strength=strength):
                replay = self.replay("Oc", strength, data=data)
                expected_center = np.stack([
                    core.enumerated_update(self.config.prior, int(data.value_indices[0, node]),
                                           strength * kernels[0, node] + (1 - strength) / 6)
                    for node in range(14)
                ])
                expected_terminal = np.stack([
                    core.enumerated_update(expected_center[node], int(data.value_indices[0, node]),
                                           kernels[1, node])
                    for node in range(14)
                ])
                np.testing.assert_allclose(replay.beliefs[0], expected_center, rtol=0, atol=1e-14)
                np.testing.assert_allclose(replay.terminal_beliefs[0], expected_terminal, rtol=0, atol=1e-14)
                if strength == 0:
                    np.testing.assert_allclose(replay.beliefs[0], np.tile(self.config.prior, (14, 1)),
                                               rtol=0, atol=1e-14)

    def test_peripheral_mixture_leaves_center_and_direct_fixation_unchanged(self):
        data = self.make_data([[1, 3]])
        original = self.replay(data=data)
        kernels = self.kernels()
        for strength in (0.0, 0.3, 1.0):
            with self.subTest(strength=strength):
                replay = self.replay("Op", strength, data=data)
                np.testing.assert_array_equal(replay.beliefs[0], original.beliefs[0])
                for step, fixation in enumerate((1, 3)):
                    before = replay.beliefs[step]
                    after = replay.beliefs[step + 1] if step == 0 else replay.terminal_beliefs[0]
                    expected = np.stack([
                        core.enumerated_update(
                            before[node], int(data.value_indices[0, node]),
                            kernels[fixation, node] if node == fixation - 1
                            else strength * kernels[fixation, node] + (1 - strength) / 6,
                        ) for node in range(14)
                    ])
                    np.testing.assert_allclose(after, expected, rtol=0, atol=1e-14)
                    if strength == 0:
                        peripheral = np.arange(14) != fixation - 1
                        np.testing.assert_allclose(after[peripheral], before[peripheral], rtol=0, atol=1e-14)
                np.testing.assert_array_equal(replay.beliefs[1, 0], original.beliefs[1, 0])

    def test_confusion_variant_matches_cloned_core_config_without_changing_diagonal(self):
        uniform_wrong = (np.ones((6, 6)) - np.eye(6)) / 5
        for strength in (0.0, 0.35, 1.0):
            with self.subTest(strength=strength):
                config = replace(self.config, confusion=(1 - strength) * self.config.confusion
                                 + strength * uniform_wrong)
                replay = self.replay("Oconf", strength)
                self.assert_matches_core(replay, config=config)
                np.testing.assert_allclose(np.diagonal(self.kernels(config), axis1=2, axis2=3),
                                           np.diagonal(self.kernels(), axis1=2, axis2=3), rtol=0, atol=1e-15)
                np.testing.assert_allclose(self.kernels(config).sum(axis=2), 1, rtol=0, atol=1e-14)
        self.assertGreater(np.max(np.abs(self.replay("Oconf", 1).beliefs - self.replay().beliefs)), 1e-5)

    def test_repetition_is_hand_weighted_posterior_not_tempered_observation_weights(self):
        belief = np.array([0.05, 0.1, 0.2, 0.15, 0.3, 0.2])
        kernel = self.kernels()[1, 0]
        alpha = 0.25
        branches = belief[None, :] * kernel ** alpha
        branches /= branches.sum(axis=1, keepdims=True)
        expected = kernel[:, 0] @ branches
        actual = belief.copy()
        _tempered_update_inplace(actual, 0, kernel, alpha, np.empty(6), np.empty(6))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
        wrong_weights = kernel[:, 0] ** alpha
        wrong_weights /= wrong_weights.sum()
        self.assertGreater(np.max(np.abs(actual - wrong_weights @ branches)), 1e-3)

    def test_repetition_counts_before_update_excludes_center_and_only_tempers_direct_node(self):
        data = self.make_data([[1, 3, 1, 1, 14]])
        replay = self.replay("Orep", 2.0, data=data)
        original = self.replay(data=data)
        np.testing.assert_array_equal(replay.beliefs[:3], original.beliefs[:3])
        kernels = self.kernels()
        for step, previous_visits in ((2, 1), (3, 2)):
            before = replay.beliefs[step]
            after = replay.beliefs[step + 1]
            branches = before[0][None, :] * kernels[1, 0] ** (1 / (1 + 2 * previous_visits))
            branches /= branches.sum(axis=1, keepdims=True)
            expected_direct = kernels[1, 0, :, 0] @ branches
            np.testing.assert_allclose(after[0], expected_direct, rtol=0, atol=1e-14)
            for node in range(1, 14):
                expected = core.enumerated_update(before[node], int(data.value_indices[0, node]), kernels[1, node])
                np.testing.assert_allclose(after[node], expected, rtol=0, atol=1e-14)
        self.assertGreater(np.max(np.abs(replay.beliefs[3, 0] - original.beliefs[3, 0])), 1e-4)

    def test_repetition_without_direct_revisits_is_original_even_after_many_peripheral_updates(self):
        data = self.make_data([[1, 3, 7, 2, 5, 11], [14], []])
        self.assert_matches_core(self.replay("Orep", 10, data=data), data=data)

    def test_trials_reset_and_future_targets_and_terminal_labels_do_not_leak(self):
        data = self.make_data([[1, 3, 1, 7], [1, 3, 14], [1, 3, 1, 7]])
        for variant, strength in (("O0", 1), ("Oc", 0.3), ("Op", 0.4), ("Oconf", 0.7), ("Orep", 10)):
            with self.subTest(variant=variant):
                replay = self.replay(variant, strength, data=data)
                np.testing.assert_array_equal(replay.beliefs[:3], replay.beliefs[4:7])
                np.testing.assert_array_equal(replay.beliefs[:4], replay.beliefs[7:])
                np.testing.assert_array_equal(replay.terminal_beliefs[0], replay.terminal_beliefs[2])
                changed = replace(data, chosen_paths=self.geometry.paths[[0, 4, 7]])
                changed_replay = self.replay(variant, strength, data=changed)
                for actual, expected in zip(changed_replay, replay):
                    np.testing.assert_array_equal(actual, expected)

    def test_no_mutation_or_policy_parameter_dependence(self):
        config_arrays = (self.config.prior, self.config.confusion, self.config.value_levels)
        data_arrays = (self.data.value_indices, self.data.fixations, self.data.lengths, self.data.trial_ids)
        arrays = (*config_arrays, *data_arrays, self.geometry.distances)
        before = [array.copy() for array in arrays]
        for variant in ("O0", "Oc", "Op", "Oconf", "Orep"):
            with self.subTest(variant=variant):
                first = self.replay(variant, 0.6)
                second = self.replay(variant, 0.6, params=replace(self.params, beta_value=9, beta_uncertainty=8))
                for actual, expected in zip(first, second):
                    np.testing.assert_array_equal(actual, expected)
        for actual, expected in zip(arrays, before):
            np.testing.assert_array_equal(actual, expected)

    def test_all_variants_are_finite_normalized_and_respond_to_observation_parameters(self):
        for variant in ("O0", "Oc", "Op", "Oconf", "Orep"):
            with self.subTest(variant=variant):
                replay = self.replay(variant, 0.6)
                for belief in (replay.beliefs, replay.terminal_beliefs):
                    self.assertTrue(np.isfinite(belief).all())
                    self.assertTrue((belief >= 0).all())
                    np.testing.assert_allclose(belief.sum(axis=-1), 1, rtol=0, atol=1e-14)
                self.assertTrue(((replay.means >= 1) & (replay.means <= 6)).all())
                self.assertTrue(((replay.entropy >= 0) & (replay.entropy <= 1)).all())
                for params in (replace(self.params, q_near=0.65), replace(self.params, a_far=0.4),
                               replace(self.params, gamma=2.0)):
                    changed = self.replay(variant, 0.6, params=params)
                    self.assertGreater(np.max(np.abs(changed.beliefs - replay.beliefs)), 1e-5)

    def test_tempered_log_update_preserves_zeros_and_tiny_support(self):
        belief = np.array([0.0, 1e-300, 0.0, 0.0, 0.0, 1.0])
        kernel = np.eye(6)
        actual = belief.copy()
        _tempered_update_inplace(actual, 1, kernel, 1 / 11, np.empty(6), np.empty(6))
        np.testing.assert_array_equal(actual, [0, 1, 0, 0, 0, 0])
        with self.assertRaisesRegex(ValueError, "zero predictive"):
            _tempered_update_inplace(np.array([0., 0., 0., 0., 0., 1.]), 1, kernel,
                                      1 / 11, np.empty(6), np.empty(6))
        params = replace(self.params, q_near=1.0, a_far=1.0)
        self.assert_matches_core(self.replay("Orep", 10, params=params), params=params)

    def test_invalid_variant_strength_forgetting_and_observation_parameters_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "variant"):
            self.replay("OC")
        for variant in ("O0", "Oc", "Op", "Oconf", "Orep"):
            upper = 10 if variant == "Orep" else 1
            for strength in (-0.001, upper + 0.001, np.inf, np.nan, [0.5], None):
                with self.subTest(variant=variant, strength=strength):
                    with self.assertRaisesRegex(ValueError, "strength"):
                        self.replay(variant, strength)
            with self.assertRaisesRegex(ValueError, "forgetting"):
                self.replay(variant, config=replace(self.config, forgetting=True),
                            params=replace(self.params, retention=1.0))
        for params in (replace(self.params, q_near=-0.1), replace(self.params, a_far=1.1),
                       replace(self.params, gamma=np.nan)):
            with self.assertRaises(ValueError):
                self.replay(params=params)


if __name__ == "__main__":
    unittest.main()
