"""Causal sampling and full-history mixture derivatives, without fitting runs."""

from dataclasses import replace
import itertools
import unittest

import numpy as np
from scipy.special import expit, logsumexp, softmax

from uncertainty.benchmarks.belief_readout import logit_loss_gradient
from uncertainty.categorical import generative as cg
from uncertainty.categorical import latent_belief as lb
from uncertainty.task import make_geometry


class PerceptionHistoryTests(unittest.TestCase):
    def setUp(self):
        self.geometry = make_geometry(1.)
        self.config = cg.CategoricalConfig(
            value_levels=np.arange(1., 7.), prior=np.full(6, 1 / 6),
            confusion=(np.ones((6, 6)) - np.eye(6)) / 5, enabled_biases=(),
        )
        self.params = cg.CategoricalParams(.8, .1, 2., 0., 0., None, None, None, None, None)
        self.kernels = lb.prepare_observation_kernels(self.geometry, self.config, self.params)
        self.values = np.arange(14) % 6
        self.fixations = np.array([1, 7, 2])

    def sample(self, **kwargs):
        options = dict(value_indices=self.values, fixations=self.fixations, prior=self.config.prior,
                       kernels=self.kernels, particles=5, integration_seed=921, trial_id=382)
        options.update(kwargs)
        return lb.sample_perception_history(**options)

    def test_shared_kernels_use_raw_observation_geometry(self):
        normalized = lb.prepare_observation_kernels(self.geometry, replace(self.config, normalize_features=True), self.params)
        np.testing.assert_array_equal(normalized, self.kernels)
        np.testing.assert_allclose(self.kernels.sum(axis=2), 1., atol=1e-15)
        for source, node in ((0, 0), (7, 6), (1, 13), (14, 0)):
            expected = cg.observation_matrix(self.geometry.distances[source, node + 1],
                                             self.geometry.distances.max(), self.config.confusion,
                                             self.params.q_near, self.params.a_far, self.params.gamma)
            np.testing.assert_array_equal(self.kernels[source, node], expected)
        with self.assertRaisesRegex(ValueError, "forgetting"):
            lb.prepare_observation_kernels(self.geometry, replace(self.config, forgetting=True), self.params)

    def test_realized_observations_use_shared_standard_bayes(self):
        states, terminal = self.sample(return_terminal=True)
        self.assertEqual(states.shape, (3, 5, 14, 6))
        self.assertEqual(terminal.shape, (5, 14, 6))
        self.assertEqual(states.dtype, np.float64)
        uniforms = np.random.default_rng(np.random.SeedSequence([921, 382])).random((4, 5, 14))
        beliefs = np.broadcast_to(self.config.prior, (5, 14, 6)).copy()
        for update, source in enumerate(np.r_[0, self.fixations]):
            for particle in range(5):
                for node in range(14):
                    kernel = self.kernels[source, node]
                    observation = np.searchsorted(np.cumsum(kernel[:, self.values[node]]), uniforms[update, particle, node], side="right")
                    beliefs[particle, node] = cg.bayesian_update(beliefs[particle, node], observation, kernel)
            np.testing.assert_array_equal(states[update] if update < 3 else terminal, beliefs)
        np.testing.assert_allclose(states.sum(axis=3), 1., atol=1e-15)
        self.assertFalse(np.array_equal(states[0, 0], states[0, 1]))
        enumerated = cg.enumerated_update(self.config.prior, self.values[0], self.kernels[0, 0])
        self.assertFalse(np.allclose(states[0, 0, 0], enumerated))

    def test_seed_replay_trial_order_and_global_rng_independence(self):
        before = np.random.get_state()
        first = {trial: self.sample(trial_id=trial)[0] for trial in (81, 91)}
        second = {trial: self.sample(trial_id=trial)[0] for trial in (91, 81)}
        after = np.random.get_state()
        for trial in first:
            np.testing.assert_array_equal(first[trial], second[trial])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])
        self.assertFalse(np.array_equal(first[81], first[91]))
        self.assertFalse(np.array_equal(self.sample()[0], self.sample(integration_seed=922)[0]))

    def test_causal_prefix_and_optional_terminal(self):
        original, terminal = self.sample(return_terminal=True)
        changed, _ = self.sample(fixations=np.array([1, 9, 14]))
        np.testing.assert_array_equal(original[:2], changed[:2])
        self.assertFalse(np.array_equal(original[2], changed[2]))
        short, short_terminal = self.sample(fixations=np.array([1]), return_terminal=True)
        np.testing.assert_array_equal(short, original[:1])
        np.testing.assert_array_equal(short_terminal, original[1])
        no_terminal, omitted = self.sample()
        self.assertIsNone(omitted)
        np.testing.assert_array_equal(original, no_terminal)
        longer, _ = self.sample(fixations=np.r_[self.fixations, 14])
        np.testing.assert_array_equal(longer[:3], original)
        np.testing.assert_array_equal(longer[3], terminal)
        empty, center = self.sample(fixations=[], return_terminal=True)
        self.assertEqual(empty.shape, (0, 5, 14, 6))
        np.testing.assert_array_equal(center, original[0])
        empty, absent = self.sample(fixations=[])
        self.assertEqual(empty.shape, (0, 5, 14, 6))
        self.assertIsNone(absent)

    def test_exact_zero_kernel_support(self):
        kernels = np.broadcast_to(np.eye(6), (15, 14, 6, 6)).copy()
        states, terminal = self.sample(kernels=kernels, return_terminal=True)
        expected = np.eye(6)[self.values]
        np.testing.assert_array_equal(states, np.broadcast_to(expected, states.shape))
        np.testing.assert_array_equal(terminal, np.broadcast_to(expected, terminal.shape))
        # A uniform draw of exactly zero must not select a zero-mass category.
        direct, _ = lb._sample_history(self.values, np.array([1]), self.config.prior,
                                       kernels, np.zeros((1, 1, 14)))
        np.testing.assert_array_equal(direct[0, 0], expected)

    def test_small_enumeration_of_two_perception_updates(self):
        # One informative node, two equiprobable observations per update: four histories.
        kernels = np.full((15, 14, 6, 6), 1 / 6)
        kernel = np.zeros((6, 6))
        kernel[0] = [.5, .8, .2, .8, .2, .5]
        kernel[1] = 1 - kernel[0]
        kernels[:, 0] = kernel
        histories = tuple(itertools.product((0, 1), repeat=2))
        uniforms = np.full((2, 4, 14), .25)
        for particle, observations in enumerate(histories):
            uniforms[:, particle, 0] = .25 + .5 * np.asarray(observations)
        states, _ = lb._sample_history(np.zeros(14, dtype=np.int64), np.array([1, 2]),
                                       self.config.prior, kernels, uniforms)
        for particle, observations in enumerate(histories):
            belief = self.config.prior.copy()
            for step, observation in enumerate(observations):
                belief = cg.bayesian_update(belief, observation, kernel)
                np.testing.assert_array_equal(states[step, particle, 0], belief)
        logits = np.zeros((2, 4, 14))
        logits[:, :, :2] = 3 * states[:, :, 0, :2]
        policies = softmax(logits, axis=2)
        loss, nll, probability, _, ess = lb.mixture_loss_gradient(logits, np.array([1, 2]), accuracy_lambda=0.)
        joint = np.mean(policies[0, :, 0] * policies[1, :, 1])
        self.assertAlmostEqual(nll, -np.log(joint))
        self.assertEqual(loss, nll)
        np.testing.assert_allclose(probability[0], policies[0].mean(axis=0))
        weights = policies[0, :, 0] / policies[0, :, 0].sum()
        np.testing.assert_allclose(probability[1], weights @ policies[1])
        np.testing.assert_allclose(ess, [4., 1 / np.square(weights).sum()])

    def test_sampler_validation(self):
        for kwargs in (dict(particles=0), dict(integration_seed=-1), dict(trial_id=1.2),
                       dict(value_indices=np.full(14, 6)), dict(value_indices=np.zeros(14)),
                       dict(fixations=[0]), dict(fixations=[1.1]), dict(return_terminal=1),
                       dict(prior=np.zeros(6)), dict(kernels=self.kernels * 2)):
            with self.subTest(kwargs=tuple(kwargs)):
                with self.assertRaises(ValueError):
                    self.sample(**kwargs)


class MixtureGradientTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(911)
        self.logits = self.rng.normal(scale=.01, size=(3, 3, 14))
        self.targets = np.array([1, 14, 3])

    def test_nll_joint_sequence_identity_and_closed_form_gradient(self):
        for scale in (1., 60.):
            logits = self.logits * scale
            loss, nll, probability, gradient, ess = lb.mixture_loss_gradient(logits, self.targets, accuracy_lambda=0.)
            logpolicy = logits - logsumexp(logits, axis=2, keepdims=True)
            joint = logpolicy[np.arange(3), :, self.targets - 1].sum(axis=0)
            expected = np.log(3) - logsumexp(joint)
            self.assertAlmostEqual(nll, expected, places=13)
            self.assertEqual(loss, nll)
            responsibilities = softmax(joint)
            expected_gradient = np.exp(logpolicy)
            expected_gradient[np.arange(3), :, self.targets - 1] -= 1
            expected_gradient *= responsibilities[None, :, None]
            np.testing.assert_allclose(gradient, expected_gradient, atol=2e-15)
            np.testing.assert_allclose(probability.sum(axis=1), 1., atol=1e-15)
            np.testing.assert_allclose(gradient.sum(axis=2), 0., atol=2e-15)
            self.assertAlmostEqual(ess[0], 3.)

    def test_full_history_finite_difference_including_accuracy(self):
        for accuracy in (0., 2.):
            with self.subTest(accuracy=accuracy):
                _, _, _, gradient, _ = lb.mixture_loss_gradient(self.logits, self.targets, accuracy_lambda=accuracy)
                numerical = np.empty_like(gradient)
                for index in np.ndindex(self.logits.shape):
                    plus, minus = self.logits.copy(), self.logits.copy()
                    plus[index] += 1e-7
                    minus[index] -= 1e-7
                    a = lb.mixture_loss_gradient(plus, self.targets, accuracy_lambda=accuracy)[0]
                    b = lb.mixture_loss_gradient(minus, self.targets, accuracy_lambda=accuracy)[0]
                    numerical[index] = (a - b) / 2e-7
                np.testing.assert_allclose(gradient, numerical, atol=2e-7, rtol=3e-6)

    def test_filtering_differs_from_resetting_uniform_weights(self):
        logits = np.zeros((2, 2, 14))
        logits[:, 0, 0] = 5.
        logits[:, 1, 1] = 5.
        targets = np.array([1, 1])
        _, _, probability, gradient, ess = lb.mixture_loss_gradient(logits, targets, accuracy_lambda=0.)
        policies = softmax(logits, axis=2)
        unweighted = policies.mean(axis=1)
        np.testing.assert_allclose(probability[0], unweighted[0])
        self.assertGreater(probability[1, 0], unweighted[1, 0] + .3)
        self.assertLess(ess[1], 1.1)
        first_only = lb.mixture_loss_gradient(logits[:1], targets[:1], accuracy_lambda=0.)[3]
        self.assertGreater(np.max(np.abs(gradient[0] - first_only[0])), .001)

    def test_accuracy_is_evaluated_on_mixture_not_averaged_over_particles(self):
        policies = np.full((1, 2, 14), .01)
        policies[0, 0, :2] = [.75, .13]
        policies[0, 1, :2] = [.03, .85]
        loss, nll, probability, _, _ = lb.mixture_loss_gradient(np.log(policies), [1])
        expected = 2 * expit(np.log(probability[0, 1] / probability[0, 0]) / .02)
        self.assertAlmostEqual(loss - nll, expected)
        particle_average = 2 * expit(np.log(policies[0, :, 1] / policies[0, :, 0]) / .02).mean()
        self.assertGreater(abs(loss - nll - particle_average), .9)

    def test_single_or_identical_particles_match_independent_readout(self):
        for count in (1, 4):
            logits = np.repeat(self.logits[:, :1], count, axis=1)
            for accuracy in (0., 2.):
                loss, nll, probability, gradient, ess = lb.mixture_loss_gradient(logits, self.targets, accuracy_lambda=accuracy)
                expected, independent = logit_loss_gradient(logits[:, 0], self.targets, accuracy_lambda=accuracy)
                self.assertAlmostEqual(loss, 3 * expected, places=12)
                np.testing.assert_allclose(gradient, np.repeat(3 * independent[:, None] / count, count, axis=1), atol=3e-13)
                np.testing.assert_allclose(probability, softmax(logits[:, 0], axis=1), atol=1e-15)
                np.testing.assert_allclose(ess, count, atol=2e-14)
                expected_nll = -np.log(probability[np.arange(3), self.targets - 1]).sum()
                self.assertAlmostEqual(nll, expected_nll)

    def test_causal_predictions_and_future_weight_derivatives(self):
        logits = self.logits * 100
        original = lb.mixture_loss_gradient(logits, self.targets)
        changed_targets = self.targets.copy()
        changed_targets[-1] = 2
        changed = lb.mixture_loss_gradient(logits, changed_targets)
        np.testing.assert_array_equal(original[2], changed[2])
        self.assertGreater(np.max(np.abs(original[3][0] - changed[3][0])), .001)
        prefix = lb.mixture_loss_gradient(logits[:2], self.targets[:2])
        np.testing.assert_array_equal(original[2][:2], prefix[2])
        np.testing.assert_array_equal(original[4][:2], prefix[4])

    def test_particle_permutation_and_logit_shift_invariance(self):
        original = lb.mixture_loss_gradient(self.logits, self.targets)
        permutation = np.array([2, 0, 1])
        permuted = lb.mixture_loss_gradient(self.logits[:, permutation], self.targets)
        self.assertAlmostEqual(original[0], permuted[0])
        np.testing.assert_allclose(original[2], permuted[2], atol=1e-15)
        np.testing.assert_allclose(original[3][:, permutation], permuted[3], atol=1e-13)
        shifts = self.rng.normal(size=(3, 3, 1)) * 1e3
        shifted = lb.mixture_loss_gradient(self.logits + shifts, self.targets)
        self.assertAlmostEqual(original[0], shifted[0], places=10)
        np.testing.assert_allclose(original[3], shifted[3], atol=1e-10)

    def test_extreme_logits_ties_and_empty_trials(self):
        logits = self.rng.normal(size=(5, 4, 14)) * 1e4
        targets = np.array([1, 2, 3, 4, 5])
        loss, nll, probability, gradient, ess = lb.mixture_loss_gradient(logits, targets)
        self.assertTrue(np.isfinite(loss) and np.isfinite(nll))
        self.assertTrue(np.all(np.isfinite(gradient)))
        np.testing.assert_allclose(probability.sum(axis=1), 1., atol=1e-10)
        self.assertTrue(np.all(ess >= 1 - 1e-10) and np.all(ess <= 4 + 1e-10))
        self.assertTrue(np.any(probability == 0.))
        zero = np.zeros((1, 2, 14))
        result = lb.mixture_loss_gradient(zero, [1])
        self.assertAlmostEqual(result[0], np.log(14) + 1)
        self.assertAlmostEqual(result[3][0, 0, 0], (1 / 14 - 26) / 2)
        self.assertAlmostEqual(result[3][0, 0, 1], (1 / 14 + 25) / 2)
        empty = lb.mixture_loss_gradient(np.empty((0, 4, 14)), [])
        self.assertEqual(empty[:2], (0., 0.))
        self.assertEqual(empty[2].shape, (0, 14))
        self.assertEqual(empty[3].shape, (0, 4, 14))
        self.assertEqual(empty[4].shape, (0,))

    def test_validation_and_no_input_mutation(self):
        original = self.logits.copy()
        lb.mixture_loss_gradient(self.logits, self.targets)
        np.testing.assert_array_equal(self.logits, original)
        for logits, targets in ((np.zeros((2, 0, 14)), [1, 2]), (np.zeros((2, 2, 13)), [1, 2]),
                                (self.logits, [0, 1, 2]), (self.logits, [1., 2., 3.]),
                                (self.logits, [1, 2]), (self.logits * np.nan, self.targets)):
            with self.assertRaises(ValueError):
                lb.mixture_loss_gradient(logits, targets)
        for kwargs in (dict(accuracy_lambda=-1), dict(tau=0), dict(tau=np.inf)):
            with self.assertRaises(ValueError):
                lb.mixture_loss_gradient(self.logits, self.targets, **kwargs)


if __name__ == "__main__":
    unittest.main()
