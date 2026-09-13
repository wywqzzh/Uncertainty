"""Numerical, representation, and shared-policy checks for fixed-belief readouts."""

from dataclasses import replace
import unittest

import numpy as np
from scipy.special import logsumexp

from uncertainty.benchmarks import belief_readout as br
from uncertainty.categorical import generative as cg
from uncertainty.task import make_geometry

try:
    import torch
except ImportError:
    torch = None


class ReadoutFixture(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(382)
        self.geometry = make_geometry(1.)
        self.belief = self.rng.dirichlet(np.ones(6), size=(6, 14))
        self.means = self.belief @ np.arange(1., 7.)
        self.entropy = -(self.belief * np.log(self.belief)).sum(axis=2) / np.log(6.)
        self.current = np.array([0, 1, 7, 0, 14, 7])
        self.targets = np.array([1, 14, 3, 8, 7, 2])
        self.config = cg.CategoricalConfig(
            value_levels=np.arange(1., 7.), prior=np.full(6, 1 / 6),
            confusion=(np.ones((6, 6)) - np.eye(6)) / 5,
            enabled_biases=cg._BIAS_ORDER,
        )
        self.biases, self.bias_names = br.categorical_bias_features(self.geometry, self.config)
        self.center = br.fit_interaction_center(self.means, self.entropy, self.geometry.paths)

    def prepare(self, kind, **kwargs):
        options = dict(bias_features=self.biases, current=self.current,
                       paths=self.geometry.paths, interaction_center=self.center)
        options.update(kwargs)
        return br.prepare_readout(kind, self.means, self.entropy, **options)


class BeliefReadoutTests(ReadoutFixture):
    def test_shared_bias_matches_real_categorical_logits_raw_and_normalized(self):
        self.assertEqual(self.biases.shape, (15, 14, 12))
        self.assertEqual(self.bias_names, tuple(cg._parameter_names[i] for i in cg._bias_parameter_indices))
        for normalized in (False, True):
            config = replace(self.config, normalize_features=normalized)
            biases, names = br.categorical_bias_features(self.geometry, config)
            packed = np.zeros(len(cg._parameter_names))
            packed[cg._parameter_index.beta_value] = .7
            packed[cg._parameter_index.beta_uncertainty] = -.3
            coefficients = self.rng.normal(size=12)
            packed[list(cg._bias_parameter_indices)] = coefficients
            distances, tree, transform = cg._prepare_policy_features(self.geometry, config)
            means = np.repeat(self.means[:1], 15, axis=0)
            entropy = np.repeat(self.entropy[:1], 15, axis=0)
            prepared = br.prepare_readout("R0", means, entropy, bias_features=biases,
                                          current=np.arange(15))
            theta = np.r_[.7 * transform[1], -.3, coefficients]
            actual = br.readout_logits(theta, prepared)
            expected = np.empty_like(actual)
            for current in range(15):
                cg._fill_policy_logits(
                    means[current], entropy[current], np.zeros(14), False, current,
                    distances, tree, self.geometry.descendants, self.geometry.ancestors,
                    self.geometry.same_level, self.geometry.side,
                    np.sign(self.geometry.coordinates[:, 1]), self.geometry.node_class,
                    cg._pack_biases(config), packed, expected[current], transform,
                )
            np.testing.assert_allclose(actual - .7 * transform[0] * transform[1], expected, atol=2e-15)
            expected_prob = np.exp(expected - logsumexp(expected, axis=1, keepdims=True))
            np.testing.assert_allclose(br.readout_probabilities(theta, prepared), expected_prob, atol=2e-15)
            self.assertEqual(names, self.bias_names)
        disabled, _ = br.categorical_bias_features(self.geometry, replace(self.config, enabled_biases=()))
        np.testing.assert_array_equal(disabled, 0.)

    def test_hinges_path_advantage_and_training_center(self):
        np.testing.assert_allclose(br.hinge_basis([0., 1 / 3, 2 / 3, 1.]),
                                   [[0, 0, 0], [1 / 3, 0, 0], [2 / 3, 1 / 3, 0], [1, 2 / 3, 1 / 3]])
        means = np.full((1, 14), 1.)
        means[0, [0, 2, 6]] = 6.
        margin = br.path_advantage(means, self.geometry.paths)
        self.assertEqual(margin[0, 0], 15.)
        self.assertEqual(margin[0, 1], -15.)
        self.assertTrue(np.all(np.abs(margin) <= 15))
        prepared = self.prepare("R3")
        h = br.hinge_basis(self.entropy)
        m = br.hinge_basis((br.path_advantage(self.means, self.geometry.paths) + 15) / 30)
        np.testing.assert_allclose(self.center[0], h.mean(axis=(0, 1)))
        np.testing.assert_allclose(self.center[1], m.mean(axis=(0, 1)))
        expected = ((h - self.center[0])[..., :, None] * (m - self.center[1])[..., None, :]).reshape(6, 14, 9)
        np.testing.assert_allclose(prepared.features[..., 9:], expected)
        changed = br.prepare_readout("R3", self.means[:2], self.entropy[:2] * .5,
                                     bias_features=self.biases, current=self.current[:2],
                                     paths=self.geometry.paths, interaction_center=self.center)
        np.testing.assert_array_equal(changed.interaction_center, self.center)
        with self.assertRaisesRegex(ValueError, "training A"):
            self.prepare("R3", interaction_center=None)

    def test_all_non_neural_analytic_gradients(self):
        for kind in ("R0", "R1", "R2", "R3", "R4"):
            prepared = self.prepare(kind)
            theta = self.rng.normal(scale=.003, size=prepared.parameter_count)
            for accuracy in (0., 2.):
                with self.subTest(kind=kind, accuracy=accuracy):
                    loss, gradient = br.readout_loss_gradient(theta, prepared, self.targets,
                                                             regularization=.03, accuracy_lambda=accuracy)
                    numerical = np.empty_like(theta)
                    for i in range(theta.size):
                        plus, minus = theta.copy(), theta.copy()
                        plus[i] += 1e-7
                        minus[i] -= 1e-7
                        a = br.readout_loss_gradient(plus, prepared, self.targets,
                                                     regularization=.03, accuracy_lambda=accuracy)[0]
                        b = br.readout_loss_gradient(minus, prepared, self.targets,
                                                     regularization=.03, accuracy_lambda=accuracy)[0]
                        numerical[i] = (a - b) / 2e-7
                    self.assertTrue(np.isfinite(loss))
                    np.testing.assert_allclose(gradient, numerical, atol=1e-7, rtol=3e-6)

    def test_bias_indexing_mapping_and_regularization(self):
        for kind in ("R0", "R1", "R2", "R3", "R4"):
            prepared = self.prepare(kind)
            theta = self.rng.normal(size=prepared.parameter_count)
            explicit = self.prepare(kind, bias_features=self.biases[self.current], current=None)
            indexed = self.prepare(kind, current=None, bias_indices=self.current)
            mapping = self.prepare(kind, bias_features=dict(zip(self.bias_names, self.biases.transpose(2, 0, 1))))
            base, base_grad = br.readout_loss_gradient(theta, prepared, self.targets)
            for other in (explicit, indexed, mapping):
                loss, grad = br.readout_loss_gradient(theta, other, self.targets)
                self.assertAlmostEqual(loss, base)
                np.testing.assert_allclose(grad, base_grad, atol=1e-14)
            loss, grad = br.readout_loss_gradient(theta, prepared, self.targets, regularization=.3)
            size = prepared.readout_size
            if kind == "R0":
                self.assertEqual(loss, base)
                np.testing.assert_array_equal(grad, base_grad)
            else:
                self.assertAlmostEqual(loss - base, .3 * np.mean(theta[:size] ** 2))
                np.testing.assert_allclose(grad[:size] - base_grad[:size], .6 * theta[:size] / size, atol=1e-15)
            np.testing.assert_array_equal(grad[size:], base_grad[size:])

    def test_stable_probabilities_zero_weights_loss_and_tie_convention(self):
        for kind in ("R0", "R1", "R2", "R3", "R4"):
            prepared = self.prepare(kind)
            zero = np.zeros(prepared.parameter_count)
            probability = br.readout_probabilities(zero, prepared)
            np.testing.assert_allclose(probability, 1 / 14)
            self.assertAlmostEqual(br.readout_loss_gradient(zero, prepared, self.targets)[0], np.log(14) + 1)
            huge = self.rng.normal(size=prepared.parameter_count) * 1e4
            probability = br.readout_probabilities(huge, prepared)
            np.testing.assert_allclose(probability.sum(axis=1), 1.)
            self.assertTrue(np.isfinite(br.readout_loss_gradient(huge, prepared, self.targets)[0]))
        logits = self.rng.normal(size=(6, 14))
        base, gradient = br.logit_loss_gradient(logits, self.targets)
        shifted, shifted_gradient = br.logit_loss_gradient(logits + 1e5, self.targets)
        self.assertAlmostEqual(base, shifted, places=10)
        np.testing.assert_allclose(gradient, shifted_gradient, atol=1e-11)
        _, tied = br.logit_loss_gradient(np.zeros((1, 14)), np.array([1]))
        self.assertAlmostEqual(tied[0, 1], 1 / 14 + 25)
        self.assertAlmostEqual(tied[0, 0], 1 / 14 - 1 - 25)

    def test_prediction_and_node_permutation(self):
        permutation = self.rng.permutation(14)
        inverse = np.argsort(permutation)
        input_permutation = np.r_[permutation, permutation + 14]
        row_order = np.array([4, 0, 5, 2, 1, 3])
        for kind in ("R0", "R1", "R2", "R3", "R4"):
            prepared = self.prepare(kind)
            theta = self.rng.normal(scale=.03, size=prepared.parameter_count)
            renamed = br.prepare_readout(
                kind, self.means[:, permutation], self.entropy[:, permutation],
                bias_features=self.biases[:, permutation], bias_indices=self.current,
                paths=inverse[self.geometry.paths - 1] + 1, interaction_center=self.center,
            )
            renamed_theta = theta.copy()
            if kind == "R4":
                renamed_theta[:392] = theta[:392].reshape(28, 14)[input_permutation][:, permutation].ravel()
                renamed_theta[392:406] = theta[392:406][permutation]
            np.testing.assert_allclose(br.readout_logits(renamed_theta, renamed),
                                       br.readout_logits(theta, prepared)[:, permutation], atol=2e-15)
            loss = br.readout_loss_gradient(theta, prepared, self.targets)[0]
            self.assertAlmostEqual(loss, br.readout_loss_gradient(renamed_theta, renamed, inverse[self.targets - 1] + 1)[0])
            reordered = br.prepare_readout(
                kind, self.means[row_order], self.entropy[row_order], bias_features=self.biases,
                current=self.current[row_order], paths=self.geometry.paths, interaction_center=self.center,
            )
            other, gradient = br.readout_loss_gradient(theta, reordered, self.targets[row_order])
            self.assertAlmostEqual(loss, other)
            np.testing.assert_allclose(gradient, br.readout_loss_gradient(theta, prepared, self.targets)[1], atol=1e-14)

    def test_local_and_competition_structure(self):
        means = np.full((1, 14), 3.)
        entropy = np.full((1, 14), .5)
        changed = means.copy()
        changed[0, 6] = 6.
        differences = {}
        for kind in ("R0", "R2"):
            pair = [br.prepare_readout(kind, values, entropy, bias_features=self.biases,
                                      current=np.array([0]), paths=self.geometry.paths)
                    for values in (means, changed)]
            theta = np.zeros(pair[0].parameter_count)
            theta[0 if kind == "R0" else 6] = 1.
            differences[kind] = [np.diff(br.readout_logits(theta, p)[0, :2])[0] for p in pair]
        self.assertEqual(*differences["R0"])
        self.assertNotEqual(*differences["R2"])

    def test_nonlinear_and_global_readouts_embed_raw_r0(self):
        baseline = self.prepare("R0")
        theta0 = np.r_[.8, -.2, self.rng.normal(size=12)]
        expected = br.readout_logits(theta0, baseline)
        for kind in ("R1", "R2", "R3", "R4"):
            prepared = self.prepare(kind)
            theta = np.zeros(prepared.parameter_count)
            theta[prepared.readout_size:] = theta0[2:]
            if kind == "R4":
                matrix = theta[:392].reshape(28, 14)
                matrix[np.arange(14), np.arange(14)] = 6 * theta0[0]
                matrix[14 + np.arange(14), np.arange(14)] = theta0[1]
            else:
                theta[0] = 6 * theta0[0]
                theta[3] = theta0[1]
            np.testing.assert_allclose(br.readout_logits(theta, prepared), expected, atol=2e-15)

    def test_rank_selection_only_drops_unsupported_local_directions(self):
        features = self.rng.normal(size=(6, 14, 3))
        np.testing.assert_array_equal(br.independent_feature_columns(features), np.arange(3))
        deficient = np.concatenate((features, features[..., :1], np.ones((6, 14, 1))), axis=2)
        columns = br.independent_feature_columns(deficient)
        self.assertEqual(columns.size, 3)
        self.assertNotIn(4, columns)
        self.assertEqual(br.independent_feature_columns(np.full((6, 14, 2), .1)).size, 0)
        prepared = self.prepare("R3")
        columns = br.independent_feature_columns(prepared.features)
        reduced = self.prepare("R3", columns=columns)
        weights = self.rng.normal(size=reduced.parameter_count)
        full = np.zeros(prepared.parameter_count)
        full[columns] = weights[:columns.size]
        full[prepared.readout_size:] = weights[columns.size:]
        np.testing.assert_allclose(br.readout_logits(weights, reduced), br.readout_logits(full, prepared))

    def test_input_validation(self):
        for kwargs in (dict(current=np.full(6, 15)), dict(current=np.full(6, .5)),
                       dict(bias_features=np.zeros((6, 14, 12))), dict(bias_indices=self.current),
                       dict(bias_features=np.full((15, 14, 12), np.nan))):
            with self.assertRaises(ValueError):
                self.prepare("R0", **kwargs)
        with self.assertRaises(ValueError):
            br.path_advantage(self.means, self.geometry.paths - 1)
        for target in (np.zeros(6, dtype=int), np.full(6, 15), np.ones(6)):
            with self.assertRaises(ValueError):
                br.logit_loss_gradient(np.zeros((6, 14)), target)
        for kwargs in (dict(tau=0), dict(accuracy_lambda=-1), dict(regularization=np.nan)):
            prepared = self.prepare("R0")
            with self.assertRaises(ValueError):
                br.readout_loss_gradient(np.zeros(prepared.parameter_count), prepared, self.targets, **kwargs)
        with self.assertRaises(ValueError):
            br.network_inputs("B1", belief=self.belief * 2)


@unittest.skipIf(torch is None, "torch is optional; use the BayesianBrain environment for neural checks")
class TorchReadoutTests(ReadoutFixture):
    def test_neural_shapes_counts_inputs_and_gradients(self):
        for kind, count in (("R5", 702), ("B0", 702), ("B1", 707), ("B2", 1598), ("B3", 1605)):
            torch.manual_seed(19)
            network = br.make_network(kind)
            self.assertEqual(sum(p.numel() for p in network.parameters()), count)
            self.assertTrue(all(p.dtype == torch.float64 for p in network.parameters()))
            inputs = br.network_inputs(kind, self.means, self.entropy, self.belief)
            expected = (self.belief.reshape(6, 84) if kind in ("B1", "B2")
                        else np.concatenate((self.means / 6, self.entropy), axis=1))
            np.testing.assert_array_equal(inputs, expected)
            weights = torch.tensor(self.rng.normal(scale=.01, size=12), requires_grad=True)
            tensor_inputs = torch.tensor(inputs)
            tensor_biases = torch.tensor(self.biases)
            logits = br.torch_readout_logits(network, tensor_inputs, weights, tensor_biases, torch.tensor(self.current))
            explicit = br.torch_readout_logits(network, tensor_inputs, weights, tensor_biases[self.current])
            torch.testing.assert_close(logits, explicit)
            logits.retain_grad()
            loss = br.torch_readout_loss(logits, torch.tensor(self.targets))
            expected_loss, expected_gradient = br.logit_loss_gradient(logits.detach().numpy(), self.targets)
            self.assertAlmostEqual(loss.item(), expected_loss, places=13)
            loss.backward()
            np.testing.assert_allclose(logits.grad.numpy(), expected_gradient, atol=1e-13)
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in network.parameters()))
            self.assertTrue(torch.isfinite(weights.grad).all())

    def test_neural_regularizer_excludes_shared_bias(self):
        torch.manual_seed(71)
        network = br.make_network("B0")
        weights = torch.tensor(self.rng.normal(size=12), requires_grad=True)
        logits = br.torch_readout_logits(network, torch.tensor(br.network_inputs("B0", self.means, self.entropy)),
                                         weights, torch.tensor(self.biases), torch.tensor(self.current))
        parameters = tuple(network.parameters())
        targets = torch.tensor(self.targets)
        base = br.torch_readout_loss(logits, targets)
        loss = br.torch_readout_loss(logits, targets, regularization=.3, new_parameters=parameters)
        size = sum(p.numel() for p in parameters)
        expected = .3 * sum(p.square().sum() for p in parameters) / size
        self.assertAlmostEqual((loss - base).item(), expected.item())
        base_grad = torch.autograd.grad(base, (*parameters, weights), retain_graph=True)
        reg_grad = torch.autograd.grad(loss, (*parameters, weights))
        for p, g0, g1 in zip(parameters, base_grad, reg_grad):
            torch.testing.assert_close(g1 - g0, .6 * p / size)
        torch.testing.assert_close(base_grad[-1], reg_grad[-1])
        with self.assertRaises(ValueError):
            br.torch_readout_loss(logits, targets, regularization=.3)

    def test_torch_numpy_match_at_ties_and_large_offsets(self):
        for values in (np.zeros((6, 14)), self.rng.normal(size=(6, 14)) + 1e6):
            for accuracy in (0., 2.):
                logits = torch.tensor(values, requires_grad=True)
                loss = br.torch_readout_loss(logits, torch.tensor(self.targets), accuracy_lambda=accuracy)
                loss.backward()
                expected, gradient = br.logit_loss_gradient(values, self.targets, accuracy_lambda=accuracy)
                self.assertAlmostEqual(loss.item(), expected, places=11)
                np.testing.assert_allclose(logits.grad.numpy(), gradient, atol=1e-13)

    def test_neural_parameter_finite_differences_and_seed_replay(self):
        torch.manual_seed(819)
        network = br.make_network("B1")
        torch.manual_seed(819)
        replay = br.make_network("B1")
        for first, second in zip(network.parameters(), replay.parameters()):
            torch.testing.assert_close(first, second, rtol=0., atol=0.)
        inputs = torch.tensor(br.network_inputs("B1", belief=self.belief))
        weights = torch.zeros(12, dtype=torch.float64, requires_grad=True)

        def objective():
            logits = br.torch_readout_logits(network, inputs, weights, torch.tensor(self.biases),
                                             torch.tensor(self.current))
            return br.torch_readout_loss(logits, torch.tensor(self.targets),
                                         new_parameters=network.parameters(), regularization=.03)

        parameters = (*network.parameters(), weights)
        gradients = torch.autograd.grad(objective(), parameters)
        for parameter, gradient in zip(parameters, gradients):
            for index in (0, parameter.numel() - 1):
                with torch.no_grad():
                    flat = parameter.view(-1)
                    original = flat[index].item()
                    flat[index] = original + 1e-6
                    plus = objective().item()
                    flat[index] = original - 1e-6
                    minus = objective().item()
                    flat[index] = original
                self.assertAlmostEqual(gradient.reshape(-1)[index].item(), (plus - minus) / 2e-6, places=7)


if __name__ == "__main__":
    unittest.main()
