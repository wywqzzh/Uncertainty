"""Exact local information, autograd, and integration with causal belief replay."""

from copy import deepcopy
import os
from pathlib import Path
import unittest

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import yaml

from uncertainty.categorical.path_information import node_path_joint_probabilities, path_mutual_information
from uncertainty.differentiable import BeliefFilter, CategoricalModel, TrialTensors
from uncertainty.differentiable.path_information import PathInformation
from uncertainty.task import make_geometry, prepare_trials


ROOT = Path(__file__).resolve().parents[1]


def build_model(config, geometry):
    settings = config['model']
    belief = BeliefFilter(distances=geometry.distances, **settings['belief'])
    information = PathInformation(geometry.paths, settings['belief']['value_levels'],
                                  **settings['path_information'])
    return CategoricalModel(belief, 'mlp', path_information=information)


def entropy(probabilities):
    positive = probabilities[probabilities > 0]
    return -(positive * np.log(positive)).sum()


class PathInformationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(81)
        self.geometry = make_geometry(1.)
        self.module = PathInformation(self.geometry.paths, range(1, 7), "both")
        self.beliefs = torch.randn(3, 14, 6, dtype=torch.float64).softmax(-1)
        self.kernel = torch.full((6, 6), .04, dtype=torch.float64)
        self.kernel.fill_diagonal_(.8)

    def test_joint_matches_reference_including_ties_and_sparse_support(self):
        sparse = torch.nn.functional.one_hot(torch.arange(14) % 6, 6).double()
        sparse[:3] = self.beliefs[0, :3]
        tied = torch.zeros(14, 6, dtype=torch.float64)
        tied[:, 0] = 1.
        asymmetric = tied.clone()
        asymmetric[[6, 7, 10], 0] = 0.
        asymmetric[[6, 7, 10], 5] = 1.
        beliefs = torch.cat((self.beliefs, sparse[None], tied[None], asymmetric[None]))
        actual = self.module.node_path_joint(beliefs)
        reference = np.stack([node_path_joint_probabilities(b.numpy(), self.geometry.paths) for b in beliefs])
        np.testing.assert_allclose(actual.numpy(), reference, atol=1e-12, rtol=1e-10)
        torch.testing.assert_close(actual.sum(-1), beliefs)
        torch.testing.assert_close(actual.sum(-2), actual[:, :1].sum(-2).expand(-1, 14, -1))

    def test_shortcuts_match_explicit_six_observation_updates(self):
        b = self.beliefs[0].numpy()
        k = self.kernel.numpy()
        mask = self.geometry.path_mask[:, 1:]
        values = np.arange(1., 7.)
        prior_paths = node_path_joint_probabilities(b, self.geometry.paths)[0].sum(0)
        expected_voi = np.full(14, -(mask @ (b @ values)).max())
        expected_ig = np.full(14, entropy(prior_paths))
        for node in range(14):
            for observation in range(6):
                probability = b[node] @ k[observation]
                posterior = b.copy()
                posterior[node] = b[node] * k[observation] / probability
                expected_voi[node] += probability * (mask @ (posterior @ values)).max()
                paths = node_path_joint_probabilities(posterior, self.geometry.paths)[0].sum(0)
                expected_ig[node] -= probability * entropy(paths)
        actual = self.module(self.beliefs[:1], self.kernel)[0].numpy()
        np.testing.assert_allclose(actual, np.r_[expected_voi, expected_ig], atol=1e-12)

    def test_information_limits_and_zero_probability_gradients(self):
        no_information = torch.full((6, 6), 1/6, dtype=torch.float64)
        torch.testing.assert_close(self.module(self.beliefs, no_information), torch.zeros(3, 28, dtype=torch.float64), atol=1e-12, rtol=0)
        perfect = self.module(self.beliefs, torch.eye(6, dtype=torch.float64))
        reference = np.stack([path_mutual_information(b.numpy(), self.geometry.paths) for b in self.beliefs])
        np.testing.assert_allclose(perfect[:, 14:].numpy() / np.log(8), reference, atol=1e-12)
        noisy = self.module(self.beliefs, self.kernel)
        self.assertTrue((noisy >= -1e-12).all())
        self.assertTrue((noisy[:, 14:] <= perfect[:, 14:] + 1e-12).all())
        known = torch.nn.functional.one_hot(torch.arange(14) % 6, 6).double()[None].requires_grad_()
        output = self.module(known, torch.eye(6, dtype=torch.float64))
        torch.testing.assert_close(output, torch.zeros_like(output), atol=1e-12, rtol=0)
        self.assertTrue(torch.isfinite(torch.autograd.grad(output.sum(), known)[0]).all())

    def test_gradients_match_finite_differences(self):
        logits = torch.randn(1, 14, 6, dtype=torch.float64, requires_grad=True)
        accuracy = torch.tensor(.79, dtype=torch.float64, requires_grad=True)
        eye = torch.eye(6, dtype=torch.float64)
        def function(x, q):
            kernel = q * eye + (1-q) * (1-eye) / 5
            return self.module(x.softmax(-1), kernel)
        self.assertTrue(torch.autograd.gradcheck(function, (logits, accuracy),
                                                eps=1e-6, atol=1e-7, rtol=1e-4, fast_mode=True))

    def test_chunks_and_left_right_permutation(self):
        expected = self.module(self.beliefs, self.kernel)
        self.module.chunk_size = 1
        torch.testing.assert_close(self.module(self.beliefs, self.kernel), expected, atol=1e-12, rtol=1e-10)
        permutation = torch.tensor([1, 0, 4, 5, 2, 3, 10, 11, 12, 13, 6, 7, 8, 9])
        actual = self.module(self.beliefs[:, permutation], self.kernel)
        torch.testing.assert_close(actual, torch.cat((expected[:, permutation], expected[:, 14+permutation]), -1))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_cuda_deterministic_forward_and_backward_match_cpu(self):
        deterministic = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            cpu = self.beliefs.clone().requires_grad_()
            expected = self.module(cpu, self.kernel)
            expected_gradient = torch.autograd.grad(expected.sum(), cpu)[0]
            gpu = self.beliefs.cuda().requires_grad_()
            actual = deepcopy(self.module).cuda()(gpu, self.kernel.cuda())
            gradient = torch.autograd.grad(actual.sum(), gpu)[0]
            torch.testing.assert_close(actual.cpu(), expected, atol=1e-12, rtol=1e-10)
            torch.testing.assert_close(gradient.cpu(), expected_gradient, atol=1e-10, rtol=1e-8)
        finally:
            torch.use_deterministic_algorithms(deterministic)

    def test_model_masks_causality_restore_and_joint_gradients(self):
        config = yaml.safe_load((ROOT / "tests/fixtures/differentiable.yaml").read_text())
        config["model"]["belief"]["initial"] = dict(q_near=.81, a_far=.15, gamma=2.1)
        rng = np.random.default_rng(321)
        trials = prepare_trials([
            dict(trial_id=i, node_values=rng.integers(1, 7, 14), fixation_seq=sequence,
                 chosen_path=self.geometry.paths[i], optimal_path=self.geometry.paths[0])
            for i, sequence in enumerate(([1, 3, 7], [2], []))
        ], self.geometry)
        batch = TrialTensors.from_trials(trials, self.geometry, range(1, 7))
        for mode in ("voi", "ig", "both"):
            config["model"]["path_information"] = dict(mode=mode, chunk_size=128)
            model = build_model(config, self.geometry)
            def forward(values=batch):
                return model(values.value_indices, values.fixations, values.lengths)
            def loss(values=batch):
                eyes, choices, _ = forward(values)
                return model.loss(eyes, choices, values.fixations, values.lengths, values.choices, 4/3)
            original = forward()
            parameters = tuple(model.parameters())
            expected = loss()
            gradients = torch.autograd.grad(expected, parameters)
            self.assertTrue(all(g.isfinite().all() for g in gradients))
            padded = deepcopy(batch)
            padded.fixations = torch.cat((batch.fixations, torch.full((3, 2), -999)), 1)
            torch.testing.assert_close(loss(padded), expected, atol=1e-12, rtol=1e-10)
            for actual, target in zip(torch.autograd.grad(loss(padded), parameters), gradients):
                torch.testing.assert_close(actual, target, atol=1e-10, rtol=1e-8)
            changed = deepcopy(batch)
            changed.fixations[0, 1:] = torch.tensor([6, 14])
            torch.testing.assert_close(original[0][0, :2], forward(changed)[0][0, :2])
            state = {key: value.detach().numpy().copy() for key, value in model.state_dict().items()}
            restored = build_model(config, self.geometry)
            restored.load_state_dict({key: torch.from_numpy(value) for key, value in state.items()})
            for before, after in zip(original, restored(batch.value_indices, batch.fixations, batch.lengths)):
                torch.testing.assert_close(before, after)
            # Feature-only objective verifies that all three observation parameters
            # receive gradients through the new features, independently of old inputs.
            weights = torch.linspace(.2, 1., model.path_information.output_size)
            def feature_loss():
                beliefs = forward()[2]
                return (model.path_information(beliefs[:, 0], model.belief.foveal_kernel()) * weights).sum()
            observation_parameters = (model.belief.q_near, model.belief.a_far, model.belief.log_gamma)
            analytic = torch.autograd.grad(feature_loss(), observation_parameters)
            for parameter, target in zip(observation_parameters, analytic):
                start = parameter.item()
                with torch.no_grad():
                    parameter.fill_(start + 1e-6)
                plus = feature_loss().item()
                with torch.no_grad():
                    parameter.fill_(start - 1e-6)
                minus = feature_loss().item()
                with torch.no_grad():
                    parameter.fill_(start)
                self.assertGreater(abs(target.item()), 1e-9)
                np.testing.assert_allclose(target.item(), (plus-minus)/2e-6, atol=1e-7, rtol=1e-4)

    def test_joint_loss_gradients_at_observation_boundaries(self):
        config = yaml.safe_load((ROOT / "tests/fixtures/differentiable.yaml").read_text())
        config["model"]["path_information"] = dict(mode="both", chunk_size=128)
        values = torch.stack((torch.arange(14) % 6, torch.zeros(14, dtype=torch.long)))
        fixations = torch.tensor([[1, 3], [-999, -999]])
        lengths = torch.tensor([2, 0])
        for initial in (dict(q_near=1., a_far=1., gamma=100.),
                        dict(q_near=1., a_far=0., gamma=4.),
                        dict(q_near=.9, a_far=0., gamma=.05)):
            config["model"]["belief"]["initial"] = initial
            model = build_model(config, self.geometry)
            eyes, choices, _ = model(values, fixations, lengths)
            loss = model.loss(eyes, choices, fixations, lengths, torch.tensor([0, 4]), 1.)
            self.assertTrue(torch.isfinite(loss))
            gradients = torch.autograd.grad(loss, tuple(model.parameters()))
            self.assertTrue(all(gradient.isfinite().all() for gradient in gradients))


if __name__ == "__main__":
    unittest.main()
