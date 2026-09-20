"""Bayesian dynamic decision path-information tests."""

from copy import deepcopy
from itertools import product
from pathlib import Path
import unittest

import numpy as np
import torch
import yaml

from uncertainty.bayesian_dynamic_decision import BeliefFilter, CategoricalModel, TrialTensors
from uncertainty.bayesian_dynamic_decision.path_information import PathInformation
from uncertainty.task import make_geometry, prepare_trials


ROOT = Path(__file__).resolve().parents[1]


def entropy(probabilities):
    positive = probabilities[probabilities > 0]
    return -(positive * np.log(positive)).sum()


def enumerated_joint(beliefs, paths):
    supports = [np.flatnonzero(row > 0) for row in beliefs]
    joint = np.zeros((14, 6, 8), dtype=float)
    for values in product(*supports):
        probability = np.prod([beliefs[node, value] for node, value in enumerate(values)])
        scores = np.array([sum(values[node - 1] + 1 for node in path) for path in paths])
        winners = np.flatnonzero(scores == scores.max())
        share = probability / len(winners)
        for node, value in enumerate(values):
            joint[node, value, winners] += share
    return joint


def deterministic_joint(values, paths):
    scores = np.array([sum(values[node - 1] for node in path) for path in paths])
    winners = np.flatnonzero(scores == scores.max())
    joint = np.zeros((14, 6, 8), dtype=float)
    for node, value in enumerate(values.astype(int) - 1):
        joint[node, value, winners] = 1 / len(winners)
    return joint


def build_model(config, geometry):
    settings = config["model"]
    belief = BeliefFilter(distances=geometry.distances, **settings["belief"])
    information = PathInformation(geometry.paths, settings["belief"]["value_levels"],
                                  **settings["path_information"])
    return CategoricalModel(belief, "mlp", geometry=geometry, path_information=information)


class PathInformationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(81)
        self.geometry = make_geometry(1.)
        self.module = PathInformation(self.geometry.paths, range(1, 7), "both")
        self.beliefs = torch.randn(3, 14, 6, dtype=torch.float64).softmax(-1)
        self.kernel = torch.full((6, 6), .04, dtype=torch.float64)
        self.kernel.fill_diagonal_(.8)

    def test_node_path_joint_matches_sparse_enumeration_and_deterministic_ties(self):
        sparse = torch.zeros(14, 6, dtype=torch.float64)
        sparse[:, 0] = 1.
        sparse[0] = torch.tensor([.25, .75, 0., 0., 0., 0.], dtype=torch.float64)
        sparse[5] = torch.tensor([0., 0., .40, .60, 0., 0.], dtype=torch.float64)
        sparse[9] = torch.tensor([0., .70, 0., 0., .30, 0.], dtype=torch.float64)
        sparse = sparse / sparse.sum(-1, keepdim=True)
        actual = self.module.node_path_joint(sparse[None])[0].numpy()
        reference = enumerated_joint(sparse.numpy(), self.geometry.paths)
        np.testing.assert_allclose(actual, reference, atol=1e-12, rtol=1e-10)
        np.testing.assert_allclose(actual.sum(-1), sparse.numpy(), atol=1e-12)
        np.testing.assert_allclose(actual.sum(1), actual[:1].sum(1).repeat(14, axis=0), atol=1e-12)

        values = np.ones(14)
        expected = deterministic_joint(values, self.geometry.paths)
        one_hot = torch.nn.functional.one_hot(torch.zeros(14, dtype=torch.long), 6).double()
        np.testing.assert_allclose(self.module.node_path_joint(one_hot[None])[0].numpy(), expected, atol=1e-12)

    def test_shortcuts_match_explicit_six_observation_updates(self):
        beliefs = self.beliefs[0].detach().numpy()
        kernel = self.kernel.numpy()
        mask = self.geometry.path_mask[:, 1:]
        values = np.arange(1., 7.)
        prior_paths = self.module.node_path_joint(self.beliefs[:1])[0, 0].sum(0).numpy()
        expected_voi = np.full(14, -(mask @ (beliefs @ values)).max())
        expected_ig = np.full(14, entropy(prior_paths))
        for node in range(14):
            for observation in range(6):
                probability = beliefs[node] @ kernel[observation]
                posterior = beliefs.copy()
                posterior[node] = beliefs[node] * kernel[observation] / probability
                expected_voi[node] += probability * (mask @ (posterior @ values)).max()
                paths = self.module.node_path_joint(torch.from_numpy(posterior)[None])[0, 0].sum(0).numpy()
                expected_ig[node] -= probability * entropy(paths)
        actual = self.module(self.beliefs[:1], self.kernel)[0].numpy()
        np.testing.assert_allclose(actual, np.r_[expected_voi, expected_ig], atol=1e-12)

    def test_information_limits_chunks_permutation_and_gradients(self):
        no_information = torch.full((6, 6), 1 / 6, dtype=torch.float64)
        torch.testing.assert_close(self.module(self.beliefs, no_information), torch.zeros(3, 28, dtype=torch.float64), atol=1e-12, rtol=0)
        noisy = self.module(self.beliefs, self.kernel)
        perfect = self.module(self.beliefs, torch.eye(6, dtype=torch.float64))
        self.assertTrue((noisy >= -1e-12).all())
        self.assertTrue((noisy[:, 14:] <= perfect[:, 14:] + 1e-12).all())

        expected = self.module(self.beliefs, self.kernel)
        self.module.chunk_size = 1
        torch.testing.assert_close(self.module(self.beliefs, self.kernel), expected, atol=1e-12, rtol=1e-10)
        permutation = torch.tensor([1, 0, 4, 5, 2, 3, 10, 11, 12, 13, 6, 7, 8, 9])
        actual = self.module(self.beliefs[:, permutation], self.kernel)
        torch.testing.assert_close(actual, torch.cat((expected[:, permutation], expected[:, 14 + permutation]), -1))

        logits = torch.randn(1, 14, 6, dtype=torch.float64, requires_grad=True)
        accuracy = torch.tensor(.79, dtype=torch.float64, requires_grad=True)
        eye = torch.eye(6, dtype=torch.float64)
        def function(x, q):
            kernel = q * eye + (1 - q) * (1 - eye) / 5
            return self.module(x.softmax(-1), kernel)
        self.assertTrue(torch.autograd.gradcheck(function, (logits, accuracy), eps=1e-6, atol=1e-7, rtol=1e-4, fast_mode=True))

    def test_model_integration_masks_causality_restore_and_joint_gradients(self):
        config = yaml.safe_load((ROOT / "tests/fixtures/bayesian_dynamic_decision.yaml").read_text())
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
                fixations, stops, choices, _ = forward(values)
                return model.loss(fixations, stops, choices, values.fixations, values.lengths, values.choices, 4 / 3)
            original = forward()
            parameters = tuple(model.parameters())
            expected = loss()
            gradients = torch.autograd.grad(expected, parameters)
            self.assertTrue(all(gradient.isfinite().all() for gradient in gradients))

            padded = deepcopy(batch)
            padded.fixations = torch.cat((batch.fixations, torch.full((3, 2), -999)), 1)
            torch.testing.assert_close(loss(padded), expected, atol=1e-12, rtol=1e-10)
            for actual, target in zip(torch.autograd.grad(loss(padded), parameters), gradients):
                torch.testing.assert_close(actual, target, atol=1e-10, rtol=1e-8)

            changed = deepcopy(batch)
            changed.fixations[0, 1:] = torch.tensor([6, 14])
            torch.testing.assert_close(original[0][0, :2], forward(changed)[0][0, :2])
            restored = build_model(config, self.geometry)
            restored.load_state_dict(model.state_dict())
            for before, after in zip(original, restored(batch.value_indices, batch.fixations, batch.lengths)):
                torch.testing.assert_close(before, after)

    def test_joint_loss_gradients_at_observation_boundaries(self):
        config = yaml.safe_load((ROOT / "tests/fixtures/bayesian_dynamic_decision.yaml").read_text())
        config["model"]["path_information"] = dict(mode="both", chunk_size=128)
        values = torch.stack((torch.arange(14) % 6, torch.zeros(14, dtype=torch.long)))
        fixations = torch.tensor([[1, 3], [-999, -999]])
        lengths = torch.tensor([2, 0])
        for initial in (dict(q_near=1., a_far=1., gamma=100.),
                        dict(q_near=1., a_far=0., gamma=4.),
                        dict(q_near=.9, a_far=0., gamma=.05)):
            config["model"]["belief"]["initial"] = initial
            model = build_model(config, self.geometry)
            fixation_logits, stop_logits, choices, _ = model(values, fixations, lengths)
            loss = model.loss(fixation_logits, stop_logits, choices, fixations, lengths, torch.tensor([0, 4]), 1.)
            self.assertTrue(torch.isfinite(loss))
            gradients = torch.autograd.grad(loss, tuple(model.parameters()))
            self.assertTrue(all(gradient.isfinite().all() for gradient in gradients))


if __name__ == "__main__":
    unittest.main()
