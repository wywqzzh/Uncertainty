"""Exact enumeration, differentiability and causal replay of observation planning."""
from copy import deepcopy
import unittest

import numpy as np
import torch

from scripts.descriptive.bayesian_dynamic_decision.common import BELIEF
from uncertainty.bayesian_dynamic_decision.belief import BeliefFilter
from uncertainty.bayesian_dynamic_decision.planning import ObservationValueModel
from uncertainty.bayesian_dynamic_decision.utility import PathUtilityModel
from uncertainty.bayesian_dynamic_decision.simulation import simulate_batch
from uncertainty.task import make_geometry


class PlanningTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(8)
        self.geometry = make_geometry(1., "bhv")

    def model(self, horizon=2, mlp=False):
        belief = BeliefFilter(distances=self.geometry.distances, **deepcopy(BELIEF))
        if horizon <= 0:
            return PathUtilityModel(belief, self.geometry, attention=horizon == -1)
        return ObservationValueModel(belief, self.geometry, horizon=horizon, fixation_mlp=mlp)

    def exhaustive(self, model, b, previous, depth):
        """Slow independent recursion over targets and observation-conditioned beliefs."""
        path = (b @ model.belief.value_levels) @ model.path_mask.double().T
        path = path + model.path_bias - model.path_bias.mean()
        if depth == 0:
            return path.max()
        kernel = model.belief.foveal_kernel()
        actions = []
        for node in range(14):
            if node + 1 == previous:
                actions.append(b.new_tensor(-torch.inf))
                continue
            value = -model.costs()[previous, node]
            for observation in range(6):
                joint = b[node] * kernel[observation]
                probability = joint.sum()
                if probability > 0:
                    after = b.clone()
                    after[node] = joint / probability
                    value = value + probability * self.exhaustive(model, after, node+1, depth-1)
            actions.append(value)
        actions = torch.stack(actions)
        return actions if depth == model.horizon else torch.maximum(path.max(), actions.max())

    def test_one_and_two_step_values_match_brute_force(self):
        b = torch.rand(14, 6, dtype=torch.float64)
        b /= b.sum(-1, keepdim=True)
        with torch.no_grad():
            for depth in (1, 2):
                model = self.model(depth)
                model.path_bias.normal_(std=.2)
                _, looks = model.action_values(b[None], torch.tensor([3]))
                torch.testing.assert_close(looks[0], self.exhaustive(model, b, 3, depth), atol=1e-12, rtol=1e-12)

    def test_no_information_means_only_cost_and_positive_stop_margin(self):
        model = self.model()
        b = torch.nn.functional.one_hot(torch.arange(14) % 6, 6).double()[None]
        path, looks = model.action_values(b, torch.tensor([0]))
        torch.testing.assert_close(looks, path.max(-1).values[:, None] - model.costs()[0])
        _, stop, _, _ = model.decision_step(b, 0)
        self.assertGreater(float(stop[0, 1]), 0.)

    def test_lookahead_gradients_match_finite_differences(self):
        model = self.model(2)
        b = torch.rand(1, 14, 6, dtype=torch.float64)
        b = (b / b.sum(-1, keepdim=True)).requires_grad_()
        previous = torch.tensor([0])
        self.assertTrue(torch.autograd.gradcheck(
            lambda belief: model.action_values(belief, previous)[1], (b,),
            eps=1e-6, atol=1e-5, rtol=1e-4))

    def test_gradients_padding_zero_trial_and_step_replay(self):
        values = torch.arange(42).reshape(3, 14) % 6
        fixations = torch.tensor([[1, 3, 7], [-1, -1, -1], [2, -1, -1]])
        lengths = torch.tensor([3, 0, 1])
        for horizon, mlp in ((1, False), (2, False), (2, True), (0, True), (-1, True)):
            model = self.model(horizon, mlp)
            outputs = model(values, fixations, lengths)
            self.assertEqual(outputs[0].shape, (3, 3, 14))
            self.assertEqual(outputs[1].shape, (3, 4, 2))
            for i, length in enumerate(lengths):
                state = None
                for t in range(int(length)+1):
                    previous = 0 if t == 0 else fixations[i, t-1]
                    f, s, c, state = model.decision_step(outputs[3][i, t], previous, state)
                    torch.testing.assert_close(s, outputs[1][i, t])
                    if t < length:
                        torch.testing.assert_close(f, outputs[0][i, t])
                    else:
                        torch.testing.assert_close(c, outputs[2][i])
            loss = model.loss(*outputs[:3], fixations, lengths, torch.tensor([0, 2, 4]), 2.)
            loss.backward()
            for name, parameter in model.named_parameters():
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            changed = fixations.masked_fill(fixations == -1, 14)
            for a, b in zip(outputs, model(values, changed, lengths)):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            prefix = model(values[:1], fixations[:1, :1], torch.tensor([1]))
            torch.testing.assert_close(prefix[1], outputs[1][:1, :2])
            empty = model(values[:1], fixations[:1, :0], torch.tensor([0]))
            self.assertTrue(torch.isfinite(model.loss(*empty[:3], fixations[:1, :0], torch.tensor([0]), torch.tensor([0]), 2.)))
            restored = self.model(horizon, mlp)
            restored.load_state_dict(model.state_dict())
            for a, b in zip(outputs, restored(values, fixations, lengths)):
                torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_simulation_seed_cap_and_replay(self):
        model = self.model(2, True)
        values = torch.arange(42).reshape(3, 14) % 6
        first = simulate_batch(model, values, max_fixations=4, seed=123)
        second = simulate_batch(model, values, max_fixations=4, seed=123)
        for key in first:
            np.testing.assert_equal(first[key], second[key])
        for row, length in zip(first["fixations"], first["lengths"]):
            self.assertFalse(np.any(row[:max(length-1, 0)] == row[1:length]))
        replay = model(values, torch.tensor(first["fixations"]), torch.tensor(first["lengths"]))
        active = np.arange(5)[None] <= first["lengths"][:, None]
        np.testing.assert_allclose(replay[1].softmax(-1)[..., 1].detach().numpy()[active],
                                   first["stop_probabilities"][active], atol=1e-12)
        zero = simulate_batch(model, values, max_fixations=0)
        self.assertTrue((zero["lengths"] == 0).all())

    def test_certainty_equivalent_matches_joint_reward_enumeration(self):
        model = self.model(0)
        b = torch.rand(14, 6, dtype=torch.float64)
        b /= b.sum(-1, keepdim=True)
        values = model.belief.value_levels
        reward = values[:, None, None] + values[None, :, None] + values[None, None, :]
        risk = torch.nn.functional.softplus(model.raw_risk)
        scores = model.utilities(b)
        for index, path in enumerate(self.geometry.paths - 1):
            probability = torch.einsum('a,b,c->abc', *b[path])
            expected = -(probability * (-risk*reward).exp()).sum().log()/risk
            torch.testing.assert_close(scores[index], expected)
        known = torch.nn.functional.one_hot(torch.arange(14) % 6, 6).double()
        expected = (known @ values) @ model.path_mask.T
        torch.testing.assert_close(model.utilities(known), expected)
        with torch.no_grad():
            model.raw_risk.add_(1.)
        self.assertTrue((model.utilities(b) <= scores).all())

    def test_attention_uses_coverage_not_number_of_revisits(self):
        model = self.model(-1)
        b = torch.full((1, 14, 6), 1/6, dtype=torch.float64)
        counts = torch.zeros(1, 14, dtype=torch.float64)
        counts[:, [0, 2, 6]] = 1.
        previous = torch.tensor([7])
        torch.testing.assert_close(model.utilities(b, previous, counts),
                                   model.utilities(b, previous, counts*10), rtol=0, atol=0)
        values = torch.arange(28).reshape(2, 14) % 6
        generated = simulate_batch(model, values, max_fixations=4, seed=9)
        replay = model(values, torch.tensor(generated["fixations"]), torch.tensor(generated["lengths"]))
        active = np.arange(5)[None] <= generated["lengths"][:, None]
        np.testing.assert_allclose(replay[1].softmax(-1)[..., 1].detach().numpy()[active],
                                   generated["stop_probabilities"][active], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
