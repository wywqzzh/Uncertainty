"""Causality, padding and replay checks for history-aware commitment."""
from copy import deepcopy
import unittest

import numpy as np
import torch

from scripts.descriptive.bayesian_dynamic_decision.common import BELIEF
from uncertainty.bayesian_dynamic_decision.belief import BeliefFilter
from uncertainty.bayesian_dynamic_decision.checkpoint import build_model_from_config
from uncertainty.bayesian_dynamic_decision.history import HistoryCommitmentModel
from uncertainty.bayesian_dynamic_decision.simulation import simulate_batch, simulate_trial
from uncertainty.task import make_geometry


class HistoryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(6)
        self.geometry = make_geometry(1., "bhv")
        self.values = torch.arange(42).reshape(3, 14) % 6
        self.fixations = torch.tensor([[1, 3, 7], [-1, -1, -1], [2, -1, -1]])
        self.lengths = torch.tensor([3, 0, 1])

    def model(self, leaky, adaptive=False):
        model = HistoryCommitmentModel(BeliefFilter(distances=self.geometry.distances, **deepcopy(BELIEF)),
                                       self.geometry.paths, leaky=leaky, adaptive=adaptive)
        if adaptive:
            with torch.no_grad():
                model.retention_gate.weight.normal_(std=.1)
        return model

    def test_geometry(self):
        a = 1 + np.sqrt(3) / 2
        np.testing.assert_allclose(self.geometry.coordinates[7:11], [[-a, 1.5], [-a-1, .5], [-a-1, -.5], [-a, -1.5]])
        self.assertEqual(self.geometry.distances[8, 9], 1.)
        np.testing.assert_array_equal(self.geometry.paths, make_geometry(1.).paths)
        self.assertNotEqual(self.geometry.distances[8, 9], make_geometry(1.).distances[8, 9])

    def test_step_replay_gradients_and_padding(self):
        for leaky, adaptive in ((False, False), (True, False), (True, True)):
            model = self.model(leaky, adaptive)
            fix, stop, choice, beliefs = model(self.values, self.fixations, self.lengths)
            self.assertEqual(fix.shape, (3, 3, 14))
            self.assertEqual(stop.shape, (3, 4, 2))
            for i, length in enumerate(self.lengths):
                state = None
                for t in range(int(length)+1):
                    previous = 0 if t == 0 else self.fixations[i, t-1]
                    f, s, c, state = model.decision_step(beliefs[i, t], previous, state)
                    torch.testing.assert_close(s, stop[i, t])
                    if t < length:
                        torch.testing.assert_close(f, fix[i, t])
                    else:
                        torch.testing.assert_close(c, choice[i])
            loss = model.loss(fix, stop, choice, self.fixations, self.lengths, torch.tensor([0, 1, 4]), 2.)
            loss.backward()
            for p in model.parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())
            changed = self.fixations.clone()
            changed[changed == -1] = 14
            again = model(self.values, changed, self.lengths)
            for left, right in zip((fix, stop, choice, beliefs), again):
                torch.testing.assert_close(left, right)
            loaded = self.model(leaky, adaptive)
            loaded.load_state_dict(model.state_dict())
            for left, right in zip((fix, stop, choice, beliefs), loaded(self.values, self.fixations, self.lengths)):
                torch.testing.assert_close(left, right, atol=0, rtol=0)

    def test_prefix_does_not_depend_on_future_or_endpoint(self):
        model = self.model(True)
        full = model(self.values[:1], self.fixations[:1], self.lengths[:1])
        prefix = model(self.values[:1], self.fixations[:1, :1], torch.tensor([1]))
        torch.testing.assert_close(full[0][:, :1], prefix[0])
        torch.testing.assert_close(full[1][:, :2], prefix[1])
        empty = model(self.values[:1], self.fixations[:1, :0], torch.tensor([0]))
        self.assertEqual(empty[0].shape, (1, 0, 14))
        loss = model.loss(*empty[:3], self.fixations[:1, :0], torch.tensor([0]), torch.tensor([0]), 2.)
        self.assertTrue(torch.isfinite(loss))

    def test_leak_is_convex_update(self):
        model = self.model(True)
        previous = torch.randn(2, 8, dtype=torch.float64)
        current = torch.randn_like(previous)
        torch.testing.assert_close(model.accumulate(current, previous), .5 * (current+previous))

    def test_deduplicated_action_mask_matches_replay(self):
        model = self.model(True)
        unmasked = model(self.values, self.fixations, self.lengths)
        model.exclude_repeats = True
        outputs = model(self.values, self.fixations, self.lengths)
        for a, b in zip(unmasked[1:], outputs[1:]):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        self.assertEqual(float(outputs[0][0, 1, 0]), -1e9)
        state = None
        for t in range(3):
            previous = 0 if t == 0 else self.fixations[0, t-1]
            fixation, _, _, state = model.decision_step(outputs[3][0, t], previous, state)
            torch.testing.assert_close(fixation, outputs[0][0, t])
        generated = simulate_batch(model, self.values, max_fixations=8, seed=52)
        for row, length in zip(generated["fixations"], generated["lengths"]):
            self.assertFalse(np.any(row[:max(length-1, 0)] == row[1:length]))

    def test_config_restores_adaptive_dynamics(self):
        model = self.model(True, True)
        config = {"model": {"kind": "history_commitment", "leaky": True,
                            "adaptive": True, "belief": deepcopy(BELIEF)},
                  "training": {"gamma_lambda": .01}}
        restored = build_model_from_config(config, self.geometry)
        restored.load_state_dict(model.state_dict())
        for left, right in zip(model(self.values, self.fixations, self.lengths),
                               restored(self.values, self.fixations, self.lengths)):
            torch.testing.assert_close(left, right, rtol=0, atol=0)

    def test_vectorized_simulation_replay_and_seed(self):
        model = self.model(True)
        with torch.no_grad():
            model.initial_head.bias.fill_(-20.)
        generated = simulate_batch(model, self.values, max_fixations=4, seed=12)
        again = simulate_batch(model, self.values, max_fixations=4, seed=12)
        for key in generated:
            np.testing.assert_equal(generated[key], again[key])
        self.assertTrue(generated["truncated"].all())
        replay = model(self.values, torch.tensor(generated["fixations"]), torch.tensor(generated["lengths"]))
        np.testing.assert_allclose(replay[1].softmax(-1)[..., 1].detach().numpy(),
                                   generated["stop_probabilities"], atol=1e-12)
        deterministic = simulate_batch(model, self.values, max_fixations=4, policy="deterministic")
        for i in range(3):
            single = simulate_trial(model, (self.values[i]+1).numpy(), self.geometry,
                                    max_fixations=4, policy="deterministic")
            np.testing.assert_equal(single.fixations, deterministic["fixations"][i])
            self.assertEqual(single.choice_index, deterministic["choices"][i])
        empty = simulate_batch(model, self.values, max_fixations=0)
        self.assertTrue(empty["truncated"].all())
        self.assertEqual(empty["fixations"].shape, (3, 0))

    def test_learned_depth_prior_gradients_checkpoint_and_simulation(self):
        settings = deepcopy(BELIEF)
        settings.update(prior=[[.4, .2, .1, .1, .1, .1],
                               [.2, .2, .2, .2, .1, .1],
                               [.3, .3, .1, .1, .1, .1]],
                        prior_groups=[0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2],
                        learn_prior=True)
        config = dict(model=dict(kind="history_commitment", leaky=True, exclude_repeats=True, belief=settings),
                      training=dict(gamma_lambda=.01))
        model = build_model_from_config(config, self.geometry)
        prior = model.belief.initial_prior()
        torch.testing.assert_close(prior.sum(-1), torch.ones(14, dtype=torch.float64))
        torch.testing.assert_close(prior[0], prior[1])
        self.assertFalse(torch.equal(prior[0], prior[2]))
        result = model(self.values, self.fixations, self.lengths)
        model.loss(*result[:3], self.fixations, self.lengths, torch.tensor([0, 1, 4]), 2.).backward()
        gradient = model.belief.prior_logits.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.abs().sum()), 0.)
        restored = build_model_from_config(config, self.geometry)
        restored.load_state_dict(model.state_dict())
        for a, b in zip(result, restored(self.values, self.fixations, self.lengths)):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        generated = simulate_batch(model, self.values, max_fixations=4, seed=9)
        replay = model(self.values, torch.tensor(generated["fixations"]), torch.tensor(generated["lengths"]))
        active = np.arange(5)[None] <= generated["lengths"][:, None]
        np.testing.assert_allclose(replay[1].softmax(-1)[..., 1].detach().numpy()[active],
                                   generated["stop_probabilities"][active], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
