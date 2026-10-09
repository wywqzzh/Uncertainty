"""Posterior shape, causal sequence memory and path-policy mixture checks."""
from copy import deepcopy
import unittest

import numpy as np
import torch

from scripts.descriptive.bayesian_dynamic_decision.common import BELIEF
from uncertainty.bayesian_dynamic_decision.belief import BeliefFilter
from uncertainty.bayesian_dynamic_decision.checkpoint import build_model_from_config
from uncertainty.bayesian_dynamic_decision.memory import PosteriorCommitmentModel, RecurrentCommitmentModel
from uncertainty.bayesian_dynamic_decision.simulation import simulate_batch, simulate_trial
from uncertainty.task import make_geometry


class SequenceMemoryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(32)
        self.geometry = make_geometry(1., "bhv")
        self.values = torch.arange(42).reshape(3, 14) % 6
        self.fixations = torch.tensor([[1, 3, 7], [-1, -1, -1], [2, -1, -1]])
        self.lengths = torch.tensor([3, 0, 1])

    def model(self, kind):
        belief = BeliefFilter(distances=self.geometry.distances, **deepcopy(BELIEF))
        if kind == "posterior":
            return PosteriorCommitmentModel(belief, self.geometry.paths)
        return RecurrentCommitmentModel(belief, self.geometry.paths, plan_attention=kind == "plan",
                                        residual=kind in ("residual", "separate"), independent_stop=kind == "separate")

    def test_shapes_gradients_padding_and_single_step(self):
        for kind in ("posterior", "recurrent", "plan", "residual", "separate"):
            model = self.model(kind)
            output = model(self.values, self.fixations, self.lengths)
            self.assertEqual([tuple(x.shape) for x in output], [(3, 3, 14), (3, 4, 2), (3, 8), (3, 4, 14, 6)])
            for i, length in enumerate(self.lengths):
                state = None
                for t in range(int(length)+1):
                    previous = 0 if t == 0 else self.fixations[i, t-1]
                    f, s, c, state = model.decision_step(output[3][i, t], previous, state)
                    torch.testing.assert_close(s, output[1][i, t], atol=1e-12, rtol=1e-12)
                    if t < length:
                        torch.testing.assert_close(f, output[0][i, t], atol=1e-12, rtol=1e-12)
                    else:
                        torch.testing.assert_close(c, output[2][i], atol=1e-12, rtol=1e-12)
            loss = model.loss(*output[:3], self.fixations, self.lengths, torch.tensor([0, 1, 4]), 2.)
            loss.backward()
            for name, parameter in model.named_parameters():
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            padding = self.fixations.clone()
            padding[padding == -1] = 14
            for a, b in zip(output, model(self.values, padding, self.lengths)):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            empty = model(self.values[:1], self.fixations[:1, :0], torch.tensor([0]))
            self.assertEqual(tuple(empty[0].shape), (1, 0, 14))
            self.assertTrue(torch.isfinite(model.loss(*empty[:3], self.fixations[:1, :0], torch.tensor([0]), torch.tensor([0]), 2.)))

    def test_prefix_is_causal_and_checkpoint_roundtrip(self):
        for kind in ("posterior", "recurrent", "plan", "residual", "separate"):
            model = self.model(kind)
            full = model(self.values[:1], self.fixations[:1], self.lengths[:1])
            prefix = model(self.values[:1], self.fixations[:1, :2], torch.tensor([2]))
            torch.testing.assert_close(full[0][:, :2], prefix[0], atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(full[1][:, :3], prefix[1], atol=1e-12, rtol=1e-12)
            config = dict(model=dict(kind="posterior_commitment" if kind == "posterior" else "recurrent_commitment",
                                     plan_attention=kind == "plan", residual=kind in ("residual", "separate"),
                                     independent_stop=kind == "separate", belief=deepcopy(BELIEF)), training=dict(gamma_lambda=.01))
            restored = build_model_from_config(config, self.geometry)
            restored.load_state_dict(model.state_dict())
            for a, b in zip(full, restored(self.values[:1], self.fixations[:1], self.lengths[:1])):
                torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_path_mixture_manual_probability_and_gradients(self):
        model = self.model("plan")
        features = torch.randn(2, 80, dtype=torch.float64)
        hidden = torch.randn(2, 16, dtype=torch.float64)
        evidence = torch.randn(2, 8, dtype=torch.float64, requires_grad=True)
        previous = torch.tensor([1, 7])
        logits = model.mask_repeats(model.fixation_head(model.fixation_encoder(torch.cat((features, hidden), -1))), previous)
        global_policy = logits.softmax(-1)
        conditional = logits[:, None].masked_fill(~model.path_mask, -1e9).softmax(-1)
        planned = (evidence.softmax(-1)[..., None]*conditional).sum(1)
        weight = model.raw_plan_weight.sigmoid()
        expected = (1-weight)*global_policy + weight*planned
        actual = model.fixation_logits(features, hidden, evidence, previous).softmax(-1)
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        (-actual[0, 2].log()).backward()
        self.assertGreater(float(evidence.grad.abs().sum()), 0.)
        self.assertGreater(float(model.raw_plan_weight.grad.abs()), 0.)

    def test_simulation_seed_replay_and_cap(self):
        for kind in ("posterior", "recurrent", "plan", "residual", "separate"):
            model = self.model(kind)
            with torch.no_grad():
                model.initial_head.bias.fill_(-30.)
                if kind == "separate":
                    model.stop_head[-1].bias.fill_(-30.)
            generated = simulate_batch(model, self.values, max_fixations=4, seed=2)
            again = simulate_batch(model, self.values, max_fixations=4, seed=2)
            for key in generated:
                np.testing.assert_equal(generated[key], again[key])
            self.assertTrue(generated["truncated"].all())
            replay = model(self.values, torch.tensor(generated["fixations"]), torch.tensor(generated["lengths"]))
            np.testing.assert_allclose(replay[1].softmax(-1)[..., 1].detach().numpy(), generated["stop_probabilities"], atol=1e-12)
            deterministic = simulate_batch(model, self.values[:1], max_fixations=4, policy="deterministic")
            single = simulate_trial(model, (self.values[0]+1).numpy(), self.geometry, max_fixations=4, policy="deterministic")
            np.testing.assert_equal(single.fixations, deterministic["fixations"][0])
            self.assertEqual(single.choice_index, deterministic["choices"][0])
            empty = simulate_batch(model, self.values, max_fixations=0)
            self.assertTrue(empty["truncated"].all())

    def test_independent_stop_does_not_follow_common_choice_shift(self):
        model = self.model("separate")
        before = model(self.values, self.fixations, self.lengths)
        with torch.no_grad():
            model.initial_head.bias.add_(50.)
        after = model(self.values, self.fixations, self.lengths)
        torch.testing.assert_close(before[1], after[1], atol=0, rtol=0)
        torch.testing.assert_close(before[2].softmax(-1), after[2].softmax(-1), atol=1e-12, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
