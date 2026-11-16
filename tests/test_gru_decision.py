"""Causality, likelihood, recurrence and closed-loop tests for the pure GRU."""

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from uncertainty.gru_decision import GRUDecisionModel, TrialTensors, simulate_batch
from uncertainty.gru_decision.data import encode_inputs
from scripts.descriptive.gru_decision.common import SCHEMA, load_checkpoint, save_checkpoint


class GRUDecisionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(4)
        self.config = dict(hidden_size=12, num_layers=2, head_size=8, dropout=0.)
        self.model = GRUDecisionModel(**self.config).double().eval()
        self.batch = TrialTensors(
            torch.randint(0, 6, (3, 14)),
            torch.tensor([[1, 3, 7], [2, -1, -1], [-1, -1, -1]]),
            torch.tensor([3, 1, 0]), torch.tensor([0, 4, 1]), torch.tensor([0, 1, 0]))

    def forward_batch(self, batch=None):
        b = self.batch if batch is None else batch
        return self.model(b.value_indices, b.fixations, b.lengths, b.conditions)

    def test_default_parameter_count(self):
        model = GRUDecisionModel()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 774552)

    def test_input_is_reward_position_condition(self):
        previous = torch.tensor([[0, 2], [0, 3], [0, 1]])
        encoded = encode_inputs(self.batch.value_indices, previous, self.batch.conditions, 5)
        self.assertEqual(encoded.shape, (3, 2, 104))
        torch.testing.assert_close(encoded[:, 0, :84], encoded[:, 1, :84])
        torch.testing.assert_close(encoded[:, 0, 84:99].argmax(-1), torch.zeros(3, dtype=torch.long))
        torch.testing.assert_close(encoded[:, 0, 99:].argmax(-1), self.batch.conditions)

    def test_shapes(self):
        f, s, c = self.forward_batch()
        self.assertEqual(f.shape, (3, 3, 14))
        self.assertEqual(s.shape, (3, 4, 2))
        self.assertEqual(c.shape, (3, 8))

    def test_padding_changes_do_not_affect_outputs_or_loss(self):
        b = self.batch
        changed = b.select(slice(None))
        changed.fixations = b.fixations.clone()
        mask = torch.arange(3)[None] >= b.lengths[:, None]
        changed.fixations[mask] = 999
        original = self.forward_batch()
        alternate = self.forward_batch(changed)
        for expected, actual in zip(original, alternate):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(self.model.loss(original, b, [2., 1.]),
                                   self.model.loss(alternate, changed, [2., 1.]))

    def test_no_future_fixation_or_length_leak(self):
        b = self.batch.select(slice(0, 1))
        f, s, _ = self.forward_batch(b)
        altered = b.select(slice(None))
        altered.fixations = torch.tensor([[1, 5, 11]])
        af, astop, _ = self.forward_batch(altered)
        torch.testing.assert_close(f[:, :2], af[:, :2], rtol=0, atol=0)
        torch.testing.assert_close(s[:, :2], astop[:, :2], rtol=0, atol=0)
        altered.lengths = torch.tensor([1])
        _, shorter, _ = self.forward_batch(altered)
        torch.testing.assert_close(s[:, :2], shorter[:, :2], rtol=0, atol=0)

    def test_step_equals_sequence_and_terminal_choice(self):
        b = self.batch
        f, s, c = self.forward_batch()
        hidden = None
        previous = torch.zeros(3, dtype=torch.long)
        for time in range(4):
            sf, ss, sc, hidden = self.model.step(b.value_indices, previous, b.conditions, hidden)
            active = b.lengths >= time
            continuing = b.lengths > time
            torch.testing.assert_close(ss[active], s[active, time], atol=1e-12, rtol=1e-12)
            if time < 3:
                torch.testing.assert_close(sf[continuing], f[continuing, time], atol=1e-12, rtol=1e-12)
            ended = b.lengths == time
            torch.testing.assert_close(sc[ended], c[ended], atol=1e-12, rtol=1e-12)
            if time < 3:
                previous = b.fixations[:, time].clamp_min(0)

    def test_zero_fixations(self):
        b = self.batch.select(slice(2, 3))
        b.fixations = b.fixations[:, :0]
        f, s, c = self.forward_batch(b)
        parts = self.model.loss_parts((f, s, c), b, [0.])
        self.assertEqual(f.shape, (1, 0, 14))
        self.assertEqual(s.shape, (1, 1, 2))
        self.assertEqual(float(parts["fixation"]), 0.)
        self.assertTrue(torch.isfinite(sum(parts.values())))
        sum(parts.values()).backward()

    def test_loss_by_hand_and_equal_condition_weight(self):
        b = self.batch
        logits = (torch.zeros(3, 3, 14), torch.zeros(3, 4, 2), torch.zeros(3, 8))
        parts = self.model.loss_parts(logits, b, [1.5, 1.])
        self.assertAlmostEqual(float(parts["fixation"]), math.log(14), places=6)
        self.assertAlmostEqual(float(parts["stop"]), 2.25 * math.log(2), places=6)
        self.assertAlmostEqual(float(parts["choice"]), math.log(8), places=6)
        repeated = b.select(torch.tensor([0, 2, 0, 2, 1]))
        repeated_logits = tuple(x[torch.tensor([0, 2, 0, 2, 1])] for x in logits)
        torch.testing.assert_close(self.model.loss(logits, b, [1.5, 1.]),
                                   self.model.loss(repeated_logits, repeated, [1.5, 1.]))

    def test_finite_gradients(self):
        self.model.train()
        loss = self.model.loss(self.forward_batch(), self.batch, [1.5, 1.])
        loss.backward()
        for name, parameter in self.model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        self.assertGreater(float(self.model.gru.weight_ih_l0.grad.norm()), 0.)

    def test_checkpoint_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            model = self.model.float()
            expected = self.forward_batch()
            save_checkpoint(path, dict(schema_version=SCHEMA, config=dict(model=self.config),
                                       state_dict=model.state_dict()))
            loaded, _ = load_checkpoint(path)
            b = self.batch
            actual = loaded(b.value_indices, b.fixations, b.lengths, b.conditions)
            for a, e in zip(actual, expected):
                torch.testing.assert_close(a, e, rtol=0, atol=0)
            save_checkpoint(path, dict(schema_version="old", config=dict(model=self.config)))
            with self.assertRaises(ValueError):
                load_checkpoint(path)

    def test_simulation_stop_cap_and_replay(self):
        with torch.no_grad():
            for parameter in self.model.stop_head.parameters():
                parameter.zero_()
            self.model.stop_head[-1].bias.copy_(torch.tensor([20., -20.]))
        b = self.batch
        sim = simulate_batch(self.model, b.value_indices, b.conditions, max_fixations=4, policy="deterministic")
        np.testing.assert_array_equal(sim.lengths, [4, 4, 4])
        self.assertTrue(sim.truncated.all())
        sequence = torch.tensor(sim.fixations)
        lengths = torch.tensor(sim.lengths)
        _, stop, choice = self.model(b.value_indices, sequence, lengths, b.conditions)
        np.testing.assert_allclose(sim.stop_probabilities, stop.softmax(-1)[..., 1].detach().numpy(), atol=1e-12)
        np.testing.assert_array_equal(sim.choices, choice.argmax(-1).numpy())
        with torch.no_grad():
            self.model.stop_head[-1].bias.copy_(torch.tensor([-20., 20.]))
        sim = simulate_batch(self.model, b.value_indices, b.conditions, max_fixations=0, policy="deterministic")
        self.assertTrue((sim.lengths == 0).all())
        self.assertFalse(sim.truncated.any())
        with torch.no_grad():
            self.model.stop_head[-1].bias.copy_(torch.tensor([20., -20.]))
        sim = simulate_batch(self.model, b.value_indices, b.conditions, max_fixations=0, policy="deterministic")
        self.assertTrue(sim.truncated.all())

    def test_stochastic_reproducibility(self):
        b = self.batch
        a = simulate_batch(self.model, b.value_indices, b.conditions, max_fixations=6, seed=80)
        b = simulate_batch(self.model, b.value_indices, b.conditions, max_fixations=6, seed=80)
        for name in ("fixations", "lengths", "choices", "truncated", "stop_probabilities"):
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


if __name__ == "__main__":
    unittest.main()
