"""Causality, joint gradients and replay checks for the Hybrid control."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from uncertainty.data.tensors import TrialTensors
from uncertainty.experiments.paired import initialize
from uncertainty.models.tree_search import baseline_logits, build_choices, history_logp
from uncertainty.simulation.paired import simulate
from uncertainty.training.cuda_graph import resume_progress, save_progress


class HybridTests(unittest.TestCase):
    def setUp(self):
        with patch(
            "uncertainty.experiments.paired.frozen_split",
            return_value={"train": [1, 2], "validation": [3]},
        ):
            opts = dict(choice="depth", unit_weights=True)
            self.model, self.record = initialize(
                "xixi", "low", "expected", gaze="tree_history", **opts
            )
            self.main, _ = initialize("xixi", "low", "expected", **opts)
        self.data = TrialTensors(
            torch.arange(42).reshape(3, 14) % 6,
            torch.tensor([[1, 3, 1, 2, 5], [2, 6, -1, -1, -1], [-1] * 5]),
            torch.tensor([5, 2, 0]),
            torch.tensor([1, 6, 0]),
        )
        rng = torch.Generator().manual_seed(32)
        with torch.no_grad():
            for p in self.model.gaze.parameters():
                p.normal_(generator=rng)

    def test_history_matches_original_including_terminal_state(self):
        # The final observed state also needs the policy for STOP, even without another fixation.
        sequences = [[1, 3, 1, 2, 5, 11], [2, 6, 13]]
        events = build_choices(sequences)
        p = self.model.gaze
        previous = torch.tensor([[0, 1, 3, 1, 2, 5], [0, 2, 6, 0, 0, 0]])
        last = p.visits(previous)
        t = torch.arange(6).repeat(2)
        scores = p(previous.flatten(), last.reshape(-1, 14), t).reshape(2, 6, 14)
        expected = history_logp(
            events, baseline_logits(p.baseline.detach().numpy()), p.history.detach().numpy()
        )
        logs = scores.detach().numpy()[events.trial, events.step - 1]
        np.testing.assert_allclose(
            np.take_along_axis(logs, events.targets - 1, axis=1), expected, atol=1e-12, rtol=0
        )
        self.assertTrue(np.isneginf(logs[np.arange(len(logs)), events.current - 1]).all())
        torch.testing.assert_close(
            scores[0, 0], torch.cat((p.first, p.first.new_zeros(1))).log_softmax(0)
        )

    def test_no_reward_or_future_leak_and_unchanged_choice(self):
        d = self.data
        m = self.model
        args = (d.value_indices, d.fixations, d.lengths, None, 0)
        fix, choice, _, stop = m.predict(*args)
        torch.testing.assert_close(choice, self.main.predict(*args)[1])
        other = m.predict(5 - d.value_indices, *args[1:])
        torch.testing.assert_close(fix, other[0], atol=0, rtol=0)
        self.assertFalse(torch.allclose(choice, other[1]))
        seq = d.fixations.clone()
        seq[0, 3:] = torch.tensor([4, 9])
        changed = m.predict(d.value_indices, seq, d.lengths, None, 0)
        torch.testing.assert_close(fix[0, :4], changed[0][0, :4])
        torch.testing.assert_close(stop[0, :4], changed[3][0, :4])
        self.assertEqual(self.record["parameter_count"], 207)

    def test_terminal_stop_uses_own_policy_with_gradients(self):
        m, d = self.model, self.data
        _, _, stop, _, _ = m.per_history(d.value_indices, d.fixations, d.lengths, None, 0)
        loss = -stop[torch.arange(3), d.lengths, 0, 1].sum()
        loss.backward()
        for p in (m.gaze.history, m.gaze.first, m.gaze.baseline, m.belief.log_gamma):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(), 0)

    def test_resume_and_simulation(self):
        model, data = self.model, self.data
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        rng, sampler = np.random.default_rng(22), torch.Generator().manual_seed(22)
        record = dict(
            schema_version="synthetic",
            split={},
            config={},
            device="cpu",
            cuda_graph=False,
            replay_seeds={},
            fast_cuda=False,
        )

        def step():
            opt.zero_grad()
            loss = model(data, None, 0, 7 / 3, 11)
            loss.backward()
            opt.step()
            model.project()
            return loss.item(), {k: v.clone() for k, v in model.state_dict().items()}

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "progress.pt"
            step()
            save_progress(path, record, model, opt, rng, sampler)
            expected = step()
            resume_progress(path, record, model, opt, rng, sampler)
            torch.testing.assert_close(step(), expected, atol=0, rtol=0)
        values = data.value_indices.repeat(24, 1)
        draw = simulate(model, values, 0, 1234, cap=12)
        torch.testing.assert_close(draw, simulate(model, values, 0, 1234, cap=12))
        seq = draw["fixations"]
        self.assertTrue((seq[:, 1:] > 0).any())
        self.assertFalse(((seq[:, 1:] > 0) & (seq[:, 1:] == seq[:, :-1])).any())
