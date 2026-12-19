"""Causality, joint gradients and replay checks for the Hybrid control."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from uncertainty.data.datasets import TrialTensors
from uncertainty.simulation.bayesian import simulate
from uncertainty.task import make_geometry
from uncertainty.training.bayesian import initialize
from uncertainty.training.checkpoint import resume_progress, save_progress


class HybridTests(unittest.TestCase):
    def setUp(self):
        with patch(
            "uncertainty.training.bayesian.frozen_split",
            return_value={"train": [1, 2], "validation": [3]},
        ):
            self.model, self.record = initialize("xixi", "low", "expected", gaze="tree_history")
            self.main, _ = initialize("xixi", "low", "expected")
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

        p = self.model.gaze
        previous = torch.tensor([[0, 1, 3, 1, 2, 5], [0, 2, 6, 0, 0, 0]])
        last = p.visits(previous)
        t = torch.arange(6).repeat(2)
        scores = p(previous.flatten(), last.reshape(-1, 14), t).reshape(2, 6, 14)
        # Independent scalar oracle, including the policy at the terminal state.
        paths = make_geometry(1.0).paths
        parent = {child: a for path in paths for a, child in zip(path, path[1:])}
        side = {node: path[0] for path in paths for node in path}
        for row, seq in enumerate(sequences):
            for step, current in enumerate(seq[:-1], 1):
                history = seq[:step]
                covered = len({n for n in history if side[n] == side[current]}) / 7
                legal = [n for n in range(1, 15) if n != current]
                expected = []
                for col, target in enumerate(legal):
                    new = target not in history
                    recent = 0 if new else 1 / history[::-1].index(target)
                    factors = [
                        new,
                        new and parent.get(target) in history,
                        recent,
                        covered * (side[current] != side[target]),
                    ]
                    bias = p.baseline[current - 1, col] if col < 12 else 0.0
                    expected.append(bias + p.history @ p.history.new_tensor(factors))
                self.assertTrue(torch.isneginf(scores[row, step, current - 1]))
                torch.testing.assert_close(
                    scores[row, step, np.array(legal) - 1],
                    torch.stack(expected).log_softmax(0),
                    atol=1e-12,
                    rtol=0,
                )
        torch.testing.assert_close(
            scores[0, 0], torch.cat((p.first, p.first.new_zeros(1))).log_softmax(0)
        )

    def test_no_reward_or_future_leak_and_unchanged_choice(self):
        d = self.data
        m = self.model
        pred = m.predict(d, 0)
        fix = pred["fixation_log_probabilities"]
        choice = pred["choice_log_probabilities"]
        stop = pred["stop_log_probabilities"]
        torch.testing.assert_close(choice, self.main.predict(d, 0)["choice_log_probabilities"])
        other = m.predict(replace(d, value_indices=5 - d.value_indices), 0)
        torch.testing.assert_close(fix, other["fixation_log_probabilities"], atol=0, rtol=0)
        self.assertFalse(torch.allclose(choice, other["choice_log_probabilities"]))
        seq = d.fixations.clone()
        seq[0, 3:] = torch.tensor([4, 9])
        changed = m.predict(replace(d, fixations=seq), 0)
        torch.testing.assert_close(fix[0, :4], changed["fixation_log_probabilities"][0, :4])
        torch.testing.assert_close(stop[0, :4], changed["stop_log_probabilities"][0, :4])
        self.assertEqual(self.record["parameter_count"], 207)

    def test_terminal_stop_uses_own_policy_with_gradients(self):
        m, d = self.model, self.data
        _, _, stop, _, _ = m(d, 0)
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
            loss = model.loss(model(data, 0, capacity=11), data, 7 / 3)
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
