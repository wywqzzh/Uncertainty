"""First fully viewed path in the highest reward bin and original gaze alignment."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from uncertainty.belief.path import PathRewardDistribution

from paper.figure5 import first_high_path as discovery
from paper.figure5.first_high_path import VALUE_MIN, completion_steps, first_high, next_recorded


class TestFirstHighPath(unittest.TestCase):
    def test_incomplete_path_and_lower_value_do_not_consume_trial(self):
        self.assertEqual(VALUE_MIN, 12.5)
        rows, targets = first_high(
            np.array([0, 0, 0, 0, 1]),
            np.array([3, 4, 5, 6, 3]),
            np.array([[3, 4], [3, 4]]),
            np.array([[9, 16], [9, 12.49], [9, 12.5], [17, 14], [11, 15]]),
        )
        np.testing.assert_array_equal(rows, [2])
        np.testing.assert_array_equal(targets, [1])

    def test_high_entropy_does_not_delay_discovery(self):
        # Three uniform beliefs on 3..6 yield mean 13.5 with normalized entropy > 0.5.
        # The more certain path one fixation later must not replace this event.
        path = PathRewardDistribution(np.array([[1, 3, 7]]))

        def readout(b, previous, t, condition):
            torch.testing.assert_close(b, belief[:1, None])
            self.assertEqual(t.tolist(), [3])
            self.assertEqual(previous.tolist(), [7])
            return None, None, torch.zeros((1, 1, 1))

        model = SimpleNamespace(
            path=path, rewards=torch.arange(3, 19, dtype=torch.double), readout=readout
        )
        trial = SimpleNamespace(
            fixations=np.array([[1, 3, 7, 8]]),
            lengths=np.array([4]),
            node_values=np.full((1, 14), 5),
            trial_ids=np.array([9]),
        )
        data = {"t": {"subsets": {"validation": {"trials": trial, "sessions": ["s"]}}}}
        fit = {"config": {"model": {"joint_contrast": {"datasets": ["t"], "contrasts": ["1"]}}}}
        job = SimpleNamespace(group="c1", monkey="xixi")
        belief = torch.zeros((2, 14, 6), dtype=torch.double)
        belief[0, :, 2:] = 0.25
        belief[1, :, 4] = 1
        batch = (
            np.array([0, 0]),
            np.array([3, 4]),
            np.array([False, True]),
            torch.tensor([7, 8]),
            belief,
        )
        with patch.object(discovery, "jobs", return_value=[job]), patch.object(
            discovery, "load_job", return_value=(model, fit)
        ), patch.object(discovery, "validation_inputs", return_value=(data, None)), patch.object(
            discovery, "belief_batches", return_value=[batch]
        ):
            events = discovery.collect()
        self.assertEqual(len(events), 1)
        event = events.iloc[0]
        self.assertEqual(event.step, 3)
        self.assertEqual(event.following, 8)
        self.assertEqual(event.value, 13.5)
        self.assertGreater(event.entropy, 0.5)

    def test_target_selected_by_value_at_first_hit_only(self):
        rows, targets = first_high(
            np.array([0, 0]),
            np.array([4, 5]),
            np.array([[4, 4]]),
            np.array([[13, 14], [16, 14]]),
        )
        np.testing.assert_array_equal(rows, [0])
        np.testing.assert_array_equal(targets, [1])

    def test_unresolved_target_not_decided_by_next_look(self):
        with self.assertRaises(ValueError):
            first_high(np.array([0]), np.array([4]), np.array([[4, 4]]), np.array([[14, 14]]))

    paths = np.array([[1, 3, 7], [1, 3, 8]])

    def test_order_irrelevant_and_padding_not_seen(self):
        gaze = np.array([[7, 1, 3, 8], [1, 3, 8, 7]])
        steps = completion_steps(gaze, np.array([3, 4]), self.paths)
        np.testing.assert_array_equal(steps, [[3, 5], [4, 3]])

    def test_first_record_of_current_run_including_terminal_repeats(self):
        seq = [2, 2, 6, 6, 14, 14]
        self.assertEqual(next_recorded(seq, 2, 6, 14), (3, 6))
        self.assertEqual(next_recorded(seq, 3, 14, np.nan), (5, 14))
        self.assertTrue(np.isnan(next_recorded(seq[:-1], 3, 14, np.nan)[1]))
        with self.assertRaises(ValueError):
            next_recorded(seq, 2, 6, 11)
