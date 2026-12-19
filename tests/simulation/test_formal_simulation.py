from unittest import TestCase

import numpy as np
import torch

from uncertainty.simulation.formal import (
    simulate_belief,
    validate_draws,
)


class TestFormalSimulation(TestCase):
    def test_belief_stops_before_first_at_cap_and_after_cap(self):
        class Policy:
            def states(self, values, previous, active, draws, condition, initial):
                return values[:, None, None, :], None

            def readout(self, b, previous, t, condition):
                horizon = b[:, 0, 0]
                stop = torch.stack((t < horizon, t >= horizon), -1)[:, None].double().log()
                gaze = torch.nn.functional.one_hot((previous + 1) % 14, 14)[:, None].double().log()
                choice = torch.nn.functional.one_hot(horizon, 8)[:, None].double().log()
                return gaze, stop, choice

        values = torch.tensor([[0], [2], [3], [4]])
        result = simulate_belief(Policy(), values, 0, 3, 77, 3)
        validate_draws(result)
        np.testing.assert_array_equal(result['lengths'], np.tile([0, 2, 3, 3], (3, 1)))
        np.testing.assert_array_equal(result['choice'], np.tile([0, 2, 3, -1], (3, 1)))
        np.testing.assert_array_equal(result['truncated'], np.tile([False, False, False, True], (3, 1)))
        np.testing.assert_array_equal(result['fixations'][0, 1], [2, 4, -1])
