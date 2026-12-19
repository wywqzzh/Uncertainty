"""Numeric simulation state round-trip without legacy reports."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from uncertainty.simulation.diffusion import BoundarySimulation, load_state, save_state, state_path


class DiffusionStateTests(unittest.TestCase):
    def test_simulation_roundtrip_without_pickled_classes(self):
        simulation = BoundarySimulation(
            np.array([[3, -1]]),
            np.array([1]),
            np.array([0]),
            np.array([False]),
            np.array([np.nan, 0.125]),
            np.array([1.3]),
            np.array([0.1], dtype=np.float32),
            np.array([1.5]),
        )
        with TemporaryDirectory() as d:
            target = state_path(Path(d) / 'trajectory.joblib', 1234)
            self.assertEqual(target.parent, Path(d).resolve())
            save_state(target, simulation)
            restored = load_state(target)
            for key, expected in vars(simulation).items():
                actual = getattr(restored, key)
                self.assertEqual(actual.dtype, expected.dtype)
                self.assertEqual(actual.shape, expected.shape)
                self.assertEqual(actual.tobytes(), expected.tobytes())
            with self.assertRaises(FileExistsError):
                save_state(target, simulation)
            np.savez(target, schema=2)
            with self.assertRaisesRegex(ValueError, 'schema'):
                load_state(target)
