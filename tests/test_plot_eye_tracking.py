"""Single-trial MAT loading and diagnostic output smoke tests."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

try:
    import h5py
except ModuleNotFoundError:
    h5py = None
if h5py is None:
    raise unittest.SkipTest("h5py is not installed")
import matplotlib
matplotlib.use("Agg")
import numpy as np

spec = importlib.util.spec_from_file_location(
    "plot_eye_tracking", Path(__file__).resolve().parents[1] / "scripts/data/plot_eye_tracking.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


class PlotEyeTrackingTests(unittest.TestCase):
    def test_load_extract_and_plot_uses_production_sampling(self):
        for rate in (100., 1000.):
            with self.subTest(rate=rate), tempfile.TemporaryDirectory() as directory:
                eye = np.random.default_rng(13).normal(0, .02, (300, 2))
                eye[120:140, 0] += np.linspace(0, 5, 20)
                eye[140:, 0] += 5
                interval = 1000 / rate
                events = np.array([[9, 0], [20, 10 * interval],
                                   [22, 290 * interval], [18, 300 * interval]])
                path = Path(directory) / "trial.mat"
                with h5py.File(path, "w") as handle:
                    behavior = handle.create_group("BHV")
                    handle.create_dataset("MLConfig/AISampleRate", data=[[rate]])
                    for name, array in (("Eye", eye.T), ("event_marker_time", events.T)):
                        value = handle.create_dataset(name, data=array)
                        refs = behavior.create_dataset(name, (1, 1), dtype=h5py.ref_dtype)
                        refs[0, 0] = value.ref
                    changes = handle.create_group("changes")
                    changes.create_dataset("target_dist", data=[[5.]])
                    changes.create_dataset("hold_radius", data=[[2.5]])
                    nested = handle.create_dataset("nested", (1, 1), dtype=h5py.ref_dtype)
                    nested[0, 0] = changes.ref
                    refs = behavior.create_dataset("VariableChanges", (1, 1), dtype=h5py.ref_dtype)
                    refs[0, 0] = nested.ref
                loaded_eye, loaded_events, positions, radius = script.load_trial(path, 1)
                np.testing.assert_array_equal(loaded_eye, eye)
                np.testing.assert_array_equal(loaded_events, events)
                self.assertEqual(positions.shape, (15, 2))
                self.assertEqual(positions[3, 1], positions[8, 1])
                self.assertEqual(radius, 2.5)
                output = Path(directory) / "figures"
                result = script.main(["--file", str(path), "--output-dir", str(output)])
                self.assertEqual(len(result.debug.time_ms), int(280 * interval))
                np.testing.assert_array_equal(result.debug.fixation_mask, ~result.debug.saccade_mask)
                for name in ("spatial_trace.png", "time_trace.png"):
                    self.assertGreater(script.plt.imread(output / name).std(), .01)
                pair_plots = sorted((output / "pairs").glob("*.png"))
                self.assertEqual(len(pair_plots), len(result.nodes))
                for index, node in enumerate(result.nodes, 1):
                    image_path = output / "pairs" / f"pair-{index:02d}_node-{node}.png"
                    self.assertGreater(script.plt.imread(image_path).std(), .01)
                self.assertFalse(any((output / method).exists() for method in ("none", "linear")))
                with self.assertRaises(ValueError):
                    script.load_trial(path, 2)


if __name__ == "__main__":
    unittest.main()
