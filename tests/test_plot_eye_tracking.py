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
    def test_load_extract_and_plot(self):
        rng = np.random.default_rng(13)
        eye = rng.normal(0, .02, (300, 2))
        eye[120:140, 0] += np.linspace(0, 5, 20)
        eye[140:, 0] += 5
        events = np.array([[9, 0], [20, 10], [22, 290], [18, 300]])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trial.mat"
            with h5py.File(path, "w") as handle:
                behavior = handle.create_group("BHV")
                handle.create_dataset("MLConfig/AISampleRate", data=[[1000.]])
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
            result = script.main(["--file", str(path), "--output-dir", directory])
            output = Path(directory) / "linear"
            for method in ("none", "linear", "fourier"):
                self.assertTrue((Path(directory) / method).is_dir())
            self.assertEqual(len(result.debug.time_ms), 280)
            np.testing.assert_array_equal(result.debug.fixation_mask, ~result.debug.saccade_mask)
            for name in ("spatial_trace.png", "time_trace.png"):
                image = script.plt.imread(output / name)
                self.assertGreater(image.std(), .01)
            pair_plots = sorted((output / "pairs").glob("*.png"))
            self.assertEqual(len(pair_plots), len(result.nodes))
            self.assertEqual(pair_plots[0].name, "pair-01_node-0.png")
            self.assertEqual(pair_plots[-1].name, "pair-02_node-2.png")
            for image_path in pair_plots:
                self.assertGreater(script.plt.imread(image_path).std(), .01)
            with self.assertRaises(ValueError):
                script.load_trial(path, 2)
            saved_linear = (output / "time_trace.png").read_bytes()
            native = script.main(["--file", str(path), "--output-dir", directory,
                                  "--resample-method", "none"])
            np.testing.assert_array_equal(native.debug.time_ms, np.arange(10, 290))
            script.main(["--file", str(path), "--output-dir", directory,
                         "--resample-method", "fourier"])
            self.assertEqual((output / "time_trace.png").read_bytes(), saved_linear)
            for method in ("none", "linear", "fourier"):
                self.assertTrue((Path(directory) / method / "time_trace.png").is_file())
            self.assertFalse(list(Path(directory).glob("*.png")))


if __name__ == "__main__":
    unittest.main()
