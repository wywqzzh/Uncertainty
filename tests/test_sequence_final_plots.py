"""Final plots read saved summaries only; use synthetic metrics, never real test data."""

from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import joblib
import numpy as np
from PIL import Image

from scripts.descriptive.sequence.final import plot


class FinalPlotTests(unittest.TestCase):
    def test_saved_summary_figures(self):
        values = {"eye_top1": 1. / 3., "eye_top2": 1., "choice_top1": .5, "choice_top2": 1.,
                  "eye_nll_mean": 1., "choice_nll_mean": 1.2, "selection_score": 2.2,
                  "step_count": np.array([2, 1]), "step_top1": np.array([.5, 0.]), "step_top2": np.ones(2),
                  "trial_ids": np.array([1, 2]), "sessions": np.array(["03", "03"]),
                  "trial_prediction_count": np.array([2, 1]), "trial_eye_hits1": np.array([1, 0]),
                  "trial_eye_hits2": np.array([2, 1]), "trial_choice_hits1": np.array([1, 0]),
                  "trial_choice_hits2": np.array([1, 1]), "trial_eye_nll": np.array([2., 1.]),
                  "trial_choice_nll": np.array([1., 1.4])}
        rows = {name: {"fit_seed": 1, **{subset: deepcopy(values) for subset in ("train", "validation", "test")}}
                for name in ("baseline", "candidate")}
        with TemporaryDirectory() as directory:
            path = Path(directory)
            joblib.dump({"schema_version": "sequence-final-v1", "candidates": rows,
                         "split": {"test_sessions": ["03"]}}, path / "input.joblib")
            with redirect_stdout(io.StringIO()):
                plot.main(["--input", str(path / "input.joblib"), "--output-dir", str(path / "figs"), "--models", "all"])
            images = list((path / "figs").glob("*.png"))
            self.assertEqual(len(images), 5)
            for image in images:
                with Image.open(image) as opened:
                    self.assertGreater(opened.width, 1000)
                    opened.verify()


if __name__ == "__main__":
    unittest.main()
