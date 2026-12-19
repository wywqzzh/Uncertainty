"""Summary accuracy weights events and resamples whole sessions."""

import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np

from analysis.parameters.baseline import (
    accuracy_interval,
    dataset_name,
    label,
    load_results,
)
from uncertainty.models.baseline import SCHEMA
from uncertainty.paths import fit_path


class SummaryTests(unittest.TestCase):
    def test_explicit_xixi15_reference_does_not_fall_back_to_other_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for dataset in ("Xixi5_dedup", "Xixi15_dedup", "Yaya_mask_bhv-c1_dedup"):
                path = fit_path(root, dataset)
                path.parent.mkdir()
                joblib.dump(dict(schema_version=SCHEMA, dataset=dataset), path)
            selected = load_results(root, 1234, xixi_reference="Xixi15_dedup")
            default = load_results(root, 1234)
        result = selected["Xixi BHV", "pooled"]
        self.assertEqual(result["dataset"], "Xixi15_dedup")
        self.assertEqual(default["Xixi BHV", "pooled"]["dataset"], "Xixi5_dedup")
        self.assertEqual(label("Xixi BHV", "pooled", result["dataset"]), "Xixi15")
        self.assertNotIn(("Yaya BHV", "pooled"), selected)
        self.assertNotIn(("Yaya MVB", "pooled"), selected)
        self.assertIn(("Yaya BHV", "1"), selected)

    def test_current_datasets_and_batches(self):
        self.assertEqual(dataset_name("Xixi BHV", "pooled"), "Xixi5_dedup")
        self.assertEqual(dataset_name("Yaya BHV", "pooled"), "Yaya20_dedup")
        self.assertEqual(dataset_name("Yaya MVB", "pooled"), "Yaya20_dedup")
        self.assertEqual(dataset_name("Xixi BHV", "1"), "Xixi_mask_bhv-c1_dedup")
        self.assertEqual(dataset_name("Yaya BHV", "1"), "Yaya_mask_bhv-c1_dedup")
        self.assertEqual(dataset_name("Yaya MVB", "1"), "Yaya_mask_mvb-c1_dedup")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for batch in ("bhv", "mvb"):
                dataset = f"Yaya_mask_{batch}-c1_dedup"
                path = fit_path(root, dataset)
                path.parent.mkdir()
                joblib.dump(dict(schema_version=SCHEMA, dataset=dataset), path)
            results = load_results(root, 1234)
        self.assertEqual(set(results), {("Yaya BHV", "1"), ("Yaya MVB", "1")})
        self.assertEqual(results["Yaya BHV", "1"]["dataset"], "Yaya_mask_bhv-c1_dedup")
        self.assertEqual(results["Yaya MVB", "1"]["dataset"], "Yaya_mask_mvb-c1_dedup")

    def test_event_weighting_and_session_intervals(self):
        metrics = dict(
            sessions=np.array(["a", "a", "a", "b"]),
            trial_fixation_hits1=np.array([1, 0, 0, 1]),
            trial_fixation_count=np.array([1, 9, 0, 1]),
            trial_choice_hits1=np.array([1, 0, 0, 1]),
        )
        mean, low, high = accuracy_interval(metrics, "fixation_top1", seed=17)
        self.assertAlmostEqual(mean, 2 / 11)
        self.assertAlmostEqual(low, 0.1)
        self.assertAlmostEqual(high, 1.0)
        mean, low, high = accuracy_interval(metrics, "choice_top1", seed=17)
        self.assertAlmostEqual(mean, 0.5)
        self.assertAlmostEqual(low, 1 / 3)
        self.assertAlmostEqual(high, 1.0)


if __name__ == "__main__":
    unittest.main()
