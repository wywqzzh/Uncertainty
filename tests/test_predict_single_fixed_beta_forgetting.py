from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib

from scripts.descriptive.predict_single import fit_predict_single_fixed_beta_forgetting as script
from uncertainty.model.descriptive.params import exploration_param_keys


class PredictSingleFixedBetaForgettingTests(unittest.TestCase):
    def test_registry_contains_four_requested_variants(self) -> None:
        self.assertEqual(
            tuple(variant.model_id for variant in script.VARIANTS),
            ("all5", "no_side", "no_switch", "no_side_switch"),
        )
        self.assertEqual(len(script.EXPECTED_BETA_U), 16)

    def test_catalog_anchors_use_selected_medians(self) -> None:
        models = {}
        for variant in script.VARIANTS:
            datasets = {}
            for dataset in script.multiseed.DEFAULT_DATASETS:
                expected = script.EXPECTED_BETA_U[(variant.model_id, dataset)]
                datasets[dataset] = {
                    "records": [
                        {"selected": True, "params": {"beta_u": expected - 0.1}},
                        {"selected": True, "params": {"beta_u": expected + 0.1}},
                        {"selected": False, "params": {"beta_u": 99.0}},
                    ]
                }
                models[variant.model_id] = {"datasets": datasets}
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "fit_catalog.joblib"
            joblib.dump(
                {"schema_version": 1, "group_id": "direct", "models": models},
                path,
            )
            anchors = script.load_beta_u_anchors(path)
        self.assertEqual(set(anchors), set(script.EXPECTED_BETA_U))
        for key, expected in script.EXPECTED_BETA_U.items():
            self.assertAlmostEqual(anchors[key], expected)

    def test_specs_fix_beta_u_and_fit_retention(self) -> None:
        anchors = dict(script.EXPECTED_BETA_U)
        cells = script.build_cells(
            script.VARIANTS,
            script.multiseed.DEFAULT_DATASETS,
            anchors,
        )
        expected_key_counts = {
            "all5": 11,
            "no_side": 10,
            "no_switch": 10,
            "no_side_switch": 9,
        }
        for cell in cells:
            spec = script.model_spec(cell)
            keys = exploration_param_keys(spec)
            self.assertNotIn("beta_u", keys)
            self.assertIn("retention", keys)
            self.assertEqual(len(keys), expected_key_counts[cell.variant.model_id])
            self.assertEqual(spec["fixed_beta_u"], cell.fixed_beta_u)

    def test_build_tasks_is_unique_and_uses_separate_output(self) -> None:
        anchors = dict(script.EXPECTED_BETA_U)
        cells = script.build_cells(
            script.VARIANTS[:1],
            ("Yaya_mask", "Xixi"),
            anchors,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir)
            for dataset in ("Yaya_mask", "Xixi"):
                (data_dir / f"{dataset}_clean.joblib").touch()
            with patch.object(script, "OUTPUT_ROOT", data_dir / "fixed"):
                tasks = script.build_tasks(cells, data_dir, 20260717, 3)
        self.assertEqual(len(tasks), 6)
        self.assertEqual(len({task.result_path for task in tasks}), 6)
        self.assertTrue(all(task.bound_preset == script.BOUND_PRESET for task in tasks))


if __name__ == "__main__":
    unittest.main()
