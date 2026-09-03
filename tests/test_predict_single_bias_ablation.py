from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.descriptive.predict_single import fit_predict_single_bias_ablation as script


class PredictSingleBiasAblationTests(unittest.TestCase):
    def test_registry_contains_expected_unique_structures(self) -> None:
        self.assertEqual(
            tuple(structure.model_id for structure in script.STRUCTURES),
            (
                "none",
                "all5",
                "no_side",
                "no_switch",
                "no_side_switch",
                "no_class",
                "no_tree",
                "no_distance",
            ),
        )
        self.assertEqual(len(script.STRUCTURE_BY_ID), 8)
        self.assertEqual(
            script.result_dir(script.STRUCTURE_BY_ID["no_side"]),
            script.EXPERIMENT_DATA_DIR / "no_side",
        )

    def test_structures_toggle_exactly_five_bias_families(self) -> None:
        none = script.STRUCTURE_BY_ID["none"]
        all5 = script.STRUCTURE_BY_ID["all5"]
        self.assertEqual(none.enabled_biases, ())
        self.assertFalse(none.distance)
        self.assertEqual(
            all5.enabled_biases,
            ("distance", "side", "switch", "class", "tree"),
        )
        self.assertTrue(all5.distance)
        for model_id in ("no_side", "no_switch", "no_class", "no_tree", "no_distance"):
            structure = script.STRUCTURE_BY_ID[model_id]
            self.assertEqual(len(structure.enabled_biases), 4)
        no_side_switch = script.STRUCTURE_BY_ID["no_side_switch"]
        self.assertEqual(no_side_switch.enabled_biases, ("distance", "class", "tree"))
        self.assertTrue(no_side_switch.distance)

    def test_every_structure_uses_current_single_wide_noise_configuration(self) -> None:
        for structure in script.STRUCTURES:
            spec = structure.model_spec()
            self.assertNotIn("update_mode", spec)
            self.assertNotIn("normalization", spec)
            self.assertNotIn("sigma_prior_mode", spec)
            self.assertNotIn("sigma_prior_value", spec)
            self.assertEqual(spec["fixed_gamma_obs"], 1.0)
            self.assertEqual(spec["sigma_max_cap"], 200.0)
            self.assertFalse(spec.get("forgetting", False))

    def test_build_tasks_has_unique_paths_and_expected_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir)
            for dataset in ("Yaya_mask", "Xixi"):
                (data_dir / f"{dataset}_clean.joblib").touch()
            with patch.object(script, "EXPERIMENT_DATA_DIR", data_dir / "results"):
                tasks = script.build_tasks(
                    script.STRUCTURES,
                    ("Yaya_mask", "Xixi"),
                    data_dir,
                    (11, 22, 33),
                )
        self.assertEqual(len(tasks), 8 * 2 * 3)
        self.assertEqual(len({task.result_path for task in tasks}), len(tasks))
        self.assertTrue(all(task.bound_preset == script.BOUND_PRESET for task in tasks))


if __name__ == "__main__":
    unittest.main()
