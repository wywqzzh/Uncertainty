from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.descriptive.predict_single import fit_predict_single_sigma_beta_sensitivity as script
from uncertainty.model.descriptive.params import exploration_optimizer_bounds


class PredictSingleSigmaBetaSensitivityTests(unittest.TestCase):
    def test_sigma_stage_preserves_current_beta_bounds(self) -> None:
        cells = script.build_cells(
            script.fixed.VARIANTS,
            dict(script.fixed.EXPECTED_BETA_U),
            sigma_max_cap=800.0,
            stage="sigma",
            signed_level=None,
        )
        for cell in cells:
            spec = script.model_spec(cell)
            bounds = exploration_optimizer_bounds(spec, cell.bound_preset)
            self.assertEqual(spec["sigma_max_cap"], 800.0)
            self.assertEqual(bounds["beta_v"], (0.0, 20.0))
            self.assertEqual(bounds["beta_d"], (0.0, 3.0))

    def test_signed_levels_expand_symmetric_beta_bounds(self) -> None:
        expected = {
            1: ((-50.0, 50.0), (-10.0, 10.0)),
            2: ((-100.0, 100.0), (-20.0, 20.0)),
            3: ((-200.0, 200.0), (-40.0, 40.0)),
        }
        for level, (expected_v, expected_d) in expected.items():
            with self.subTest(level=level):
                cell = script.build_cells(
                    script.fixed.VARIANTS[:1],
                    dict(script.fixed.EXPECTED_BETA_U),
                    sigma_max_cap=800.0,
                    stage="signed",
                    signed_level=level,
                )[0]
                bounds = exploration_optimizer_bounds(
                    script.model_spec(cell), cell.bound_preset
                )
                self.assertEqual(bounds["beta_v"], expected_v)
                self.assertEqual(bounds["beta_d"], expected_d)

    def test_cap_cannot_exceed_registered_maximum(self) -> None:
        with self.assertRaisesRegex(ValueError, "3200"):
            script.build_cells(
                script.fixed.VARIANTS[:1],
                dict(script.fixed.EXPECTED_BETA_U),
                sigma_max_cap=3200.01,
                stage="sigma",
                signed_level=None,
            )

    def test_tasks_are_isolated_by_stage_cap_and_bounds(self) -> None:
        anchors = dict(script.fixed.EXPECTED_BETA_U)
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir)
            (data_dir / "Xixi_new_clean.joblib").touch()
            with (
                patch.object(script, "SIGMA_OUTPUT_ROOT", data_dir / "sigma"),
                patch.object(script, "SIGNED_OUTPUT_ROOT", data_dir / "signed"),
            ):
                sigma_cell = script.build_cells(
                    script.fixed.VARIANTS[:1],
                    anchors,
                    sigma_max_cap=800.0,
                    stage="sigma",
                    signed_level=None,
                )
                signed_cell = script.build_cells(
                    script.fixed.VARIANTS[:1],
                    anchors,
                    sigma_max_cap=800.0,
                    stage="signed",
                    signed_level=1,
                )
                sigma_task = script.build_tasks(
                    sigma_cell, data_dir, 20260717, 1
                )[0]
                signed_task = script.build_tasks(
                    signed_cell, data_dir, 20260717, 1
                )[0]
        self.assertNotEqual(sigma_task.result_path, signed_task.result_path)
        self.assertIn("sigcap-800.0", sigma_task.result_path.name)
        self.assertNotEqual(sigma_task.bound_preset, signed_task.bound_preset)


if __name__ == "__main__":
    unittest.main()
