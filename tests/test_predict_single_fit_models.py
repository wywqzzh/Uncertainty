from __future__ import annotations

import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.descriptive.predict_single import fit_models
from scripts.descriptive.predict_single import model_registry


class PredictSingleFitModelsTests(unittest.TestCase):
    def test_parse_all_datasets_uses_current_defaults(self) -> None:
        self.assertEqual(
            fit_models.parse_datasets("all"),
            fit_models.multiseed.DEFAULT_DATASETS,
        )

    def test_build_tasks_uses_short_model_paths(self) -> None:
        model = model_registry.CONFIG_BY_NAME["dir_no-forget_free-u_d-cl-tr"]
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir) / "data"
            data_dir.mkdir()
            (data_dir / "Xixi_mask_8.joblib").touch()
            with patch.object(
                fit_models.result_structure,
                "EXPERIMENT_ROOT",
                Path(tmpdir) / "exploration",
            ):
                tasks = fit_models.build_tasks(
                    fit_models.build_cells((model,), ("Xixi_mask_8",)),
                    data_dir=data_dir,
                    seed_root=20260717,
                    seed_count=2,
                    fixed_beta_u=None,
                    fixed_gamma_obs=None,
                    sigma_max_cap=None,
                )
        self.assertEqual(len(tasks), 2)
        self.assertTrue(
            str(tasks[0].result_path).endswith("Xixi_mask_8_seed-2416604853.joblib")
        )
        self.assertNotIn("fit-seed", tasks[0].result_path.name)

    def test_fixed_u_model_requires_cli_value(self) -> None:
        model = model_registry.CONFIG_BY_NAME["dir_forget_fixed-u_d-cl-tr"]
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir)
            (data_dir / "Yaya_mask_3.joblib").touch()
            with self.assertRaisesRegex(ValueError, "fixed beta_u"):
                fit_models.build_tasks(
                    fit_models.build_cells((model,), ("Yaya_mask_3",)),
                    data_dir=data_dir,
                    seed_root=20260717,
                    seed_count=1,
                    fixed_beta_u=None,
                    fixed_gamma_obs=None,
                    sigma_max_cap=None,
                )

    def test_adaptive_loop_stops_when_effective_seed_target_is_met(self) -> None:
        args = argparse.Namespace(
            models="dir_no-forget_free-u_d-cl-tr",
            datasets="Xixi_mask_8",
            data_dir=Path("data"),
            seed_root=20260717,
            seed_batch_size=100,
            min_effective=20,
            max_seeds=300,
            fixed_beta_u=None,
            fixed_gamma_obs=None,
            sigma_max_cap=None,
            max_workers=1,
            analysis_workers=1,
            skip_existing=True,
            dry_run=False,
            validate_only=False,
        )
        with (
            patch.object(fit_models, "build_tasks", return_value=[]),
            patch.object(fit_models, "run_tasks", return_value=0) as run_mock,
            patch.object(fit_models, "cells_needing_more_seeds", return_value=()),
        ):
            self.assertEqual(fit_models.run_adaptive_fit(args), 0)
        self.assertEqual(run_mock.call_count, 1)


if __name__ == "__main__":
    unittest.main()
