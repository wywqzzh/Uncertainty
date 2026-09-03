from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.descriptive.predict_single import fit_predict_single_policy_bias_experiments as script
from scripts.descriptive.core.plot_exploration_multiseed_analysis import FitScore
from uncertainty.model.descriptive.params import exploration_param_keys


class PredictSinglePolicyBiasExperimentTests(unittest.TestCase):
    def test_registry_contains_three_groups_and_three_variants(self) -> None:
        self.assertEqual(
            tuple(group.group_id for group in script.GROUPS),
            (
                "direct_forget",
                "lookahead",
                "lookahead_forget",
            ),
        )
        self.assertEqual(
            tuple(variant.model_id for variant in script.VARIANTS),
            ("no_side", "no_switch", "no_side_switch"),
        )
        self.assertEqual(
            tuple(group.optimizer for group in script.GROUPS),
            ("de_lbfgsb", "de_lbfgsb", "de_lbfgsb"),
        )

    def test_specs_share_single_gamma_one_wide_noise_contract(self) -> None:
        for group in script.GROUPS:
            for variant in script.VARIANTS:
                spec = script.model_spec(group, variant)
                self.assertNotIn("update_mode", spec)
                self.assertNotIn("normalization", spec)
                self.assertNotIn("sigma_prior_mode", spec)
                self.assertEqual(spec["fixed_gamma_obs"], 1.0)
                self.assertEqual(spec["sigma_max_cap"], 200.0)
                self.assertEqual(spec.get("forgetting", False), group.forgetting)
                self.assertEqual(
                    spec.get("exploration_policy", "direct"),
                    group.exploration_policy,
                )
                keys = exploration_param_keys(spec)
                if group.exploration_policy == "lookahead_focal":
                    self.assertEqual(spec["lookahead_objective"], "sigma_confidence")
                    self.assertEqual(spec["lookahead_confidence_method"], "margin")
                    self.assertNotIn("lookahead_confidence_samples", spec)
                    self.assertIn("beta_v_path", keys)
                    self.assertIn("beta_u_path", keys)
                    self.assertIn("beta_q", keys)
                    self.assertNotIn("beta_v", keys)
                    self.assertNotIn("beta_u", keys)
                else:
                    self.assertIn("beta_v", keys)
                    self.assertIn("beta_u", keys)
                self.assertEqual("retention" in keys, group.forgetting)

    def test_build_tasks_has_expected_size_and_unique_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir)
            for dataset in ("Yaya_mask", "Xixi"):
                (data_dir / f"{dataset}_clean.joblib").touch()
            cells = script.build_cells(script.GROUPS, script.VARIANTS, ("Yaya_mask", "Xixi"))
            with patch.object(script, "EXPERIMENT_ROOT", data_dir / "results"):
                tasks = script.build_tasks(cells, data_dir, 20260717, 5)
        self.assertEqual(len(tasks), 3 * 3 * 2 * 5)
        self.assertEqual(len({task.result_path for task in tasks}), len(tasks))
        self.assertTrue(all(task.bound_preset == script.BOUND_PRESET for task in tasks))
        for task in tasks:
            self.assertEqual(task.optimizer, "de_lbfgsb")

    def test_lookahead_task_uses_fixed_sigma_confidence_suffix(self) -> None:
        lookahead = script.GROUP_BY_ID["lookahead"]
        variant = script.VARIANT_BY_ID["no_side_switch"]
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir)
            (data_dir / "Xixi_new_clean.joblib").touch()
            with patch.object(script, "EXPERIMENT_ROOT", data_dir / "results"):
                task = script.build_tasks(
                    script.build_cells((lookahead,), (variant,), ("Xixi_new",)),
                    data_dir,
                    20260717,
                    1,
                )[0]
        self.assertEqual(task.optimizer, "de_lbfgsb")
        self.assertEqual(task.model_spec["lookahead_confidence_method"], "margin")
        self.assertIn("q-sigma-confidence-path-score", task.result_path.name)

    def test_formal_phase_does_not_require_peak_rss_without_profile_optimizer(self) -> None:
        group = script.GROUP_BY_ID["lookahead"]
        variant = script.VARIANT_BY_ID["no_side"]
        task = script.multiseed.FitTask(
            dataset="demo",
            joblib_path=Path("demo.joblib"),
            fit_seed=1,
            result_path=Path("missing.joblib"),
            model_spec=script.model_spec(group, variant),
            optimizer="de_lbfgsb",
        )
        completed = subprocess.CompletedProcess(args=(), returncode=0)
        with patch.object(script.multiseed, "pending_result_tasks", return_value=[task]):
            with patch.object(script.multiseed, "run_subprocess", return_value=completed):
                self.assertEqual(
                    script.run_tasks(
                        [task],
                        max_workers=1,
                        skip_existing=True,
                        dry_run=False,
                    ),
                    0,
                )

    def test_expansion_requires_fewer_than_twenty_leading_fits(self) -> None:
        cells = script.build_cells(
            (script.GROUPS[0],),
            (script.VARIANTS[0], script.VARIANTS[1]),
            ("demo",),
        )
        ranked = {
            cells[0]: [
                FitScore("demo", seed, -float(seed), Path(f"a{seed}.joblib"))
                for seed in range(1, 20)
            ],
            cells[1]: [
                FitScore("demo", seed, -float(seed), Path(f"b{seed}.joblib"))
                for seed in range(1, 21)
            ],
        }
        with patch.object(
            script.analysis,
            "detect_high_quality_count",
            side_effect=((19, 3.0, 2.0, True), (20, 3.0, 2.0, True)),
        ):
            expanded = script.expansion_cells_from_ranked(ranked, 20)
        self.assertEqual(expanded, (cells[0],))

    def test_default_parallelism_is_one_hundred(self) -> None:
        args = script.build_parser().parse_args([])
        self.assertEqual(args.max_workers, 100)


if __name__ == "__main__":
    unittest.main()
