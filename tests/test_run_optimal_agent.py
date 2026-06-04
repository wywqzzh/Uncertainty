from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import joblib


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.optimal_agent import run_optimal_agent as optimal_script  # noqa: E402

FIXTURE = (
    Path(__file__).resolve().parent
    / "regression_data"
    / "fit_model_grid_slice"
    / "data"
    / "Yaya_mask_clean.joblib"
)


class RunOptimalAgentScriptTests(unittest.TestCase):
    def _base_args(self, output_dir: Path) -> list[str]:
        return [
            "--joblib-path", str(FIXTURE),
            "--output-dir", str(output_dir),
            "--trial-filter", "all",
            "--seed", "0",
            "--sigma-min-init", "0.2",
            "--alpha-obs-init", "0.15",
            "--sigma-min-explore", "0.2",
            "--alpha-obs-explore", "0.15",
            "--fixation-cost", "0.05",
            "--max-steps", "2",
            "--planning-depth", "0",
            "--mc-samples", "2",
            "--n-repeats", "1",
            "--expectation-mode", "mc",
            "--execution-observation-mode", "sampled_mean",
            "--execution-observation-samples", "1",
        ]

    def test_parser_accepts_planning_options(self) -> None:
        parser = optimal_script._build_parser()
        args = parser.parse_args(
            [
                "--joblib-path", str(FIXTURE),
                "--output-dir", "out",
                "--trial-filter", "all",
                "--seed", "7",
                "--mu-prior", "3.5",
                "--sigma-prior", "9.0",
                "--sigma-min-init", "0.3",
                "--alpha-obs-init", "0.2",
                "--sigma-min-explore", "0.4",
                "--alpha-obs-explore", "0.25",
                "--fixation-cost", "0.1",
                "--saccade-cost", "0.01",
                "--max-steps", "4",
                "--max-steps-mode", "observed",
                "--planning-depth", "1",
                "--mc-samples", "3",
                "--n-repeats", "2",
                "--max-workers", "4",
                "--expectation-mode", "mean",
                "--execution-observation-mode", "sampled_mean",
                "--execution-observation-samples", "5",
                "--utility-mode", "soft_risk_adjusted",
                "--beta-utility-v", "1.2",
                "--beta-utility-u", "0.3",
                "--soft-utility-tau", "0.7",
                "--pcs-samples", "11",
            ]
        )
        cfg = optimal_script.build_config_from_args(args)
        agent_params = optimal_script.build_agent_params_from_args(args)
        self.assertEqual(args.max_steps_mode, "observed")
        self.assertNotIn("mu_prior", cfg)
        self.assertEqual(agent_params["mu_prior"], 3.5)
        self.assertEqual(agent_params["sigma_prior"], 9.0)
        self.assertEqual(agent_params["sigma_min_explore"], 0.4)
        self.assertEqual(cfg["planning_depth"], 1)
        self.assertEqual(cfg["mc_samples"], 3)
        self.assertEqual(args.max_workers, 4)
        self.assertEqual(cfg["expectation_mode"], "mean")
        self.assertEqual(cfg["execution_observation_mode"], "sampled_mean")
        self.assertEqual(cfg["execution_observation_samples"], 5)
        self.assertEqual(cfg["utility_mode"], "soft_risk_adjusted")
        self.assertEqual(cfg["pcs_samples"], 11)
        self.assertEqual(cfg["soft_utility_tau"], 0.7)

    def test_small_run_writes_payload_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "optimal"
            exit_code = optimal_script.main(self._base_args(output_dir))
            self.assertEqual(exit_code, 0)
            summaries = list(output_dir.rglob("*_optimal_agent_summary.csv"))
            payloads = list(output_dir.rglob("*_optimal_agent_results.joblib"))
            self.assertEqual(len(summaries), 1)
            self.assertEqual(len(payloads), 1)
            text = summaries[0].read_text(encoding="utf-8")
            self.assertIn("trial_id,repeat,n_fixations", text)
            payload = joblib.load(payloads[0])
            self.assertIn("results", payload)
            self.assertIn("agent_params", payload)
            self.assertIn("agent_params", payload["metadata"])
            self.assertIn("model_spec", payload["metadata"])
            self.assertEqual(len(payload["results"]), 8)

    def test_fixed_seed_reproduces_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            out_a = root / "a"
            out_b = root / "b"
            self.assertEqual(optimal_script.main(self._base_args(out_a)), 0)
            self.assertEqual(optimal_script.main(self._base_args(out_b)), 0)
            summary_a = next(out_a.rglob("*_optimal_agent_summary.csv")).read_text(encoding="utf-8")
            summary_b = next(out_b.rglob("*_optimal_agent_summary.csv")).read_text(encoding="utf-8")
            self.assertEqual(summary_a, summary_b)

    def test_parallel_small_run_writes_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "optimal"
            args = self._base_args(output_dir) + ["--max-workers", "2"]
            self.assertEqual(optimal_script.main(args), 0)
            payload = joblib.load(next(output_dir.rglob("*_optimal_agent_results.joblib")))
            self.assertEqual(len(payload["results"]), 8)
            self.assertEqual(payload["metadata"]["max_workers"], 2)

    def test_observed_max_steps_uses_original_fixation_lengths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "optimal"
            args = self._base_args(output_dir) + ["--max-steps-mode", "observed"]
            self.assertEqual(optimal_script.main(args), 0)
            payload = joblib.load(next(output_dir.rglob("*_optimal_agent_results.joblib")))
            source = joblib.load(FIXTURE)
            expected_lengths = [len(seq) for seq in source["fixation_seq"]]
            actual_lengths = [int(result["max_steps_used"]) for result in payload["results"]]
            self.assertEqual(actual_lengths, expected_lengths)

    def test_suffix_changes_with_utility_and_agent_params(self) -> None:
        parser = optimal_script._build_parser()
        args_a = parser.parse_args(self._base_args(Path("a")))
        args_b = parser.parse_args(self._base_args(Path("a")) + ["--utility-mode", "prob_best"])
        args_c = parser.parse_args(self._base_args(Path("a")) + ["--sigma-min-explore", "0.3"])

        suffix_a = optimal_script.planning_config_suffix(
            optimal_script.build_config_from_args(args_a),
            optimal_script.build_agent_params_from_args(args_a),
        )
        suffix_b = optimal_script.planning_config_suffix(
            optimal_script.build_config_from_args(args_b),
            optimal_script.build_agent_params_from_args(args_b),
        )
        suffix_c = optimal_script.planning_config_suffix(
            optimal_script.build_config_from_args(args_c),
            optimal_script.build_agent_params_from_args(args_c),
        )

        self.assertNotEqual(suffix_a, suffix_b)
        self.assertNotEqual(suffix_a, suffix_c)


if __name__ == "__main__":
    unittest.main()
