from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import joblib


SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "1.run_optimal_agent.py"
SPEC = importlib.util.spec_from_file_location("run_optimal_agent", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
optimal_script = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = optimal_script
SPEC.loader.exec_module(optimal_script)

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
            "--execution-observation-mode", "sample",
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
                "--expectation-mode", "mean",
                "--execution-observation-mode", "truth",
            ]
        )
        cfg = optimal_script.build_config_from_args(args)
        self.assertEqual(args.max_steps_mode, "observed")
        self.assertEqual(cfg["planning_depth"], 1)
        self.assertEqual(cfg["mc_samples"], 3)
        self.assertEqual(cfg["expectation_mode"], "mean")
        self.assertEqual(cfg["execution_observation_mode"], "truth")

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


if __name__ == "__main__":
    unittest.main()
