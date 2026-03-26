from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "2.6.plot_behavioral_params.py"
SPEC = importlib.util.spec_from_file_location("plot_behavioral_params", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
plot_script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plot_script)


class PlotBehavioralParamsTests(unittest.TestCase):
    def test_extract_behavioral_params_selects_key_policy_terms(self) -> None:
        exploration_payload = {
            "stage": "exploration",
            "params": {
                "beta_u": 1.0,
                "beta_v": 2.0,
                "beta_class1": 3.0,
                "beta_class2": 4.0,
                "beta_class3": 5.0,
                "beta_side": 6.0,
                "beta_d": 7.0,
            },
        }
        choice_payload = {
            "stage": "choice",
            "params": {
                "beta_choice_v": 8.0,
                "beta_choice_u": 9.0,
            },
        }

        params = plot_script.extract_behavioral_params(exploration_payload, choice_payload)

        self.assertEqual(params["exploration"][0], ("beta_u", 1.0))
        self.assertEqual(params["exploration"][-1], ("beta_d", 7.0))
        self.assertEqual(params["choice"], [("beta_choice_v", 8.0), ("beta_choice_u", 9.0)])

    def test_plot_behavioral_params_creates_output_file(self) -> None:
        behavioral_params = {
            "exploration": [("beta_u", 1.0), ("beta_v", 0.5)],
            "choice": [("beta_choice_v", 2.0), ("beta_choice_u", 1.5)],
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "behavioral_params.png"
            saved_path = plot_script.plot_behavioral_params(
                behavioral_params,
                output_path,
                "Demo",
            )

            self.assertEqual(saved_path, output_path)
            self.assertTrue(output_path.exists())


if __name__ == "__main__":
    unittest.main()
