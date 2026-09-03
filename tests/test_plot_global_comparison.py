import importlib.util
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = (
    PROJECT_ROOT
    / "scripts"
    / "descriptive"
    / "predict_single"
    / "plot_global_comparison.py"
)
SPEC = importlib.util.spec_from_file_location("plot_global_comparison", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class PlotGlobalComparisonTests(unittest.TestCase):
    def test_registry_contains_all_twenty_seven_models_in_group_order(self):
        entries = MODULE.model_entries()
        self.assertEqual(len(entries), 27)
        self.assertEqual(
            [entry.group_id for entry in entries],
            ["dir_no-forget_free-u"] * 8
            + ["dir_forget_free-u"] * 3
            + ["dir_forget_fixed-u"] * 4
            + ["lav_no-forget_no-u"] * 3
            + ["lav_forget_no-u"] * 3
            + ["lac_no-forget_no-u"] * 3
            + ["lac_forget_no-u"] * 3,
        )
        self.assertEqual(
            [entry.name for entry in entries[11:15]],
            [
                "dir_forget_fixed-u_d-sd-sw-cl-tr",
                "dir_forget_fixed-u_d-sw-cl-tr",
                "dir_forget_fixed-u_d-sd-cl-tr",
                "dir_forget_fixed-u_d-cl-tr",
            ],
        )
        self.assertEqual(len({entry.key for entry in entries}), 27)

    def test_default_output_is_outside_component_figure_directories(self):
        self.assertEqual(
            MODULE.OUTPUT_PATH,
            PROJECT_ROOT
            / "exploration"
            / "figs"
            / "comparison"
            / "accuracy_bic_all_models.png",
        )


if __name__ == "__main__":
    unittest.main()
