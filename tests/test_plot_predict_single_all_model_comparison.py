import importlib.util
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = (
    PROJECT_ROOT
    / "scripts"
    / "descriptive"
    / "plot_predict_single_all_model_comparison.py"
)
SPEC = importlib.util.spec_from_file_location("plot_predict_single_all", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class PredictSingleAllModelComparisonTests(unittest.TestCase):
    def test_registry_contains_all_twenty_seven_models_in_group_order(self):
        entries = MODULE.model_entries()
        self.assertEqual(len(entries), 27)
        self.assertEqual(
            [entry.group_id for entry in entries],
            ["direct"] * 8
            + ["direct_forget"] * 3
            + ["direct_forget_fixed_beta_u"] * 4
            + ["lookahead"] * 3
            + ["lookahead_forget"] * 3
            + ["lookahead_confidence"] * 3
            + ["lookahead_confidence_forget"] * 3,
        )
        self.assertEqual(
            [entry.model_id for entry in entries[11:15]],
            ["all5", "no_side", "no_switch", "no_side_switch"],
        )
        self.assertEqual(len({entry.key for entry in entries}), 27)

    def test_result_count_contracts_match_experiments(self):
        entries = MODULE.model_entries()
        self.assertTrue(
            all(entry.allowed_counts == (200,) for entry in entries[:8])
        )
        self.assertTrue(
            all(entry.allowed_counts == (100, 200) for entry in entries[8:])
        )

    def test_default_output_is_outside_component_figure_directories(self):
        self.assertEqual(
            MODULE.OUTPUT_PATH,
            PROJECT_ROOT
            / "exploration"
            / "02_predict_single"
            / "figs"
            / "exploration_accuracy_bic_comparison_all_models.png",
        )


if __name__ == "__main__":
    unittest.main()
