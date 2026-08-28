from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from uncertainty.model.descriptive.params import DEFAULT_MODEL_SPEC
from uncertainty.outputs import fit_result_path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from uncertainty.plotting import descriptive_summary as plot_script  # noqa: E402


class PlotModelSummaryTests(unittest.TestCase):
    def test_stepwise_metrics_decompose_nll_and_exclude_first_prediction(self) -> None:
        first_probs = np.full(14, 0.5 / 13.0, dtype=np.float64)
        first_probs[0] = 0.5
        later_probs = np.full(14, 0.45 / 12.0, dtype=np.float64)
        later_probs[1] = 0.25
        later_probs[2] = 0.30
        belief_payload = {
            "belief_trajs": [{"fix_prob_seq": [first_probs, later_probs]}],
            "trial_ids": [1],
            "metadata": {
                "trial_filter": "all",
                "trial_id_column": "trial_uid",
            },
        }
        df = plot_script.pd.DataFrame(
            {
                "trial_uid": [1],
                "fixation_seq": [[1, 2]],
                "trial_error": [0],
            }
        )

        metrics = plot_script.compute_stepwise_top1_accuracy(belief_payload, df)

        np.testing.assert_allclose(
            metrics["step_nll_sum"],
            np.array([-np.log(0.5), -np.log(0.25)]),
        )
        self.assertAlmostEqual(metrics["overall_nll"], -np.log(0.5) - np.log(0.25))
        self.assertEqual(metrics["accuracy"][0], 1.0)
        self.assertEqual(metrics["later_accuracy"], 0.0)
        np.testing.assert_array_equal(metrics["step_index"], np.array([1, 2]))
        self.assertEqual(metrics["first_predicted_fixation"], 1)

    def test_conditioned_metrics_use_actual_fixation_numbers_starting_at_two(self) -> None:
        second_probs = np.full(14, 0.5 / 13.0, dtype=np.float64)
        second_probs[1] = 0.5
        belief_payload = {
            "belief_trajs": [{"fix_prob_seq": [second_probs]}],
            "trial_ids": [1],
            "metadata": {
                "trial_filter": "all",
                "trial_id_column": "trial_uid",
            },
        }
        df = plot_script.pd.DataFrame(
            {
                "trial_uid": [1],
                "fixation_seq": [[1, 2]],
                "trial_error": [0],
            }
        )

        metrics = plot_script.compute_stepwise_top1_accuracy(belief_payload, df)

        np.testing.assert_array_equal(metrics["step_index"], np.array([2]))
        self.assertEqual(metrics["first_predicted_fixation"], 2)
        self.assertEqual(metrics["accuracy"][0], 1.0)

    def test_result_path_resolution_uses_flat_model_spec_filename(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            target = fit_result_path(output_dir, "demo", "lbfgsb", DEFAULT_MODEL_SPEC, 7)
            target.touch()

            resolved = plot_script._fit_result_path_from_prefix(
                "demo",
                "lbfgsb",
                output_dir,
                DEFAULT_MODEL_SPEC["update_mode"],
                DEFAULT_MODEL_SPEC["normalization"],
                "side,switch,class",
                DEFAULT_MODEL_SPEC["sigma_prior_mode"],
                DEFAULT_MODEL_SPEC["sigma_prior_value"],
                7,
            )
            self.assertEqual(resolved, target)

    def test_figure_dir_is_flat(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            figs_dir = Path(tmpdir)
            resolved = plot_script._figure_dir(
                figs_dir,
                DEFAULT_MODEL_SPEC["update_mode"],
                DEFAULT_MODEL_SPEC["normalization"],
                "side,switch,class",
                DEFAULT_MODEL_SPEC["sigma_prior_mode"],
                DEFAULT_MODEL_SPEC["sigma_prior_value"],
            )

            self.assertEqual(resolved, figs_dir)

    def test_parser_accepts_comma_separated_grid_values(self) -> None:
        parser = plot_script._build_parser()
        args = parser.parse_args(
            [
                "--file-prefix",
                "Yaya_mask,Xixi",
                "--update-mode",
                "single",
                "--normalization",
                "raw,stepwise_zscore",
                "--biases",
                "side,switch,class;side;none",
            ]
        )

        self.assertEqual(args.file_prefixes, "Yaya_mask,Xixi")
        self.assertEqual(args.update_modes, "single")
        self.assertEqual(args.normalizations, "raw,stepwise_zscore")
        self.assertEqual(plot_script._parse_bias_specs(args.biases), ["side,switch,class", "side", "none"])
        self.assertEqual(args.sigma_prior_mode, "learn")

        with self.assertRaises(ValueError):
            plot_script._parse_choice_values("single,separate", ("single",), "update_mode")

    def test_ordered_behavioral_params_places_u_and_v_pairs_adjacent(self) -> None:
        behavioral_params = {
            "exploration": [
                ("beta_u", 1.0),
                ("beta_v", 2.0),
                ("beta_class1", 3.0),
                ("beta_class2", 4.0),
                ("beta_class3", 5.0),
                ("beta_side", 6.0),
                ("beta_switch", 7.0),
                ("beta_tree", 8.0),
                ("beta_d", 9.0),
            ],
            "choice": [
                ("beta_choice_v", 10.0),
                ("beta_choice_u", 11.0),
            ],
        }

        ordered = plot_script._ordered_behavioral_params(behavioral_params)
        ordered_names = [name for name, _, _ in ordered]

        self.assertEqual(
            ordered_names,
            [
                "beta_u",
                "beta_choice_u",
                "beta_v",
                "beta_choice_v",
                "beta_class1",
                "beta_class2",
                "beta_class3",
                "beta_side",
                "beta_switch",
                "beta_tree",
                "beta_d",
            ],
        )

    def test_extract_behavioral_params_fills_missing_biases_with_zero(self) -> None:
        exploration_payload = {
            "params": {
                "beta_u": 1.0,
                "beta_v": 2.0,
                "beta_d": 3.0,
            }
        }
        choice_payload = {"params": {"beta_choice_u": 4.0, "beta_choice_v": 5.0}}

        params = plot_script.extract_behavioral_params(exploration_payload, choice_payload)
        exploration_params = dict(params["exploration"])

        self.assertEqual(exploration_params["beta_class1"], 0.0)
        self.assertEqual(exploration_params["beta_class2"], 0.0)
        self.assertEqual(exploration_params["beta_class3"], 0.0)
        self.assertEqual(exploration_params["beta_side"], 0.0)
        self.assertEqual(exploration_params["beta_switch"], 0.0)
        self.assertEqual(exploration_params["beta_tree"], 0.0)

    def test_choice_accuracy_uses_stepwise_normalization(self) -> None:
        model_spec = {
            "update_mode": "single",
            "normalization": "stepwise_zscore",
            "enabled_biases": (),
        }
        choice_payload = {
            "params": {"beta_choice_v": 1.0, "beta_choice_u": -0.01},
            "metadata": {"model_spec": model_spec},
        }
        belief_payload = {
            "final_beliefs": [
                {
                    "mu_path": np.array([10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                    "sigma_path": np.array([100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                }
            ],
            "trial_ids": [1],
            "metadata": {
                "trial_filter": "all",
                "trial_id_column": "trial_uid",
                "model_spec": model_spec,
            },
        }
        df = plot_script.pd.DataFrame(
            {
                "trial_uid": [1],
                "chosen_path": [(1, 3, 7)],
                "trial_error": [0],
            }
        )

        metrics = plot_script.compute_choice_accuracy_metrics(choice_payload, belief_payload, df)

        self.assertEqual(metrics["overall_accuracy"], 1.0)

    def test_plot_model_summary_creates_output_file(self) -> None:
        exploration_metrics = {
            "step_index": np.array([1, 2, 3], dtype=np.int64),
            "accuracy": np.array([0.4, 0.3, 0.2], dtype=np.float64),
            "total_counts": np.array([10, 8, 6], dtype=np.int64),
            "overall_accuracy": 0.33,
            "random_accuracy": 1.0 / 14.0,
        }
        choice_metrics = {
            "overall_accuracy": 0.7,
            "random_accuracy": 1.0 / 8.0,
        }
        behavioral_params = {
            "exploration": [
                ("beta_u", 1.0),
                ("beta_v", 0.5),
                ("beta_side", 0.2),
                ("beta_switch", -0.3),
                ("beta_d", 0.1),
            ],
            "choice": [("beta_choice_u", 2.0), ("beta_choice_v", 1.5)],
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "model_summary.png"
            saved_path = plot_script.plot_model_summary(
                exploration_metrics,
                choice_metrics,
                behavioral_params,
                output_path,
                "Demo",
            )

            self.assertEqual(saved_path, output_path)
            self.assertTrue(output_path.exists())


if __name__ == "__main__":
    unittest.main()
