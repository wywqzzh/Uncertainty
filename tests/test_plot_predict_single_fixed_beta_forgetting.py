from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.descriptive.core import plot_exploration_multiseed_analysis as analysis
from scripts.descriptive.predict_single import plot_predict_single_fixed_beta_forgetting as script


class PlotPredictSingleFixedBetaForgettingTests(unittest.TestCase):
    def test_labels_cover_all_fixed_variants(self) -> None:
        self.assertEqual(
            set(script.MODEL_LABELS),
            {variant.model_id for variant in script.fits.VARIANTS},
        )

    def test_default_output_is_isolated(self) -> None:
        args = script.build_parser().parse_args([])
        self.assertEqual(args.output_dir, script.fits.OUTPUT_ROOT / "figs")

    def test_forgetting_validation_allows_dataset_specific_fixed_beta(self) -> None:
        scores = {
            "dataset_a": [
                analysis.FitScore(
                    dataset="dataset_a",
                    fit_seed=1,
                    log_likelihood=-1.0,
                    path=script.fits.OUTPUT_ROOT / "a.joblib",
                    model_spec={"forgetting": True, "fixed_beta_u": 1.2},
                )
            ],
            "dataset_b": [
                analysis.FitScore(
                    dataset="dataset_b",
                    fit_seed=1,
                    log_likelihood=-1.0,
                    path=script.fits.OUTPUT_ROOT / "b.joblib",
                    model_spec={"forgetting": True, "fixed_beta_u": 0.9},
                )
            ],
        }
        self.assertTrue(analysis.validate_score_forgetting(scores))

    def test_variant_loader_prefers_catalog_after_pruning(self) -> None:
        variant = script.fits.VARIANT_BY_ID["no_side"]
        dataset = "Yaya_mask"
        with tempfile.TemporaryDirectory() as tmpdir:
            result_dir = Path(tmpdir) / "data" / variant.model_id
            selected_path = result_dir / dataset / "selected.joblib"
            selected_path.parent.mkdir(parents=True)
            selected_path.touch()
            catalog_scores = {
                dataset: [
                    analysis.FitScore(
                        dataset=dataset,
                        fit_seed=1,
                        log_likelihood=-1.0,
                        path=selected_path,
                        update_mode="single",
                        optimizer_param_keys=("retention",),
                        model_spec={
                            "update_mode": "single",
                            "forgetting": True,
                            "fixed_beta_u": script.fits.EXPECTED_BETA_U[
                                (variant.model_id, dataset)
                            ],
                        },
                    )
                ]
                * script.fits.INITIAL_SEEDS
            }
            selected_score = analysis.FitScore(
                dataset=dataset,
                fit_seed=1,
                log_likelihood=-1.0,
                path=selected_path,
                params={"retention": 0.5},
                update_mode="single",
                optimizer_param_keys=("retention",),
                model_spec={
                    "update_mode": "single",
                    "forgetting": True,
                    "fixed_beta_u": script.fits.EXPECTED_BETA_U[
                        (variant.model_id, dataset)
                    ],
                },
            )
            with (
                patch.object(
                    analysis,
                    "load_catalog_rank_scores",
                    return_value=catalog_scores,
                ),
                patch.object(
                    analysis,
                    "resolve_top_count_mapping",
                    return_value={dataset: 1},
                ),
                patch.object(
                    analysis,
                    "select_top_scores",
                    return_value=[catalog_scores[dataset][0]],
                ),
                patch.object(
                    analysis,
                    "load_all_scores",
                    return_value={dataset: [selected_score]},
                ),
                patch.object(
                    analysis,
                    "discover_result_paths",
                    side_effect=AssertionError("catalog fallback was not used"),
                ),
            ):
                ranked, selected, counts = script._load_variant(
                    variant, (dataset,), workers=1
                )
        self.assertEqual(len(ranked[dataset]), script.fits.INITIAL_SEEDS)
        self.assertEqual(selected[dataset], [selected_score])
        self.assertEqual(counts, {dataset: 1})


if __name__ == "__main__":
    unittest.main()
