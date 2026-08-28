from __future__ import annotations

import unittest

from scripts.descriptive.predict_single import (
    plot_predict_single_sigma_beta_sensitivity as script,
)


class PlotPredictSingleSigmaBetaSensitivityTests(unittest.TestCase):
    def test_registered_caps_stop_at_3200(self) -> None:
        self.assertEqual(script.SIGMA_CAPS, (200.0, 800.0, 1600.0, 3200.0))
        self.assertEqual(max(script.SIGMA_CAPS), 3200.0)

    def test_model_labels_cover_all_variants(self) -> None:
        self.assertEqual(
            set(script.MODEL_LABELS),
            {variant.model_id for variant in script.fixed.VARIANTS},
        )


if __name__ == "__main__":
    unittest.main()
