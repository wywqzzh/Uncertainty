from __future__ import annotations

import unittest

import numpy as np

from scripts.descriptive import calibrate_lookahead_confidence as calibration


class LookaheadConfidenceCalibrationTests(unittest.TestCase):
    def test_default_grid_matches_formal_stability_gate(self) -> None:
        args = calibration.build_parser().parse_args(["--result-path", "fit.joblib"])
        self.assertEqual(args.samples, "64,128,256,512")
        self.assertEqual(args.quadrature_orders, "5,7")
        self.assertEqual(args.reference_samples, 4096)
        self.assertEqual(args.reference_quadrature_order, 11)

    def test_candidate_summary_identifies_exact_match(self) -> None:
        values = np.asarray([[0.1, 0.3, 0.2], [0.7, 0.2, 0.1]])
        rank, top, error = calibration.summarize_candidate(values, values.copy())
        self.assertAlmostEqual(rank, 1.0)
        self.assertAlmostEqual(top, 1.0)
        self.assertAlmostEqual(error, 0.0)

    def test_cross_seed_top_agreement_requires_every_seed_to_match(self) -> None:
        first = np.asarray([[0.3, 0.1], [0.1, 0.3]])
        second = np.asarray([[0.4, 0.2], [0.4, 0.2]])
        self.assertAlmostEqual(
            calibration.cross_seed_top_agreement((first, second)),
            0.5,
        )

    def test_parse_ints_rejects_empty_and_nonpositive_values(self) -> None:
        self.assertEqual(calibration.parse_ints("64,128", "samples"), (64, 128))
        for value in ("", "0", "1,-2"):
            with self.assertRaises(ValueError):
                calibration.parse_ints(value, "samples")


if __name__ == "__main__":
    unittest.main()
