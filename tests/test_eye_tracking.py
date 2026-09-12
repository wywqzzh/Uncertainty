"""Numerical and interval checks for independent eye tracking extraction."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.signal import resample

from uncertainty.eye_tracking import (
    FixationConfig,
    _assign_nodes,
    _detect_saccades,
    _prepare_trace,
    _segments,
    extract_fixations,
)


class EyeTrackingTests(unittest.TestCase):
    def setUp(self):
        self.config = FixationConfig(end_event=22)
        self.positions = np.column_stack((np.arange(15) * 10.0, np.zeros(15)))
        self.eye = np.random.default_rng(123).normal(0, 0.01, (300, 2))
        self.events = np.array([[9, 0], [20, 0], [22, 300], [18, 300]], dtype=float)

    def assert_empty(self, result):
        self.assertEqual(result.nodes.shape, (0,))
        self.assertEqual(result.positions.shape, (0, 2))
        self.assertEqual(result.start_ms.shape, (0,))
        self.assertEqual(result.duration_ms.shape, (0,))
        self.assertEqual(result.nodes.dtype, np.dtype(np.int64))
        for values in (result.positions, result.start_ms, result.duration_ms):
            self.assertEqual(values.dtype, np.dtype(np.float64))

    def test_event_window_and_fourier_resampling(self):
        eye = self.eye[:100]
        events = np.array([[9, 1000], [20, 1100], [20, 1120],
                           [22, 1300], [22, 1500], [18, 2000]], dtype=float)
        trace, start = _prepare_trace(eye, events, replace(self.config, resample_method="fourier"))
        self.assertEqual(start, 1100)
        self.assertEqual(trace.shape, (200, 2))
        np.testing.assert_allclose(trace, resample(eye[10:31], 200, axis=0))
        changed = replace(self.config, start_event=9, end_event=18)
        trace, start = _prepare_trace(eye, events, changed)
        self.assertEqual(start, 1000)
        self.assertEqual(trace.shape, (1000, 2))

    def test_default_window_uses_first_22_after_first_20(self):
        events = np.array([[22, 0], [20, 10], [20, 15], [22, 60], [22, 100], [22, 200]])
        trace, start = _prepare_trace(self.eye, events, FixationConfig(
            resample_method="none", sample_rate_hz=1000, sample_start_ms=0))
        self.assertEqual(start, 10)
        np.testing.assert_array_equal(trace, self.eye[10:60])

    def test_linear_interpolation_uses_original_sample_times(self):
        time = np.arange(100) * 10.0
        eye = np.column_stack((time / 100, -time / 50))
        events = np.array([[9, 1000], [20, 1103], [22, 1503], [18, 2000]], dtype=float)
        trace, start = _prepare_trace(eye, events, self.config)
        target = np.arange(103, 503).clip(100, 500)
        np.testing.assert_allclose(trace, np.column_stack((target / 100, -target / 50)))
        self.assertEqual(start, 1103)

    def test_linear_keeps_flat_plateau_despite_neighboring_jump(self):
        eye = np.zeros((100, 2))
        eye[30:70] = [100, -120]
        events = np.array([[9, 0], [20, 0], [22, 990], [18, 1000]], dtype=float)
        linear, _ = _prepare_trace(eye, events, self.config)
        fourier, _ = _prepare_trace(eye, events, replace(self.config, resample_method="fourier"))
        np.testing.assert_array_equal(linear[400:600], np.tile([100, -120], (200, 1)))
        self.assertGreater(np.ptp(fourier[400:600, 0]), .01)

    def test_native_1000_hz_preserves_samples_and_clock(self):
        config = replace(self.config, resample_method="none", sample_rate_hz=1000,
                         sample_start_ms=1)
        events = np.array([[9, 50], [20, 100.3], [22, 130.8], [18, 300]], dtype=float)
        with patch("uncertainty.eye_tracking.resample", side_effect=AssertionError), \
                patch("uncertainty.eye_tracking.np.interp", side_effect=AssertionError):
            trace, start = _prepare_trace(self.eye, events, config)
            detailed = extract_fixations(self.eye, events, self.positions,
                                         config=replace(config, smooth=False), return_debug=True)
        np.testing.assert_array_equal(trace, self.eye[100:130])
        self.assertEqual(start, 101)
        np.testing.assert_array_equal(detailed.debug.time_ms, np.arange(101, 131))
        np.testing.assert_array_equal(detailed.debug.smoothed_positions, self.eye[100:130])
        for rate in (None, 100, 999):
            with self.assertRaises(ValueError):
                replace(config, sample_rate_hz=rate)

    def test_crop_and_target_lengths_are_checked_separately(self):
        events = np.array([[9, 0], [20, 200], [22, 500], [18, 1000]], dtype=float)
        self.assertIsNone(_prepare_trace(self.eye[:10], events, self.config))
        events[2, 1] = 204
        dense = np.tile(self.eye, (7, 1))[:2000]
        self.assertIsNone(_prepare_trace(dense, events, self.config))
        events[1:3, 1] = [200, 250]
        prepared = _prepare_trace(self.eye[:100], events, self.config)
        self.assertEqual(prepared[0].shape, (50, 2))

    def test_segments_include_edges_and_single_samples(self):
        for mask, expected in (
            ([], []), ([False, False], []), ([True], [[0, 1]]),
            ([True, True], [[0, 2]]),
            ([True, False, True, True, False, True], [[0, 1], [2, 4], [5, 6]]),
        ):
            with self.subTest(mask=mask):
                result = _segments(np.array(mask, dtype=bool))
                np.testing.assert_array_equal(result, np.array(expected, dtype=int).reshape(-1, 2))

    def test_smoothing_uses_truncated_windows_without_mutating_input(self):
        original = self.eye.copy()
        smoothed, _, _, _ = _detect_saccades(self.eye, self.config)
        expected = np.array([
            self.eye[max(0, i-2):min(len(self.eye), i+3)].mean(axis=0)
            for i in range(len(self.eye))
        ])
        np.testing.assert_allclose(smoothed, expected, atol=1e-15)
        np.testing.assert_array_equal(self.eye, original)
        unsmoothed, _, _, _ = _detect_saccades(self.eye, replace(self.config, smooth=False))
        np.testing.assert_array_equal(unsmoothed, original)

    def test_velocity_and_robust_threshold_match_formulas(self):
        indices = np.arange(20, dtype=float)
        trace = np.column_stack((indices**2, 3 * indices**2))
        config = replace(self.config, smooth=False, merge_gap_ms=0,
                         min_saccade_duration_ms=0, min_saccade_amplitude=0)
        with patch("uncertainty.eye_tracking.np.nanmedian", wraps=np.nanmedian) as median:
            _, _, _, mask = _detect_saccades(trace, config)
        expected = np.column_stack((2 * indices, 6 * indices)) * 1000
        expected[:2] = expected[2]
        expected[-2:] = expected[-3]
        np.testing.assert_allclose(median.call_args_list[0].args[0], expected)
        center = np.median(expected, axis=0)
        scale = np.sqrt(np.median((expected - center)**2, axis=0))
        candidates = np.sum((expected / (4 * scale))**2, axis=1) > 1
        np.testing.assert_array_equal(mask, candidates)

    def test_merge_uses_candidate_sample_gap_not_empty_run_length(self):
        config = replace(self.config, smooth=False, min_saccade_amplitude=0)
        for right_start, expected in ((27, [[2, 33]]), (28, [[2, 8], [28, 34]])):
            # The first candidate ends at sample 7; these gaps are 20 and 21 ms.
            candidates = np.array([[2, 8], [right_start, right_start + 6]])
            with patch("uncertainty.eye_tracking._segments", return_value=candidates):
                _, _, _, mask = _detect_saccades(self.eye, config)
            np.testing.assert_array_equal(_segments(mask), expected)

    def test_multiple_short_gaps_merge_before_duration_filtering(self):
        candidates = np.array([[2, 4], [6, 8], [10, 12]])
        config = replace(self.config, smooth=False, min_saccade_amplitude=0)
        with patch("uncertainty.eye_tracking._segments", return_value=candidates):
            _, _, _, mask = _detect_saccades(self.eye, config)
        np.testing.assert_array_equal(_segments(mask), [[2, 12]])

    def test_duration_and_amplitude_strict_boundaries(self):
        config = replace(self.config, smooth=False)
        for duration, displacement, retained in ((5, 3.0, False), (6, 3.0, True),
                                                 (6, 2.5, False), (6, 2.5001, True)):
            with self.subTest(duration=duration, displacement=displacement):
                trace = self.eye.copy()
                start, stop = 50, 50 + duration
                trace[start] = [0, 0]
                trace[stop - 1] = [displacement, 0]
                with patch("uncertainty.eye_tracking._segments", return_value=np.array([[start, stop]])):
                    _, _, _, mask = _detect_saccades(trace, config)
                self.assertEqual(bool(mask.any()), retained)
                self.assertEqual(int(mask.sum()), duration if retained else 0)

    def test_fixations_partition_trace_and_average_only_their_samples(self):
        mask = np.zeros(300, dtype=bool)
        mask[37:64] = True
        mask[197:224] = True
        # Prescribed detector output isolates extraction and averaging boundaries.
        with patch("uncertainty.eye_tracking._detect_saccades",
                   return_value=(self.eye, np.zeros_like(self.eye), mask, mask)):
            result = extract_fixations(self.eye, self.events, self.positions)
        np.testing.assert_array_equal(result.start_ms, [0, 64, 224])
        np.testing.assert_array_equal(result.duration_ms, [37, 133, 76])
        expected = np.array([self.eye[:37].mean(axis=0), self.eye[64:197].mean(axis=0),
                             self.eye[224:].mean(axis=0)])
        np.testing.assert_allclose(result.positions, expected)
        self.assertEqual(result.duration_ms.sum() + mask.sum(), 300)
        coverage = np.zeros(300, dtype=int)
        for start, stop in np.vstack((_segments(mask), _segments(~mask))):
            coverage[start:stop] += 1
        np.testing.assert_array_equal(coverage, np.ones(300, dtype=int))

    def test_one_sample_fixation_and_full_saccade_trace(self):
        mask = np.ones(300, dtype=bool)
        mask[17] = False
        with patch("uncertainty.eye_tracking._detect_saccades",
                   return_value=(self.eye, np.zeros_like(self.eye), mask, mask)):
            result = extract_fixations(self.eye, self.events, self.positions)
            np.testing.assert_array_equal(result.start_ms, [17])
            np.testing.assert_array_equal(result.duration_ms, [1])
            np.testing.assert_array_equal(result.positions, self.eye[[17]])
            mask[17] = True
            self.assert_empty(extract_fixations(self.eye, self.events, self.positions))

    def test_roi_boundary_overlap_center_blank_and_repeated_nodes(self):
        positions = self.positions.copy()
        positions[1] = [1, 0]
        means = np.array([[0, 0], [0.9, 0], [20, 0], [20, 0], [21, 0], [200, 0]])
        np.testing.assert_array_equal(_assign_nodes(means, positions, 1), [0, 0, 2, 2, 2, -1])
        self.assertEqual(_assign_nodes(np.empty((0, 2)), positions, 1).shape, (0,))

    def test_public_output_preserves_repeated_nodes_and_time_offset(self):
        events = self.events.copy()
        events[:, 1] += 1000
        mask = np.zeros(300, dtype=bool)
        mask[10:20] = True
        trace = np.tile(self.positions[2], (300, 1))
        with patch("uncertainty.eye_tracking._detect_saccades",
                   return_value=(trace, np.zeros_like(trace), mask, mask)):
            result = extract_fixations(self.eye, events, self.positions)
        np.testing.assert_array_equal(result.nodes, [2, 2])
        np.testing.assert_array_equal(result.start_ms, [1000, 1020])
        np.testing.assert_array_equal(result.duration_ms, [10, 280])
        self.assertEqual(result.nodes.dtype, np.dtype(np.int64))
        for array in (result.positions, result.start_ms, result.duration_ms):
            self.assertEqual(array.dtype, np.dtype(np.float64))

    def test_valid_detection_without_saccades_is_one_fixation(self):
        for config in (replace(self.config, velocity_factor=1e6),
                       replace(self.config, min_saccade_amplitude=1e6)):
            result = extract_fixations(self.eye, self.events, self.positions, config=config)
            np.testing.assert_array_equal(result.nodes, [0])
            np.testing.assert_array_equal(result.start_ms, [0])
            np.testing.assert_array_equal(result.duration_ms, [300])

    def test_unusable_recordings_return_consistently_shaped_empty_arrays(self):
        missing = self.events[self.events[:, 0] != 22]
        reversed_window = np.array([[9, 0], [22, 100], [20, 200], [18, 300]], dtype=float)
        cases = [(self.eye[:0], self.events), (self.eye, self.events[:0]),
                 (self.eye, missing), (self.eye, reversed_window),
                 (np.zeros_like(self.eye), self.events), (self.eye[:5], self.events)]
        bad_eye = self.eye.copy()
        bad_eye[50, 0] = np.nan
        cases.append((bad_eye, self.events))
        bad_events = self.events.copy()
        bad_events[1, 1] = np.inf
        cases.append((self.eye, bad_events))
        for eye, events in cases:
            with self.subTest(shape=eye.shape, events=events):
                self.assert_empty(extract_fixations(eye, events, self.positions))

    def test_invalid_shapes_coordinates_and_parameters_raise(self):
        for eye, events, positions in ((self.eye.T, self.events, self.positions),
                                       (self.eye, self.events.T, self.positions),
                                       (self.eye, self.events, self.positions[1:]),
                                       (self.eye, self.events, self.positions * np.nan)):
            with self.assertRaises(ValueError):
                extract_fixations(eye, events, positions)
        for settings in ({"smooth_window": 4}, {"smooth_window": 0}, {"smooth_window": 2.5},
                         {"velocity_factor": 0}, {"roi_radius": np.inf},
                         {"merge_gap_ms": -1}, {"min_saccade_duration_ms": -1},
                         {"min_saccade_amplitude": -1}, {"max_velocity": 0},
                         {"start_event": 20.5}, {"smooth": 1}, {"resample_method": "cubic"}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                FixationConfig(**settings)

    def test_microsaccade_filter_is_optional_and_excludes_fast_samples(self):
        with patch("uncertainty.eye_tracking.np.nanmedian", wraps=np.nanmedian) as median:
            detected = _detect_saccades(self.eye, replace(self.config, smooth=False,
                                                        microsaccade=True, max_velocity=10))
        velocity = median.call_args_list[0].args[0]
        self.assertTrue(np.any(np.isnan(velocity)))
        self.assertTrue(np.all(np.linalg.norm(velocity[np.isfinite(velocity[:, 0])], axis=1) <= 10))
        self.assertIsNotNone(detected[-1])
        self.assertIsNone(_detect_saccades(self.eye, replace(self.config, microsaccade=True,
                                                            max_velocity=1e-12))[-1])

    def test_debug_is_opt_in_and_does_not_change_extraction(self):
        events = self.events.copy()
        events[:, 1] += 1000
        for config in (self.config, replace(self.config, smooth=False),
                       replace(self.config, min_saccade_amplitude=1e6),
                       replace(self.config, microsaccade=True, max_velocity=10)):
            with self.subTest(config=config):
                plain = extract_fixations(self.eye, events, self.positions, config=config)
                detailed = extract_fixations(self.eye, events, self.positions,
                                             config=config, return_debug=True)
                self.assertIsNone(plain.debug)
                for field in ("nodes", "positions", "start_ms", "duration_ms"):
                    np.testing.assert_array_equal(getattr(plain, field), getattr(detailed, field))
                debug = detailed.debug
                np.testing.assert_array_equal(debug.time_ms, np.arange(1000, 1300))
                self.assertEqual(debug.smoothed_positions.shape, (300, 2))
                self.assertEqual(debug.velocity.shape, (300, 2))
                for mask in (debug.candidate_mask, debug.saccade_mask, debug.fixation_mask):
                    self.assertEqual(mask.shape, (300,))
                    self.assertEqual(mask.dtype, np.dtype(bool))
                np.testing.assert_array_equal(debug.fixation_mask, ~debug.saccade_mask)
                intervals = _segments(debug.fixation_mask)
                np.testing.assert_array_equal(detailed.start_ms, 1000 + intervals[:, 0])
                np.testing.assert_array_equal(detailed.duration_ms, intervals[:, 1] - intervals[:, 0])
                np.testing.assert_allclose(debug.speed, np.linalg.norm(debug.velocity, axis=1))
                smoothed = debug.smoothed_positions
                expected_velocity = (smoothed[4:] + smoothed[3:-1]
                                     - smoothed[1:-3] - smoothed[:-4]) / 0.006
                np.testing.assert_allclose(debug.velocity[2:-2], expected_velocity)
                self.assertTrue(np.all(np.isfinite(debug.velocity)))

    def test_debug_retains_failed_detection_without_false_fixation_labels(self):
        result = extract_fixations(np.zeros_like(self.eye), self.events, self.positions,
                                   return_debug=True)
        self.assert_empty(result)
        np.testing.assert_array_equal(result.debug.smoothed_positions, np.zeros_like(self.eye))
        np.testing.assert_array_equal(result.debug.velocity, np.zeros_like(self.eye))
        self.assertIsNone(result.debug.candidate_mask)
        self.assertIsNone(result.debug.saccade_mask)
        self.assertIsNone(result.debug.fixation_mask)
        invalid = extract_fixations(self.eye, self.events[:1], self.positions, return_debug=True)
        self.assert_empty(invalid)
        self.assertIsNone(invalid.debug)

    def test_debug_is_available_when_all_samples_are_saccades(self):
        mask = np.ones(300, dtype=bool)
        with patch("uncertainty.eye_tracking._detect_saccades",
                   return_value=(self.eye, np.zeros_like(self.eye), mask, mask)):
            result = extract_fixations(self.eye, self.events, self.positions, return_debug=True)
        self.assert_empty(result)
        self.assertTrue(np.all(result.debug.saccade_mask))
        self.assertFalse(np.any(result.debug.fixation_mask))

    def test_end_to_end_motion_rejects_small_saccade_and_preserves_input(self):
        trace = np.random.default_rng(4321).normal(0, 0.002, (300, 2))
        for start, stop, delta in ((40, 60, [4, 3]), (120, 130, [0.3, 0.2]),
                                   (200, 220, [-4, -3])):
            fraction = np.clip((np.arange(300) - start) / (stop - start), 0, 1)
            trace += fraction[:, None] * np.array(delta)
        original = trace.copy()
        result = extract_fixations(trace, self.events, self.positions)
        np.testing.assert_array_equal(result.start_ms, [0, 64, 224])
        np.testing.assert_array_equal(result.duration_ms, [37, 133, 76])
        self.assertEqual(result.positions.shape, (3, 2))
        self.assertTrue(np.all(np.isfinite(result.positions)))
        np.testing.assert_array_equal(trace, original)
        debug = extract_fixations(trace, self.events, self.positions, return_debug=True).debug
        np.testing.assert_array_equal(_segments(debug.saccade_mask), [[37, 64], [197, 224]])
        self.assertTrue(np.any(debug.candidate_mask[117:134]))
        self.assertFalse(np.any(debug.saccade_mask[117:134]))
        self.assertTrue(np.all(debug.fixation_mask[117:134]))


if __name__ == "__main__":
    unittest.main()
