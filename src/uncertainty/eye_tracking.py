"""Extract fixation nodes, positions and times from one trial's eye trace."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.signal import resample


@dataclass(frozen=True)
class FixationConfig:
    """Detection settings; time thresholds are in ms and positions in degrees."""

    start_event: int = 20
    end_event: int = 22
    smooth: bool = True
    smooth_window: int = 5
    velocity_factor: float = 4.0
    merge_gap_ms: float = 20.0
    min_saccade_duration_ms: float = 5.0
    min_saccade_amplitude: float = 2.5
    roi_radius: float = 2.5
    microsaccade: bool = False
    max_velocity: float = 30.0
    resample_method: str = "linear"
    sample_rate_hz: float | None = None
    sample_start_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.resample_method not in ("linear", "fourier", "none"):
            raise ValueError("resample_method must be 'linear', 'fourier' or 'none'")
        if self.sample_rate_hz is not None and (not np.isfinite(self.sample_rate_hz) or self.sample_rate_hz <= 0):
            raise ValueError("sample_rate_hz must be finite and positive")
        if not np.isfinite(self.sample_start_ms):
            raise ValueError("sample_start_ms must be finite")
        if self.resample_method == "none" and self.sample_rate_hz != 1000:
            raise ValueError("Skipping resampling requires an explicit sample_rate_hz=1000")
        for name in ("start_event", "end_event", "smooth_window"):
            if not isinstance(getattr(self, name), (int, np.integer)):
                raise ValueError(f"{name} must be an integer")
        if self.smooth_window < 1 or self.smooth_window % 2 == 0:
            raise ValueError("smooth_window must be a positive odd integer")
        for name in ("smooth", "microsaccade"):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise ValueError(f"{name} must be boolean")
        for name in ("velocity_factor", "roi_radius", "max_velocity"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("merge_gap_ms", "min_saccade_duration_ms", "min_saccade_amplitude"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")


@dataclass(frozen=True)
class FixationDebug:
    """Sample-aligned exploration data at 1000 Hz.

    All arrays share N time samples: positions and velocity are (N, 2),
    time_ms, speed and masks are (N,). Index i always refers to time_ms[i].
    Velocity (degrees/s) is derived from smoothed positions, before optional
    microsaccade exclusion. Masks are None when detection could not complete;
    otherwise fixation_mask is the complement of the final saccade_mask,
    including center and blank fixations. candidate_mask precedes merging.
    """

    time_ms: np.ndarray
    smoothed_positions: np.ndarray
    velocity: np.ndarray
    speed: np.ndarray
    candidate_mask: np.ndarray | None
    saccade_mask: np.ndarray | None
    fixation_mask: np.ndarray | None


@dataclass(frozen=True)
class FixationResult:
    """Aligned arrays, with node -1 for blank, 0 for center, and 1..14 for nodes."""

    nodes: np.ndarray
    positions: np.ndarray
    start_ms: np.ndarray
    duration_ms: np.ndarray
    debug: FixationDebug | None = None


def _prepare_trace(
    eye: np.ndarray, events: np.ndarray, config: FixationConfig,
) -> tuple[np.ndarray, float] | None:
    """Crop the event window and resample its positions to 1000 Hz."""
    times = events[:, 1]
    if times[-1] <= times[0] or np.any(np.diff(times) < 0):
        return None
    starts = times[events[:, 0] == config.start_event]
    if not starts.size:
        return None
    ends = times[(events[:, 0] == config.end_event) & (times > starts[0])]
    if not ends.size:
        return None
    start_ms, end_ms = float(starts[0]), float(ends[0])
    if config.resample_method == "none":
        first = max(0, int(np.ceil(start_ms - config.sample_start_ms)))
        stop = min(len(eye), int(np.ceil(end_ms - config.sample_start_ms)))
        if stop - first < 6:
            return None
        return eye[first:stop], config.sample_start_ms + first
    source_rate = config.sample_rate_hz or len(eye) / ((times[-1] - times[0]) / 1000.0)
    origin = config.sample_start_ms if config.sample_rate_hz is not None else times[0]
    first = int(round((start_ms - origin) * source_rate / 1000.0))
    last = int(round((end_ms - origin) * source_rate / 1000.0))
    first = max(0, min(first, len(eye) - 1))
    last = max(0, min(last, len(eye) - 1))
    target_count = int(round(end_ms - start_ms))
    if first >= last or last - first + 1 < 6 or target_count < 6:
        return None
    cropped = eye[first:last + 1]
    if config.resample_method == "fourier":
        return resample(cropped, target_count, axis=0), start_ms
    source_times = origin + np.arange(first, last + 1) * 1000.0 / source_rate
    target_times = start_ms + np.arange(target_count)
    trace = np.column_stack([
        np.interp(target_times, source_times, cropped[:, axis]) for axis in range(2)
    ])
    return trace, start_ms


def _segments(mask: np.ndarray) -> np.ndarray:
    """Return contiguous True intervals as [start, stop), including edge runs."""
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _detect_saccades(
    trace: np.ndarray, config: FixationConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Return positions, velocity, candidate and final masks; failed masks are None."""
    count = len(trace)
    if config.smooth:
        half = config.smooth_window // 2
        indices = np.arange(count)
        starts = np.maximum(0, indices - half)
        stops = np.minimum(count, indices + half + 1)
        cumulative = np.vstack((np.zeros((1, 2)), np.cumsum(trace, axis=0)))
        trace = (cumulative[stops] - cumulative[starts]) / (stops - starts)[:, None]

    velocity = np.empty_like(trace)
    velocity[2:-2] = (trace[4:] + trace[3:-1] - trace[1:-3] - trace[:-4]) / 0.006
    velocity[:2] = velocity[2]
    velocity[-2:] = velocity[-3]
    detection_velocity = velocity
    if config.microsaccade:
        detection_velocity = velocity.copy()
        detection_velocity[np.linalg.norm(velocity, axis=1) > config.max_velocity] = np.nan
        if not np.any(np.isfinite(detection_velocity[:, 0])):
            return trace, velocity, None, None
    median = np.nanmedian(detection_velocity, axis=0)
    scale = np.sqrt(np.nanmedian((detection_velocity - median) ** 2, axis=0))
    if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
        return trace, velocity, None, None
    candidates = np.sum((detection_velocity / (config.velocity_factor * scale)) ** 2, axis=1) > 1

    # Compare the next start with the previous last sample, not its exclusive stop.
    merged: list[list[int]] = []
    for start, stop in _segments(candidates):
        if merged and start - (merged[-1][1] - 1) <= config.merge_gap_ms:
            merged[-1][1] = stop
        else:
            merged.append([start, stop])

    saccades = np.zeros(count, dtype=bool)
    for start, stop in merged:
        duration_ms = stop - start
        amplitude = np.linalg.norm(trace[stop - 1] - trace[start])
        if (duration_ms > config.min_saccade_duration_ms
                and amplitude > config.min_saccade_amplitude):
            saccades[start:stop] = True
    return trace, velocity, candidates, saccades


def _assign_nodes(
    fixation_positions: np.ndarray, positions: np.ndarray, radius: float,
) -> np.ndarray:
    """Assign the lowest-index containing ROI, rather than the nearest node."""
    delta = fixation_positions[:, None, :] - positions[None, :, :]
    within = np.sum(delta * delta, axis=2) <= radius * radius
    return np.where(within.any(axis=1), within.argmax(axis=1), -1).astype(np.int64)


def extract_fixations(
    eye: np.ndarray,
    events: np.ndarray,
    positions: np.ndarray,
    *,
    config: FixationConfig | None = None,
    return_debug: bool = False,
) -> FixationResult:
    """Extract one trial without filtering center, blank, or repeated nodes.

    Inputs are eye (T, 2) in degrees, events (J, 2) as code/time in ms,
    and positions (15, 2), with center at row 0. Event times must be ordered.
    Unless sample_rate_hz is provided, the original sample rate is estimated
    from the first and last event times. An explicit rate uses sample_start_ms
    as the time of eye[0], on the same clock as the events.
    Each resampled position represents one 1 ms time cell.
    Linear interpolation is the default, using the inferred original sample
    times; outside the cropped sample range it holds the endpoint value.
    The optional Fourier method retains the original periodic resampling.
    With method 'none' and a known 1000 Hz rate, samples in [start, end) are
    used unchanged; debug times start at the first retained original sample.

    Malformed shapes, coordinates and settings raise ValueError. Missing or
    unusable recordings return empty arrays. Valid detection with no retained
    saccades returns one fixation covering the complete exploration window.

    With return_debug=True, result.debug contains sample times, smoothed
    positions, velocity, speed and candidate/final masks. No extra smoothing
    is applied to velocity. A failed detector still returns positions and
    velocity, with masks set to None. If the trace cannot be prepared, debug
    is None. By default intermediate arrays are not retained in the result.
    """
    if config is None:
        config = FixationConfig()
    eye = np.asarray(eye, dtype=np.float64)
    events = np.asarray(events, dtype=np.float64)
    positions = np.asarray(positions, dtype=np.float64)
    if eye.ndim != 2 or eye.shape[1] != 2:
        raise ValueError("eye must have shape (T, 2)")
    if events.ndim != 2 or events.shape[1] != 2:
        raise ValueError("events must have shape (J, 2)")
    if positions.shape != (15, 2) or not np.all(np.isfinite(positions)):
        raise ValueError("positions must be finite with shape (15, 2)")

    empty = FixationResult(np.empty(0, dtype=np.int64), np.empty((0, 2)),
                           np.empty(0), np.empty(0))
    if (not len(eye) or not len(events) or not np.all(np.isfinite(eye))
            or not np.all(np.isfinite(events))):
        return empty
    prepared = _prepare_trace(eye, events, config)
    if prepared is None:
        return empty
    trace, start_ms = prepared
    smoothed, velocity, candidates, saccades = _detect_saccades(trace, config)
    if return_debug:
        empty = replace(empty, debug=FixationDebug(
            time_ms=start_ms + np.arange(len(smoothed), dtype=np.float64),
            smoothed_positions=smoothed,
            velocity=velocity,
            speed=np.linalg.norm(velocity, axis=1),
            candidate_mask=candidates,
            saccade_mask=saccades,
            fixation_mask=None if saccades is None else ~saccades,
        ))
    if saccades is None:
        return empty
    intervals = _segments(~saccades)
    if not len(intervals):
        return empty

    means = np.array([smoothed[start:stop].mean(axis=0) for start, stop in intervals])
    return FixationResult(
        nodes=_assign_nodes(means, positions, config.roi_radius),
        positions=means,
        start_ms=start_ms + intervals[:, 0],
        duration_ms=(intervals[:, 1] - intervals[:, 0]).astype(np.float64),
        debug=empty.debug,
    )
