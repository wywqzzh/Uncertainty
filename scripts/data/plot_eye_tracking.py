"""Inspect one raw BHV trial; save overview PNGs and pairs/ under trial/method/."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import h5py
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.patches import Circle
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from uncertainty.eye_tracking import FixationConfig, FixationResult, extract_fixations


def load_trial(path: Path, trial: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Read a one-based trial index and its BHV screen layout (degrees)."""
    with h5py.File(path, "r") as handle:
        behavior = handle["BHV"]
        if not 1 <= trial <= behavior["Eye"].shape[1]:
            raise ValueError("trial index is outside this file")

        def read(value):
            if isinstance(value, h5py.Reference):
                value = handle[value]
            while isinstance(value, h5py.Dataset) and h5py.check_dtype(ref=value.dtype) and value.size == 1:
                value = handle[value[()].item()]
            return value

        eye = np.asarray(read(behavior["Eye"][0, trial - 1]), dtype=float).T
        events = np.asarray(read(behavior["event_marker_time"][0, trial - 1]), dtype=float).T
        changes = read(behavior["VariableChanges"][0, trial - 1])
        distance = float(np.asarray(read(changes["target_dist"])).item())
        radius = float(np.asarray(read(changes["hold_radius"])).item())

    # BHV display layout: terminal branches are vertical or horizontal.
    a = 1 + np.sqrt(3) / 2
    positions = distance * np.array([
        [0, 0], [-1, 0], [1, 0], [-a, .5], [-a, -.5], [a, .5], [a, -.5],
        [-a, 1.5], [-a - 1, .5], [-a - 1, -.5], [-a, -1.5],
        [a, 1.5], [a + 1, .5], [a + 1, -.5], [a, -1.5],
    ])
    return eye, events, positions, radius


def plot_trial(
    result: FixationResult, eye: np.ndarray, events: np.ndarray,
    positions: np.ndarray, config: FixationConfig, title: str, output: Path,
) -> tuple[Path, Path]:
    """Save spatial and sample-aligned temporal diagnostics without filtering nodes."""
    debug = result.debug
    if debug is None or debug.saccade_mask is None:
        raise ValueError("This trial has no valid detection; choose another trial.")
    output.mkdir(parents=True, exist_ok=True)
    blue, orange = "#1675a9", "#d77520"
    time = debug.time_ms - debug.time_ms[0]
    duration = time[-1] + 1
    sequence = " > ".join(map(str, result.nodes)) or "none"

    fig, (ax, overview) = plt.subplots(1, 2, figsize=(14, 7), layout="constrained",
                                      gridspec_kw={"width_ratios": [3, 1]})
    parents = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6]
    for node, parent in enumerate(parents, 1):
        ax.plot(*positions[[parent, node]].T, color="0.8", lw=1, zorder=0)
    for node, xy in enumerate(positions):
        ax.add_patch(Circle(xy, config.roi_radius, fill=False, ec="0.75", lw=.8))
        ax.text(*xy, str(node), ha="center", va="center", fontsize=11,
                bbox=dict(facecolor="white", edgecolor="none", alpha=.85), zorder=5)
    ax.plot(*debug.smoothed_positions.T, color="0.8", lw=.6)
    for mask, color, label in ((debug.saccade_mask, orange, "Saccade"),
                               (debug.fixation_mask, blue, "Fixation")):
        ax.scatter(*debug.smoothed_positions[mask].T, s=3, color=color, label=label)
    ax.scatter(*result.positions.T, marker="x", s=45, color="black", label="Fixation mean", zorder=6)
    ax.set(xlabel="Horizontal position (deg)", ylabel="Vertical position (deg)",
           title="Task-area detail", aspect="equal",
           xlim=(positions[:, 0].min() - config.roi_radius - 1,
                 positions[:, 0].max() + config.roi_radius + 1),
           ylim=(positions[:, 1].min() - config.roi_radius - 1,
                 positions[:, 1].max() + config.roi_radius + 1))
    ax.legend(loc="upper center", ncol=3, fontsize=9)
    overview.plot(*debug.smoothed_positions.T, color=orange, lw=.7)
    overview.scatter(*positions.T, s=8, color=blue)
    overview.set(title="Full trace (no clipping)", xlabel="X (deg)", ylabel="Y (deg)", aspect="equal")
    fig.suptitle(title, fontsize=12)
    fig.supxlabel(f"Extracted nodes: {sequence}\n0 = center; -1 = blank; repeats retained", fontsize=10)
    spatial_path = output / "spatial_trace.png"
    fig.savefig(spatial_path, dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(5, 1, figsize=(15, 12), sharex=True, layout="constrained",
                             gridspec_kw={"height_ratios": [1, 1, 1.3, .65, 1.2]})
    # Use the same inferred source clock as the extractor, before resampling.
    rate = config.sample_rate_hz or len(eye) * 1000 / (events[-1, 1] - events[0, 1])
    origin = config.sample_start_ms if config.sample_rate_hz is not None else events[0, 1]
    raw_time = origin + np.arange(len(eye)) * 1000 / rate - debug.time_ms[0]
    selected = (raw_time >= 0) & (raw_time < duration)
    for dim, ax in enumerate(axes[:2]):
        ax.plot(raw_time[selected], eye[selected, dim], ".", ms=2, color="0.6", label="Raw samples")
        label = "Smoothed (native samples)" if config.resample_method == "none" else "Resampled + smoothed"
        ax.plot(time, debug.smoothed_positions[:, dim], color=blue, lw=1, label=label)
        ax.set_ylabel(f"{'X' if dim == 0 else 'Y'} (deg)")
        ax.legend(loc="upper right", fontsize=8, ncol=2)
    axes[2].plot(time, debug.velocity[:, 0], lw=.7, color=blue, label="Vx")
    axes[2].plot(time, debug.velocity[:, 1], lw=.7, color="#769c46", label="Vy")
    axes[2].plot(time, debug.speed, lw=.9, color=orange, label="Speed")
    axes[2].set_ylabel("Velocity (deg/s)")
    axes[2].legend(loc="upper right", ncol=3, fontsize=8)
    masks = np.vstack((debug.candidate_mask, debug.saccade_mask, debug.fixation_mask))
    axes[3].imshow(masks, aspect="auto", interpolation="nearest",
                   extent=(0, duration, 2.5, -.5), vmin=0, vmax=1,
                   cmap=ListedColormap(["#f1f1f1", blue]))
    axes[3].set_yticks([0, 1, 2], ["Candidate saccade", "Final saccade", "Final fixation"])
    axes[3].set_title("Blue = true; gray = false", loc="left", fontsize=9)
    for node, start, length in zip(result.nodes, result.start_ms, result.duration_ms):
        start -= debug.time_ms[0]
        axes[4].plot([start, start + length], [node, node], color=blue, lw=3, solid_capstyle="butt")
    axes[4].set_yticks([-1, 0, *range(1, 15)], ["blank", "center", *map(str, range(1, 15))])
    axes[4].tick_params(axis="y", labelsize=8)
    axes[4].set(ylabel="Fixation node", xlabel="Time since exploration start (ms)", ylim=(-2, 15))
    for ax in axes:
        ax.set_xlim(0, duration)
        if ax is not axes[3]:
            ax.grid(axis="x", alpha=.2)
    fig.suptitle(f"{title}\nExploration: first event {config.start_event} to first subsequent event {config.end_event}; "
                 f"{len(time)} samples at 1000 Hz", fontsize=12)
    temporal_path = output / "time_trace.png"
    fig.savefig(temporal_path, dpi=160)
    plt.close(fig)
    return spatial_path, temporal_path


def plot_pairs(
    result: FixationResult, positions: np.ndarray, config: FixationConfig,
    title: str, output: Path,
) -> list[Path]:
    """Pair each fixation with its following saccade; retain unpaired edge runs."""
    debug = result.debug
    if debug is None or debug.saccade_mask is None:
        raise ValueError("Segment plots require valid detection with debug data.")
    folder = output / "pairs"
    folder.mkdir(parents=True, exist_ok=True)
    intervals = np.flatnonzero(np.diff(np.r_[False, debug.fixation_mask, False])).reshape(-1, 2)
    pairs = []
    if debug.saccade_mask[0]:
        leading_stop = int(intervals[0, 0]) if len(intervals) else len(debug.time_ms)
        pairs.append((0, 0, leading_stop, None))
    for index, (start, split) in enumerate(intervals):
        stop = int(intervals[index + 1, 0]) if index + 1 < len(intervals) else len(debug.time_ms)
        pairs.append((int(start), int(split), stop, int(result.nodes[index])))
    files = []
    for index, (start, split, stop, node) in enumerate(pairs, 1):
        xy = debug.smoothed_positions[start:stop]
        elapsed = debug.time_ms[start:stop] - debug.time_ms[start]
        fig, ax = plt.subplots(figsize=(10, 7), layout="constrained")
        ax.scatter(*positions.T, s=22, color="0.6", zorder=1)
        for number, position in enumerate(positions):
            ax.annotate("0 (center)" if number == 0 else str(number), position, xytext=(5, 5),
                        textcoords="offset points", color="0.3", fontsize=10)
        if node is not None and node >= 0:
            ax.add_patch(Circle(positions[node], config.roi_radius,
                                fill=False, ec="#518caa", lw=1.2))
        norm = Normalize(0, max(float(elapsed[-1]), 1.0))
        # The segment entering the first saccade sample uses the dashed style.
        lines = np.stack((xy[:-1], xy[1:]), axis=1)
        is_fixation = np.arange(start + 1, stop) < split
        for selected, style, label in ((is_fixation, "solid", "Fixation"),
                                        (~is_fixation, "dashed", "Saccade")):
            if selected.any():
                collection = LineCollection(lines[selected], cmap="viridis", norm=norm,
                                            linewidth=1.6, linestyles=style)
                collection.set_array(((elapsed[:-1] + elapsed[1:]) / 2)[selected])
                ax.add_collection(collection)
                ax.plot([], [], color="0.4", linestyle=style, label=label)
        points = ax.scatter(*xy.T, c=elapsed, cmap="viridis", norm=norm, s=7, zorder=3)
        ax.scatter(*xy[0], marker="o", facecolors="none", edgecolors="black",
                   s=80, linewidth=1.2, label="Start", zorder=4)
        ax.scatter(*xy[-1], marker="x", color="black", s=55, label="End", zorder=4)
        if start < split < stop:
            ax.scatter(*debug.smoothed_positions[split], marker="D", facecolors="none",
                       edgecolors="#c23c32", s=60, label="Saccade starts", zorder=5)
        fig.colorbar(points, ax=ax, shrink=.8, label="Elapsed time within pair (ms)")
        extent = np.vstack((positions, xy))
        margin = config.roi_radius + .8
        ax.set(xlim=(extent[:, 0].min() - margin, extent[:, 0].max() + margin),
               ylim=(extent[:, 1].min() - margin, extent[:, 1].max() + margin),
               aspect="equal", xlabel="Horizontal position (deg)", ylabel="Vertical position (deg)")
        ax.legend(loc="upper right", fontsize=9)
        relative_start = debug.time_ms[start] - debug.time_ms[0]
        description = f" | node {node}" if node is not None else ""
        fig.suptitle(f"{title}\nPair {index}{description} | "
                     f"{relative_start:.0f}-{relative_start + stop - start:.0f} ms from exploration start "
                     f"\nFixation {split - start} ms + saccade {stop - split} ms", fontsize=11)
        name = f"pair-{index:02d}" + (f"_node-{node}" if node is not None else "_saccade-only")
        path = folder / f"{name}.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        files.append(path)
    return files


def main(argv: list[str] | None = None) -> FixationResult:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, help="BHV MAT file; default: first Xixi_bhv_mat recording")
    parser.add_argument("--trial", type=int, default=1, help="One-based trial index (default: 1)")
    parser.add_argument("--resample-method", choices=("linear", "fourier", "none"), default="linear",
                        help="none uses MLConfig.AISampleRate and requires 1000 Hz")
    parser.add_argument("--output-dir", type=Path,
                        help="Trial output directory; none/linear/fourier subdirectories are created inside")
    args = parser.parse_args(argv)
    path = args.file
    if path is None:
        path = next(p for p in sorted((root / "data/raw/Xixi_bhv_mat").glob("*.mat"))
                    if not p.name.endswith("_mask_params.mat"))
    eye, events, positions, radius = load_trial(path, args.trial)
    with h5py.File(path, "r") as handle:
        rate = float(np.asarray(handle["MLConfig/AISampleRate"]).item()) \
            if "MLConfig/AISampleRate" in handle else 100.0
    config = FixationConfig(roi_radius=radius, resample_method=args.resample_method,
                            sample_rate_hz=rate, sample_start_ms=1000 / rate)
    result = extract_fixations(eye, events, positions, config=config, return_debug=True)
    trial_output = args.output_dir or root / "figures/eye_tracking" / path.stem / f"trial-{args.trial:04d}"
    for method in ("none", "linear", "fourier"):
        (trial_output / method).mkdir(parents=True, exist_ok=True)
    output = trial_output / args.resample_method
    title = f"{path.name} | trial {args.trial} | {args.resample_method}"
    figures = plot_trial(result, eye, events, positions, config,
                         title, output)
    pairs = plot_pairs(result, positions, config, title, output)
    print(f"Extracted {len(result.nodes)} fixation intervals; nodes: {result.nodes.tolist()}")
    print("node  start_ms  duration_ms")
    for node, start, duration in zip(result.nodes, result.start_ms, result.duration_ms):
        print(f"{node:4d}  {start:8.2f}  {duration:11.2f}")
    for figure in figures:
        print(figure.resolve())
    print(f"Saved {len(pairs)} paired plots in {output.resolve()}/pairs")
    return result


if __name__ == "__main__":
    main()
