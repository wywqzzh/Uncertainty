#!/usr/bin/env python
"""Generate controlled shape stimuli and an image-based similarity analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from uncertainty.paths import ROOT as PROJECT_ROOT

SHAPES = ("star", "triangle", "circle", "semicircle", "diamond", "pentagon")
VALUE_LABELS = ("Star (1)", "Triangle (2)", "Circle (3)", "Semicircle (4)", "Diamond (5)", "Pentagon (6)")


def _polygon(
    center: tuple[float, float], radius: float, sides: int, rotation: float
) -> list[tuple[float, float]]:
    angles = rotation + np.arange(sides) * 2.0 * np.pi / sides
    return [(center[0] + radius * np.cos(a), center[1] + radius * np.sin(a)) for a in angles]


def render_shape(name: str, size: int = 256, line_width: int = 8) -> Image.Image:
    """Render one centered white-outline shape on a square black canvas."""
    scale = 4
    canvas = Image.new("L", (size * scale, size * scale), 0)
    draw = ImageDraw.Draw(canvas)
    center = (size * scale / 2.0, size * scale / 2.0)
    radius = 78.0 * scale
    width = line_width * scale

    if name == "circle":
        box = tuple(
            int(value)
            for value in (center[0] - radius, center[1] - radius, center[0] + radius, center[1] + radius)
        )
        draw.ellipse(box, outline=255, width=width)
    elif name == "semicircle":
        arc_center_y = center[1] + radius / 2.0
        points = []
        for angle in np.linspace(np.pi, 2.0 * np.pi, 181):
            points.append((center[0] + radius * np.cos(angle), arc_center_y + radius * np.sin(angle)))
        points.append(points[0])
        draw.line(points, fill=255, width=width, joint="curve")
    elif name == "triangle":
        points = [
            (center[0], center[1] - radius),
            (center[0] - radius, center[1] + radius),
            (center[0] + radius, center[1] + radius),
        ]
        draw.line(points + [points[0]], fill=255, width=width, joint="curve")
    elif name == "diamond":
        points = [
            (center[0], center[1] - radius),
            (center[0] + radius, center[1]),
            (center[0], center[1] + radius),
            (center[0] - radius, center[1]),
        ]
        draw.line(points + [points[0]], fill=255, width=width, joint="curve")
    elif name == "pentagon":
        points = _polygon(center, radius, 5, -np.pi / 2.0)
        draw.line(points + [points[0]], fill=255, width=width, joint="curve")
    elif name == "star":
        angles = -np.pi / 2.0 + np.arange(10) * np.pi / 5.0
        radii = np.where(np.arange(10) % 2 == 0, radius, radius * 0.43)
        points = [
            (center[0] + r * np.cos(a), center[1] + r * np.sin(a))
            for a, r in zip(angles, radii, strict=True)
        ]
        draw.line(points + [points[0]], fill=255, width=width, joint="curve")
    else:
        raise ValueError(f"unknown shape: {name}")

    return canvas.resize((size, size), Image.Resampling.LANCZOS)


def visual_descriptor(image: Image.Image) -> np.ndarray:
    """Return a normalized multiscale pixel descriptor."""
    pixels = np.asarray(image, dtype=np.float64) / 255.0
    features = []
    for sigma in (0.0, 1.5, 3.0, 6.0, 12.0):
        level = pixels if sigma == 0.0 else gaussian_filter(pixels, sigma=sigma)
        reduced = np.asarray(
            Image.fromarray(np.uint8(np.clip(level * 255.0, 0.0, 255.0))).resize(
                (48, 48), Image.Resampling.BILINEAR
            ),
            dtype=np.float64,
        ).reshape(-1)
        reduced -= np.mean(reduced)
        norm = np.linalg.norm(reduced)
        features.append(reduced / norm if norm > 0.0 else reduced)
    descriptor = np.concatenate(features)
    return descriptor / np.linalg.norm(descriptor)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "figures" / "shape_similarity",
    )
    args = parser.parse_args()
    stimuli_dir = args.output_dir / "stimuli"
    stimuli_dir.mkdir(parents=True, exist_ok=True)

    images = [render_shape(name) for name in SHAPES]
    for name, image in zip(SHAPES, images, strict=True):
        image.save(stimuli_dir / f"{name}.png")

    descriptors = np.stack([visual_descriptor(image) for image in images])
    cosine = np.clip(descriptors @ descriptors.T, -1.0, 1.0)
    similarity = (cosine + 1.0) / 2.0
    np.fill_diagonal(similarity, 1.0)

    distance = 1.0 - cosine
    off_diagonal = distance[~np.eye(len(SHAPES), dtype=bool)]
    temperature = float(np.median(off_diagonal))
    confusion = np.zeros_like(distance)
    for true_index in range(len(SHAPES)):
        weights = np.exp(-distance[:, true_index] / temperature)
        weights[true_index] = 0.0
        confusion[:, true_index] = weights / np.sum(weights)

    figure = plt.figure(figsize=(16, 10))
    grid = figure.add_gridspec(3, 6, height_ratios=(1.0, 1.0, 1.35))
    for index, (label, image) in enumerate(zip(VALUE_LABELS, images, strict=True)):
        axis = figure.add_subplot(grid[index // 3, 2 * (index % 3) : 2 * (index % 3) + 2])
        axis.imshow(image, cmap="gray", vmin=0, vmax=255)
        axis.set_title(label, fontsize=11)
        axis.axis("off")

    matrices = (
        (similarity, "Multiscale visual-feature similarity", "Similarity"),
        (confusion, "Shape confusion prior (conditional on an error)", "Probability"),
    )
    for column, (matrix, title, colorbar_label) in enumerate(matrices):
        axis = figure.add_subplot(grid[2, 3 * column : 3 * column + 3])
        image_artist = axis.imshow(matrix, cmap="Blues", vmin=0.0, vmax=1.0)
        axis.set_xticks(range(len(SHAPES)), VALUE_LABELS, rotation=35, ha="right", fontsize=8)
        axis.set_yticks(range(len(SHAPES)), VALUE_LABELS, fontsize=8)
        axis.set_xlabel("True shape")
        axis.set_ylabel("Compared / perceived shape")
        axis.set_title(title, fontsize=11)
        for row in range(len(SHAPES)):
            for col in range(len(SHAPES)):
                value = matrix[row, col]
                axis.text(
                    col,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if value > 0.62 else "#1f2937",
                )
        colorbar = figure.colorbar(image_artist, ax=axis, fraction=0.046, pad=0.04)
        colorbar.set_label(colorbar_label)

    figure.suptitle(
        "Controlled shape stimuli and image-derived similarity\n"
        "256 px black canvas, centered white outline, 8 px line width; multiscale blur = 0, 1.5, 3, 6, 12 px",
        fontsize=13,
        y=0.98,
    )
    figure.subplots_adjust(left=0.06, right=0.96, bottom=0.08, top=0.90, hspace=0.35, wspace=0.9)
    output_path = args.output_dir / "shape_similarity_analysis.png"
    figure.savefig(output_path, dpi=180, facecolor="white")
    plt.close(figure)

    print("Visual-feature similarity:")
    print(np.array2string(similarity, precision=3, suppress_small=True))
    print("\nConditional error confusion prior:")
    print(np.array2string(confusion, precision=3, suppress_small=True))
    print(f"\nSaved {output_path}")


if __name__ == "__main__":
    main()
