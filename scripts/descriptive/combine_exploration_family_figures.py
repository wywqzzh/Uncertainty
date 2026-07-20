#!/usr/bin/env python
"""Combine per-variant exploration diagnostics into family-level figures."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from uncertainty.paths import EXPLORATION_DIR  # noqa: E402


FAMILY_VARIANTS = {
    "01_predict_sep": ("free", "fixed", "forget", "lookahead"),
    "02_predict_single": ("free",),
    "03_skip_first_single": ("free",),
    "04_skip_first_sep": ("free", "fixed", "forget"),
    "05_skip_first_prior": ("free",),
}
VARIANT_LABELS = {
    "free": "free",
    "fixed": "fixed",
    "forget": "forget",
    "lookahead": "lookahead",
}
OBSOLETE_FAMILY_FIGURES = {
    "exploration_beta_u_sigma_contrast_compensation.png",
}


def parse_families(value: str) -> tuple[str, ...]:
    text = str(value).strip()
    families = tuple(FAMILY_VARIANTS) if text == "all" else tuple(
        part.strip() for part in text.split(",") if part.strip()
    )
    invalid = [family for family in families if family not in FAMILY_VARIANTS]
    if not families or invalid:
        raise ValueError(
            f"Families must be selected from {tuple(FAMILY_VARIANTS)}, got {invalid}."
        )
    return families


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size=size)
    except OSError:
        return ImageFont.load_default()


def combine_labeled_rows(
    source_paths: tuple[Path, ...],
    labels: tuple[str, ...],
    output_path: str | Path,
) -> Path:
    """Stack complete diagnostic images and add one variant label per block."""
    if not source_paths or len(source_paths) != len(labels):
        raise ValueError("source_paths and labels must be non-empty and equally sized.")
    images: list[Image.Image] = []
    try:
        for path in source_paths:
            with Image.open(path) as source:
                images.append(source.convert("RGB"))
        max_width = max(image.width for image in images)
        total_height = sum(image.height for image in images)
        label_width = max(180, int(round(max_width * 0.065)))
        canvas = Image.new("RGB", (label_width + max_width, total_height), "white")
        draw = ImageDraw.Draw(canvas)
        font = _font(max(28, min(48, min(image.height for image in images) // 22)))
        y_offset = 0
        for index, (image, label) in enumerate(zip(images, labels, strict=True)):
            image_x = label_width + (max_width - image.width) // 2
            canvas.paste(image, (image_x, y_offset))
            box = draw.textbbox((0, 0), label, font=font)
            text_width = box[2] - box[0]
            text_height = box[3] - box[1]
            draw.text(
                ((label_width - text_width) / 2, y_offset + (image.height - text_height) / 2),
                label,
                fill="#263746",
                font=font,
            )
            if index > 0:
                draw.line((0, y_offset, label_width + max_width, y_offset), fill="#B7C0C8", width=2)
            y_offset += image.height

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(f".{output.name}.tmp")
        try:
            canvas.save(temporary, format="PNG", optimize=True)
            temporary.replace(output)
        finally:
            if temporary.exists():
                temporary.unlink()
        return output
    finally:
        for image in images:
            image.close()


def consolidate_family(
    root: str | Path,
    family: str,
    variants: tuple[str, ...],
    *,
    remove_sources: bool = True,
) -> tuple[Path, ...]:
    """Write one family-level PNG per diagnostic and optionally remove staging dirs."""
    family_dir = Path(root) / family
    source_dirs = tuple(family_dir / variant / "figs" for variant in variants)
    missing = [path for path in source_dirs if not path.is_dir()]
    if missing:
        raise FileNotFoundError(f"Missing per-variant figure directories: {missing}")
    file_sets = tuple(
        {path.name for path in source_dir.glob("*.png")}
        for source_dir in source_dirs
    )
    if not file_sets[0] or any(names != file_sets[0] for names in file_sets[1:]):
        details = {variant: sorted(names) for variant, names in zip(variants, file_sets, strict=True)}
        raise ValueError(f"Variant figure sets must match exactly: {details}")

    outputs: list[Path] = []
    if len(variants) == 1:
        for name in sorted(file_sets[0]):
            output = family_dir / name
            (source_dirs[0] / name).replace(output)
            outputs.append(output)
    else:
        labels = tuple(VARIANT_LABELS[variant] for variant in variants)
        for name in sorted(file_sets[0]):
            outputs.append(
                combine_labeled_rows(
                    tuple(source_dir / name for source_dir in source_dirs),
                    labels,
                    family_dir / name,
                )
            )

    if remove_sources:
        for source_dir in source_dirs:
            shutil.rmtree(source_dir)
    for name in OBSOLETE_FAMILY_FIGURES:
        stale_path = family_dir / name
        if stale_path.exists() and stale_path.name not in file_sets[0]:
            stale_path.unlink()
    return tuple(outputs)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=EXPLORATION_DIR)
    parser.add_argument(
        "--families",
        default="all",
        help="Comma-separated family names, or 'all'.",
    )
    parser.add_argument(
        "--remove-sources",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Remove per-variant staging figs directories after successful composition.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for family in parse_families(args.families):
        outputs = consolidate_family(
            args.root,
            family,
            FAMILY_VARIANTS[family],
            remove_sources=bool(args.remove_sources),
        )
        print(f"{family}: wrote {len(outputs)} family figures", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
