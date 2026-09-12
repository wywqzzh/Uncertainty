#!/usr/bin/env python
"""Split original and deduplicated datasets by mask count and line width."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def _load(source: Path) -> pd.DataFrame:
    frame = joblib.load(source)
    required = {"mask_num", "noise_line_width"}
    if not isinstance(frame, pd.DataFrame) or not required.issubset(frame.columns):
        raise ValueError(f"{source} must contain mask_num and noise_line_width.")
    if frame[["mask_num", "noise_line_width"]].isna().any().any():
        raise ValueError(f"{source}: mask condition contains missing values; no files were written.")
    masks = frame["mask_num"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(masks) & (masks >= 0) & (masks == np.floor(masks))):
        raise ValueError(f"{source}: mask_num must contain finite nonnegative integers.")
    widths = frame["noise_line_width"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(widths) & (widths > 0)):
        raise ValueError(f"{source}: noise_line_width must contain finite positive values.")
    return frame


def _split(frame: pd.DataFrame, output_dir: Path, dataset: str, suffix: str) -> int:
    groups = 0
    for (mask, width), group in frame.groupby(
        ["mask_num", "noise_line_width"], sort=True, observed=True
    ):
        output = output_dir / (
            f"{dataset}_mask-{int(mask)}_width-{float(width):.3f}{suffix}.joblib"
        )
        temporary = output.with_name(f".{output.name}.tmp")
        try:
            joblib.dump(group, temporary, compress=3)
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
        groups += 1
        print(f"mask={int(mask)} width={float(width):.3f} trials={len(group)} saved {output}")
    return groups


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="Processed dataset name without .joblib")
    parser.add_argument("--data-dir", type=Path,
                        default=Path(__file__).resolve().parents[2] / "data" / "processed")
    parser.add_argument("--output-dir", type=Path,
                        help="Default: the input data directory")
    args = parser.parse_args(argv)

    data_dir = args.data_dir / args.dataset if args.dataset == "Xixi_mask_8" else args.data_dir
    output_dir = args.output_dir if args.output_dir is not None else data_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    source = data_dir / f"{args.dataset}.joblib"
    deduplicated_source = data_dir / f"{args.dataset}_dedup.joblib"
    frame = _load(source)
    deduplicated = _load(deduplicated_source)
    groups = _split(frame, output_dir, args.dataset, "")
    deduplicated_groups = _split(deduplicated, output_dir, args.dataset, "_dedup")
    print(f"original: groups={groups} trials={len(frame)} source preserved: {source}")
    print(
        f"deduplicated: groups={deduplicated_groups} trials={len(deduplicated)} "
        f"source preserved: {deduplicated_source}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
