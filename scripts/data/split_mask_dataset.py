#!/usr/bin/env python
"""Split a processed dataset into one unchanged dataframe per mask count."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="Processed dataset name without .joblib")
    parser.add_argument("--data-dir", type=Path,
                        default=Path(__file__).resolve().parents[2] / "data" / "processed")
    parser.add_argument("--output-dir", type=Path,
                        help="Default: the input data directory")
    args = parser.parse_args(argv)

    source = args.data_dir / f"{args.dataset}.joblib"
    frame = joblib.load(source)
    if not isinstance(frame, pd.DataFrame) or "mask_num" not in frame:
        raise ValueError(f"{source} must contain a dataframe with mask_num.")
    if frame["mask_num"].isna().any():
        raise ValueError("mask_num contains missing values; no files were written.")
    masks = frame["mask_num"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(masks) & (masks >= 0) & (masks == np.floor(masks))):
        raise ValueError("mask_num must contain finite nonnegative integers.")

    output_dir = args.output_dir if args.output_dir is not None else args.data_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    groups = 0
    for mask, group in frame.groupby("mask_num", sort=True, observed=True):
        output = output_dir / f"{args.dataset}_mask-{int(mask)}.joblib"
        temporary = output.with_name(f".{output.name}.tmp")
        try:
            joblib.dump(group, temporary, compress=3)
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
        groups += 1
        print(f"mask={int(mask)} trials={len(group)} saved {output}")
    print(f"groups={groups} trials={len(frame)} source preserved: {source}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
