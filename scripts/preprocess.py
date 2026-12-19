"""Build processed datasets with the saccade/fixation eye-extraction pipeline."""

import argparse
from pathlib import Path

if not __package__:
    import _bootstrap  # noqa: F401

from uncertainty.data.preprocessing import DATASETS, process_datasets
from uncertainty.paths import ROOT


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=(*DATASETS, "all"))
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "processed")
    args = parser.parse_args(argv)
    process_datasets(args.datasets, args.raw_dir, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
