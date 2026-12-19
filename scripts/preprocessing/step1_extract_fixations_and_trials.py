"""提取注视序列并整理试次，同时保存原序列和合并连续重复注视的版本。"""

import argparse
from pathlib import Path

from uncertainty.data.preprocessing import DATASETS, process_datasets
from uncertainty.paths import ROOT


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=(*DATASETS, "all"))
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    process_datasets(args.datasets, args.raw_dir, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
