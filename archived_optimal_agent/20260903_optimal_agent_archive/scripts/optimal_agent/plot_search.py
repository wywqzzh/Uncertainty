# ============================================================================
# plot_search.py - Visualize optimal-agent search CSV
# ============================================================================

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from uncertainty.plotting.optimal_agent_search import (  # noqa: E402
    load_search_rows,
    plot_optimal_agent_search_summary,
)
from uncertainty.paths import OPTIMAL_AGENT_FIGURES_DIR  # noqa: E402


def plot_search(args: argparse.Namespace) -> Path:
    rows = load_search_rows(args.results_csv)
    if args.output_path is None:
        output_path = OPTIMAL_AGENT_FIGURES_DIR / "optimal_agent_search_summary.png"
    else:
        output_path = Path(args.output_path)
    saved = plot_optimal_agent_search_summary(rows, output_path, title=args.title)
    print(f"wrote {saved}")
    return saved


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot optimal-agent parameter-search diagnostics.")
    parser.add_argument("--results-csv", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, default=None)
    parser.add_argument("--title", type=str, default="Optimal Agent Search Summary")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    plot_search(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
