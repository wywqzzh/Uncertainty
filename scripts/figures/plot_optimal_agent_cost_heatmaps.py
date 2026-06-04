# ============================================================================
# plot_optimal_agent_cost_heatmaps.py — Plot optimal-agent cost-grid heatmaps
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
    plot_cost_grid_heatmaps,
    write_cost_grid_matrix,
)


def plot_heatmaps(args: argparse.Namespace) -> list[Path]:
    rows = load_search_rows(args.results_csv)
    output_dir = Path(args.output_dir)
    saved = plot_cost_grid_heatmaps(
        rows,
        output_dir / "per_model_heatmaps",
        title_prefix=args.title_prefix,
        cmap=args.cmap,
    )
    matrix_path = args.matrix_path
    if matrix_path is None:
        matrix_path = output_dir / "cost_grid_matrix.csv"
    written_matrix = write_cost_grid_matrix(rows, matrix_path)
    print(f"wrote {written_matrix}")
    for path in saved:
        print(f"wrote {path}")
    return saved


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot per-model optimal-agent cost-grid heatmaps.")
    parser.add_argument("--results-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--matrix-path", type=Path, default=None)
    parser.add_argument("--title-prefix", type=str, default="Optimal Agent Cost Grid")
    parser.add_argument("--cmap", type=str, default="viridis")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    plot_heatmaps(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
