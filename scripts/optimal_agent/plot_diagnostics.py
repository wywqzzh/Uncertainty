# ============================================================================
# plot_diagnostics.py - Optimal agent diagnostic figures
# ============================================================================
# 输入：scripts/optimal_agent/run_optimal_agent.py 生成的 *_optimal_agent_results.joblib
# 输出：
#   1. batch summary：accuracy / reward / fixation count / reward gain
#   2. single trial diagnostics：任务图、Q value、belief dynamics、terminal choice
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

from uncertainty.task import build_geometry  # noqa: E402
from uncertainty.paths import OPTIMAL_AGENT_FIGURES_DIR  # noqa: E402
from uncertainty.plotting.optimal_agent import (  # noqa: E402
    compute_batch_metrics,
    load_optimal_agent_payload,
    plot_optimal_batch_summary,
    plot_optimal_trial_diagnostics,
    select_trial_result,
)


def _default_output_dir(payload_path: Path) -> Path:
    return OPTIMAL_AGENT_FIGURES_DIR


def _payload_stem(payload_path: Path) -> str:
    stem = payload_path.stem
    if stem.endswith("_optimal_agent_results"):
        return stem[: -len("_optimal_agent_results")]
    return stem


def plot_diagnostics(args: argparse.Namespace) -> dict[str, Path]:
    payload_path = Path(args.payload_path)
    payload = load_optimal_agent_payload(payload_path)
    output_dir = Path(args.output_dir) if args.output_dir is not None else _default_output_dir(payload_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    geom = build_geometry(l=float(args.l))

    prefix = _payload_stem(payload_path)
    written: dict[str, Path] = {}

    if args.plot in {"batch", "both"}:
        batch_path = output_dir / f"{prefix}_optimal_agent_batch_diagnostics.png"
        plot_optimal_batch_summary(
            payload,
            batch_path,
            title=args.batch_title or f"{prefix} Optimal Agent Batch Summary",
            geom=geom,
        )
        metrics = compute_batch_metrics(payload, geom)
        print(
            "batch "
            f"n={metrics['n_results']} "
            f"accuracy={metrics['accuracy']:.4f} "
            f"no_look_accuracy={metrics['no_look_accuracy']:.4f} "
            f"mean_reward={metrics['mean_reward']:.4f} "
            f"mean_regret={metrics['mean_regret']:.4f}"
        )
        print(f"wrote {batch_path}")
        written["batch_path"] = batch_path

    if args.plot in {"trial", "both"}:
        result = select_trial_result(
            payload,
            trial_id=args.trial_id,
            repeat=args.repeat,
            index=int(args.trial_index),
        )
        trial_id = int(result.get("trial_id", args.trial_index))
        repeat = int(result.get("repeat", 0))
        trial_path = output_dir / f"{prefix}_trial-{trial_id}_repeat-{repeat}_optimal_agent_diagnostics.png"
        plot_optimal_trial_diagnostics(
            result,
            trial_path,
            title=args.trial_title or f"{prefix} Trial {trial_id} Repeat {repeat}",
            geom=geom,
        )
        print(f"wrote {trial_path}")
        written["trial_path"] = trial_path

    return written


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot optimal-agent diagnostic figures.")
    parser.add_argument(
        "--payload-path",
        type=Path,
        required=True,
        help="Path to *_optimal_agent_results.joblib.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Figure output directory. Defaults to figures/optimal_agent.",
    )
    parser.add_argument(
        "--plot",
        choices=("batch", "trial", "both"),
        default="both",
        help="Which diagnostic figure(s) to generate.",
    )
    parser.add_argument("--trial-index", type=int, default=0, help="0-based result index used when --trial-id is omitted.")
    parser.add_argument("--trial-id", type=int, default=None, help="Trial id to visualize.")
    parser.add_argument("--repeat", type=int, default=None, help="Repeat id used with --trial-id.")
    parser.add_argument("--l", type=float, default=1.0, help="Task geometry scale.")
    parser.add_argument("--batch-title", type=str, default=None)
    parser.add_argument("--trial-title", type=str, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    plot_diagnostics(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
