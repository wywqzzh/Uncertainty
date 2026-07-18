from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "figures" / "analysis"


def parse_std_values(value: str) -> list[float]:
    values = [float(part.strip()) for part in str(value).split(",") if part.strip()]
    if not values:
        raise argparse.ArgumentTypeError("At least one std value is required.")
    invalid = [std for std in values if not np.isfinite(std) or std <= 0.0]
    if invalid:
        raise argparse.ArgumentTypeError(f"std values must be positive finite numbers, got {invalid}.")
    return values


def normal_pdf(x: np.ndarray, mean: float, std: float) -> np.ndarray:
    z = (x - mean) / std
    return np.exp(-0.5 * z * z) / (std * math.sqrt(2.0 * math.pi))


def output_name(mean: float, std_values: list[float]) -> str:
    std_text = "-".join(f"{std:g}".replace(".", "p") for std in std_values)
    mean_text = f"{mean:g}".replace(".", "p")
    return f"normal_pdf_mean-{mean_text}_std-{std_text}.png"


def plot_normal_pdf(
    mean: float,
    std_values: list[float],
    output_path: str | Path,
    x_min: float | None = None,
    x_max: float | None = None,
) -> Path:
    max_std = max(std_values)
    left = min(1.0, mean - 4.0 * max_std) if x_min is None else float(x_min)
    right = max(6.0, mean + 4.0 * max_std) if x_max is None else float(x_max)
    if left >= right:
        raise ValueError(f"x_min must be smaller than x_max, got {left} >= {right}.")

    x = np.linspace(left, right, 1200, dtype=np.float64)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9.0, 5.2), constrained_layout=True)
    for std in std_values:
        ax.plot(x, normal_pdf(x, mean, std), linewidth=2.2, label=f"std = {std:g}")

    for reward in range(1, 7):
        ax.axvline(reward, color="#b8bcc4", linewidth=0.8, alpha=0.45)
    ax.axvline(mean, color="#c1121f", linewidth=1.8, linestyle="--", label=f"mean = {mean:g}")

    ax.set_title("Normal PDF on Reward Scale")
    ax.set_xlabel("value")
    ax.set_ylabel("density")
    ax.set_xlim(left, right)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)

    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot normal PDF curves with mean fixed to 6 by default.")
    parser.add_argument(
        "--std",
        type=parse_std_values,
        default=parse_std_values("2"),
        help="Standard deviation value, or comma-separated values such as '1,2,3,10'.",
    )
    parser.add_argument("--mean", type=float, default=3.0, help="Mean of the normal distribution. Default: 6.")
    parser.add_argument("--x-min", type=float, default=None, help="Optional x-axis lower bound.")
    parser.add_argument("--x-max", type=float, default=None, help="Optional x-axis upper bound.")
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Output PNG path. Defaults to figures/analysis/normal_pdf_mean-...png.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    output_path = args.output_path
    if output_path is None:
        output_path = DEFAULT_OUTPUT_DIR / output_name(float(args.mean), args.std)
    written = plot_normal_pdf(
        mean=float(args.mean),
        std_values=args.std,
        output_path=output_path,
        x_min=args.x_min,
        x_max=args.x_max,
    )
    print(f"wrote {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
