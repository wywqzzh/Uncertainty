from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = PROJECT_ROOT / "scripts" / "fit_model_variants.py"
DATA = Path("/mnt/data/explorationEyeTrackDemo_yy250402_clean.joblib")
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "demo_subject_fit"

MODEL_SPECS = [
    {"update_mode": "single", "normalization": "raw", "biases": "side,switch,class"},
    {"update_mode": "init_sigma", "normalization": "global_scaling", "biases": "side,switch,class"},
    {"update_mode": "separate", "normalization": "stepwise_zscore", "biases": "side,switch,class"},
]


def main() -> None:
    for spec in MODEL_SPECS:
        cmd = [
            sys.executable,
            str(SCRIPT),
            "--data-path",
            str(DATA),
            "--output-dir",
            str(OUTPUT_DIR),
            "--optimizer",
            "de_lbfgsb",
            "--backend",
            "numba",
            "--n-restarts",
            "2",
            "--update-mode",
            spec["update_mode"],
            "--normalization",
            spec["normalization"],
            "--biases",
            spec["biases"],
        ]
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
