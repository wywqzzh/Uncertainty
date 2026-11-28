"""Separate No mask/mask readouts with two-sided TRAIN mean fixation budgets."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]

from scripts.descriptive.bayesian_dynamic_decision.optimal.mean_entropy import main


if __name__ == '__main__':
    main(grouped=True)
