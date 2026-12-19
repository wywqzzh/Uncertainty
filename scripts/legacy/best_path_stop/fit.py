"""Train the best-path value and entropy STOP variant on TRAIN and VALIDATION."""

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import _bootstrap  # noqa: F401

from analysis.best_path_stop.fit import ROOT, initialize_best_path
from scripts.legacy._stop import fit_stop

if __name__ == "__main__":
    fit_stop(ROOT, initialize_best_path, __doc__)
