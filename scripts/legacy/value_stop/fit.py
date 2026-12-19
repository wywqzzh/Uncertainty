"""Full expected-update depth model with a condition-specific best-value STOP term."""

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import _bootstrap  # noqa: F401

from analysis.value_stop.fit import ROOT, initialize_value
from scripts.legacy._stop import fit_stop

if __name__ == "__main__":
    fit_stop(ROOT, initialize_value, __doc__)
