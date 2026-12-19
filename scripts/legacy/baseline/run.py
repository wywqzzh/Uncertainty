"""Legacy CLI. Implementation in analysis.behavior.baseline_pipeline."""

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import _bootstrap  # noqa: F401

from analysis.behavior.baseline_pipeline import main

if __name__ == "__main__":
    raise SystemExit(main())
