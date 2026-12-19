"""Fit one K=8 depth-weighted reference model."""

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import _bootstrap  # noqa: F401

from scripts.fit.one import main

if __name__ == "__main__":
    main(model_id=12)
