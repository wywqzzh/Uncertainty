"""Run the standard preprocessing CLI from the data scripts directory."""

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import _bootstrap  # noqa: F401

from scripts.preprocess import main

if __name__ == "__main__":
    raise SystemExit(main())
