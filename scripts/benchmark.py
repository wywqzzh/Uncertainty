"""Command-line entry for benchmark."""

if not __package__:
    import _bootstrap  # noqa: F401
from uncertainty.evaluation.benchmark import main

if __name__ == "__main__":
    raise SystemExit(main())
