"""Command-line entry for preprocess."""

if not __package__:
    import _bootstrap  # noqa: F401
from uncertainty.data.preprocessing import main

if __name__ == "__main__":
    raise SystemExit(main())
