"""Fit exploration and choice without STOP supervision."""

import argparse

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import _bootstrap  # noqa: F401

from analysis.stop_without_stop_loss.fit import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("monkey", choices=["xixi", "yaya"])
    parser.add_argument("group", choices=["c1", "low", "no_mask"])
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
