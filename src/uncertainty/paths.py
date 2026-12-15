"""Filesystem anchors for the source checkout. Importing never creates directories."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
FITS = ROOT / "data" / "fits"
FIGURES = ROOT / "figures"
