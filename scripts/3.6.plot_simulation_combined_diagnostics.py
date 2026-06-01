# -*- coding: utf-8 -*-
"""Compatibility CLI wrapper for ``plot_simulation_combined_diagnostics_impl``."""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import plot_simulation_combined_diagnostics_impl as _impl  # noqa: E402

for _name, _value in vars(_impl).items():
    if _name in {"__name__", "__loader__", "__package__", "__spec__", "__builtins__", "__file__", "__cached__"}:
        continue
    globals()[_name] = _value

if __name__ == "__main__":
    raise SystemExit(_impl.main())
