"""Learn gaze and choice without a stopping task, then test frozen beliefs."""

from uncertainty.paths import FITS, ROOT

WEIGHTS = FITS / "belief_search_no_stop"
TABLES = ROOT / "data/analysis/stop_without_stop_loss"
FIGURES = ROOT / "figures/analysis/stop_without_stop_loss"
