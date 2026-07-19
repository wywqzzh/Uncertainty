"""Canonical repository paths used by scripts and output helpers."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DESCRIPTIVE_OUTPUT_DIR = OUTPUTS_DIR / "descriptive"
SIMULATION_OUTPUT_DIR = OUTPUTS_DIR / "simulation"
SIMULATION_FIT_OUTPUT_DIR = OUTPUTS_DIR / "simulation_fit"
FITTED_AGENT_SIMULATION_OUTPUT_DIR = OUTPUTS_DIR / "fitted_agent_simulation"
OPTIMAL_AGENT_OUTPUT_DIR = OUTPUTS_DIR / "optimal_agent"
OPTIMAL_AGENT_FIT_OUTPUT_DIR = OUTPUTS_DIR / "optimal_agent_fit"
OPTIMAL_AGENT_SEARCH_OUTPUT_DIR = OUTPUTS_DIR / "optimal_agent_search"

FIGURES_DIR = PROJECT_ROOT / "figures"
DESCRIPTIVE_FIGURES_DIR = FIGURES_DIR / "descriptive"
SIMULATION_FIGURES_DIR = FIGURES_DIR / "simulation"
OPTIMAL_AGENT_FIGURES_DIR = FIGURES_DIR / "optimal_agent"
ANALYSIS_FIGURES_DIR = FIGURES_DIR / "analysis"

EXPLORATION_DIR = PROJECT_ROOT / "exploration"
EXPLORATION_COMPARE_DIR = EXPLORATION_DIR / "compare"


def exploration_variant_dir(family: str, variant: str) -> Path:
    """Return one controlled exploration experiment variant directory."""
    return EXPLORATION_DIR / str(family) / str(variant)


def exploration_family_dir(family: str) -> Path:
    """Return one of the five controlled exploration model-family directories."""
    return EXPLORATION_DIR / str(family)


def exploration_data_dir(family: str, variant: str) -> Path:
    """Return the fit-result directory for one exploration experiment variant."""
    return exploration_variant_dir(family, variant) / "data"


def exploration_staging_figures_dir(family: str, variant: str) -> Path:
    """Return a temporary per-variant figure directory before family composition."""
    return exploration_variant_dir(family, variant) / "figs"


def exploration_comparison_dir(name: str) -> Path:
    """Return a directory containing cross-variant comparison figures."""
    return EXPLORATION_COMPARE_DIR / str(name)


def processed_data_path(dataset: str) -> Path:
    """Return the canonical clean joblib path for a dataset token."""
    name = str(dataset).strip()
    if name.endswith("_clean"):
        name = name[: -len("_clean")]
    return PROCESSED_DATA_DIR / f"{name}_clean.joblib"


__all__ = [
    "ANALYSIS_FIGURES_DIR",
    "DATA_DIR",
    "DESCRIPTIVE_FIGURES_DIR",
    "DESCRIPTIVE_OUTPUT_DIR",
    "EXPLORATION_COMPARE_DIR",
    "EXPLORATION_DIR",
    "FIGURES_DIR",
    "FITTED_AGENT_SIMULATION_OUTPUT_DIR",
    "INTERIM_DATA_DIR",
    "OPTIMAL_AGENT_FIGURES_DIR",
    "OPTIMAL_AGENT_FIT_OUTPUT_DIR",
    "OPTIMAL_AGENT_OUTPUT_DIR",
    "OPTIMAL_AGENT_SEARCH_OUTPUT_DIR",
    "OUTPUTS_DIR",
    "PROCESSED_DATA_DIR",
    "PROJECT_ROOT",
    "RAW_DATA_DIR",
    "SIMULATION_FIGURES_DIR",
    "SIMULATION_FIT_OUTPUT_DIR",
    "SIMULATION_OUTPUT_DIR",
    "exploration_comparison_dir",
    "exploration_data_dir",
    "exploration_family_dir",
    "exploration_staging_figures_dir",
    "exploration_variant_dir",
    "processed_data_path",
]
