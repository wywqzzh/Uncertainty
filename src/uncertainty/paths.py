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
DESCRIPTIVE_IDENTIFIABILITY_OUTPUT_DIR = OUTPUTS_DIR / "descriptive_identifiability_expected"
SIMULATION_OUTPUT_DIR = OUTPUTS_DIR / "simulation"
SIMULATION_FIT_OUTPUT_DIR = OUTPUTS_DIR / "simulation_fit"
FITTED_AGENT_SIMULATION_OUTPUT_DIR = OUTPUTS_DIR / "fitted_agent_simulation"
OPTIMAL_AGENT_OUTPUT_DIR = OUTPUTS_DIR / "optimal_agent"
OPTIMAL_AGENT_FIT_OUTPUT_DIR = OUTPUTS_DIR / "optimal_agent_fit"
OPTIMAL_AGENT_SEARCH_OUTPUT_DIR = OUTPUTS_DIR / "optimal_agent_search"

FIGURES_DIR = PROJECT_ROOT / "figures"
DESCRIPTIVE_FIGURES_DIR = FIGURES_DIR / "descriptive"
DESCRIPTIVE_IDENTIFIABILITY_FIGURES_DIR = FIGURES_DIR / "descriptive_identifiability_expected"
SIMULATION_FIGURES_DIR = FIGURES_DIR / "simulation"
OPTIMAL_AGENT_FIGURES_DIR = FIGURES_DIR / "optimal_agent"
ANALYSIS_FIGURES_DIR = FIGURES_DIR / "analysis"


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
    "DESCRIPTIVE_IDENTIFIABILITY_FIGURES_DIR",
    "DESCRIPTIVE_IDENTIFIABILITY_OUTPUT_DIR",
    "DESCRIPTIVE_OUTPUT_DIR",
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
    "processed_data_path",
]
