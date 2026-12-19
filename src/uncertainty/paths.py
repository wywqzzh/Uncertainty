"""Result paths and archive protection. Importing never creates directories."""

from pathlib import Path

from uncertainty.config import FIT_GROUPS, MONKEYS, ROOT, SEED, settings

FITS = ROOT / "data" / "fits"
FIGURES = ROOT / "figures"
ARCHIVES = {name: ROOT / path for name, path in settings("experiments/registry")["archives"].items()}
BASELINE_DIR = ARCHIVES["baseline"]
BASELINE_FIGURES = FIGURES / "bayesian_dynamic_decision"
DIFFUSION_DIR = ARCHIVES["diffusion"]


def ensure_writable_destination(path):
    resolved = path.resolve()
    if any(
        resolved.is_relative_to(archive.resolve())
        for archive in (
            *ARCHIVES.values(),
            BASELINE_FIGURES,
            ROOT / "bak/data/paper",
            ROOT / "data/paper",
            ROOT / "figures/paper",
        )
    ):
        raise ValueError("Choose a fresh output directory outside the archive")


def fit_path(data_dir: Path, dataset: str, seed: int = SEED) -> Path:
    return data_dir / dataset / f"{dataset}_seed-{seed}.joblib"


def simulation_path(
    data_dir: Path,
    dataset: str,
    policy: str = "stochastic",
    max_fixations: int = 30,
    seed: int = SEED,
) -> Path:
    return data_dir / dataset / "simulation" / f"{policy}_maxfix-{max_fixations}_seed-{seed}.joblib"


def fitted_datasets(data_dir: Path, seed: int = SEED) -> list[str]:
    return sorted(path.parent.name for path in data_dir.glob(f"*/*_seed-{seed}.joblib"))


def diffusion_path(root, group, forgetting=True):
    if not forgetting:
        raise ValueError('Only the forgetting DDM is retained.')
    return Path(root) / group / "forgetting" / f"joint_seed-{SEED}.joblib"


def group_dir(root, monkey, group):
    if monkey not in MONKEYS or group not in FIT_GROUPS:
        raise ValueError((monkey, group))
    return root / f"{monkey}_{group}"


def validation_path(folder, dataset):
    if folder.resolve().is_relative_to(FITS):
        return folder / f"validation_{dataset}.joblib"
    return folder / "validation" / dataset / "predictions.joblib"
