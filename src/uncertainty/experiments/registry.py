"""Stable experiment numbers and artifact locations. No checkpoints are opened on import."""

from dataclasses import dataclass
from pathlib import Path

from uncertainty.config import settings
from uncertainty.data.datasets import CONTRASTS, DATASETS, SUBJECTS
from uncertainty.paths import RESULTS, ROOT

EXP = ROOT / "exploration"
_catalog = settings("experiments/registry")
ARCHIVES = {key: ROOT / path for key, path in _catalog['archives'].items()}
STANDARD = ARCHIVES['standard']
OUTPUT = ARCHIVES['paired']
UNIT_OUTPUT = ARCHIVES['sampled_unit']
EXPECTED_OUTPUT = ARCHIVES['expected_unit']
CHOICES = ("path", "depth", "node")
VARIANTS = ("path_entropy", "depth_weights", "node_weights")
GROUPS = ("no_mask", "c1", "low")
METHODS = ("sampled", "expected")
MONKEYS = tuple(SUBJECTS)
SEED = settings('training/defaults')['seed']


def fit_dir(root, method, monkey, group, choice="path"):
    name = method if choice == "path" else f"{method}_{choice}"
    return root / name / monkey / group


@dataclass(frozen=True)
class Experiment:
    family: str
    root: Path
    choice: str
    update: str
    terminal_weight: int = 1

    def checkpoints(self):
        """Exact expected paths. Do not count temporary fits, backups or prediction caches."""
        if self.family == "baseline":
            for name in (*DATASETS, *(f"Yaya_mask_bhv-c{c}_dedup" for c in CONTRASTS)):
                yield self.root / name / f"{name}_seed-{SEED}.joblib"
        elif self.family == "ddm":
            for subject in SUBJECTS.values():
                yield self.root / subject / "forgetting" / f"joint_seed-{SEED}.joblib"
        elif self.family == "paired":
            for monkey in MONKEYS:
                for group in GROUPS:
                    yield fit_dir(self.root, self.update, monkey, group, self.choice) / "fit.joblib"
        else:
            for monkey in MONKEYS:
                for part in ("mask", "no_mask"):
                    folder = self.root / monkey / part
                    if self.family == "standard":
                        folder /= VARIANTS[CHOICES.index(self.choice)]
                    yield folder / "fit.joblib"


CHOICE_GROUPS = ((4, 5, 6), (8, 9, 10), (11, 12, 13), (14, 15, 16))


def _experiment(row):
    row = dict(row)
    archive = row.pop("archive")
    spec = Experiment(root=ARCHIVES[archive], **row)
    if spec.terminal_weight not in (1, 2) or spec.update not in METHODS:
        raise ValueError(f"Unsupported experiment: {spec}")
    if spec.family in ("paired", "standard") and spec.choice not in CHOICES:
        raise ValueError(f"Unknown choice: {spec.choice}")
    return spec


EXPERIMENTS = {number: _experiment(row) for number, row in _catalog['models'].items()}


def ensure_writable_destination(path):
    resolved = path.resolve()
    if any(
        resolved.is_relative_to(archive.resolve())
        for archive in (
            *ARCHIVES.values(),
            ROOT / "figures/bayesian_dynamic_decision",
            ROOT / "data/paper",
            ROOT / "figures/paper",
        )
    ):
        raise ValueError("Choose a fresh output directory outside the archive")


def output_root(number):
    """Writable experiments have a separate root from frozen paper results."""
    spec = EXPERIMENTS[number]
    family = {"standard": "bayesian/standard", "paired": "bayesian", "ddm": "diffusion"}.get(
        spec.family, spec.family
    )
    if spec.family == "paired":
        family += "/" + spec.update + ("_unit" if spec.terminal_weight == 1 else "_weighted")
    return RESULTS / family


PAIRED = {i: spec for i, spec in sorted(EXPERIMENTS.items()) if spec.family == "paired"}


def main():
    for number, spec in sorted(EXPERIMENTS.items()):
        files = list(spec.checkpoints())
        actual = sum(p.is_file() for p in files)
        print(
            f"{number:2}  {spec.family:10} {spec.update:9} {spec.choice:10} "
            f"weight={spec.terminal_weight}  {actual:2}/{len(files)}  {spec.root.relative_to(ROOT)}"
        )


if __name__ == "__main__":
    main()
