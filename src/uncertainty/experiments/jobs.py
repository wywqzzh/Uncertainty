"""Register the retained models and dispatch one training job per parameter set."""

from dataclasses import dataclass

from uncertainty.config import FIT_GROUPS, METHODS, MONKEYS, SEED, settings
from uncertainty.data.datasets import CONTRASTS, DATASETS, SUBJECTS, group_datasets
from uncertainty.paths import (
    ARCHIVES,
    FITS,
    diffusion_path,
    ensure_writable_destination,
    fit_path,
    group_dir,
)

from .records import completed_fit


def _experiment(row):
    spec = {"name": "", "gaze": "belief", "terminal_weight": 1, **row}
    archive = spec.pop("archive", None)
    spec["root"] = ARCHIVES[archive] if archive else FITS
    if spec["family"] not in ("baseline", "ddm", "paired"):
        raise ValueError(f"Unknown model family: {spec['family']}")
    if not archive and (spec['name'], spec['gaze']) not in (
        ("hybrid", "tree_history"),
        ("belief_search", "belief"),
    ):
        raise ValueError("Missing archive for a historical experiment")
    if spec['terminal_weight'] != 1 or spec['update'] not in METHODS:
        raise ValueError(f"Unsupported experiment: {spec}")
    if spec['family'] == "paired" and spec['choice'] != "depth":
        raise ValueError(f"Unknown choice: {spec['choice']}")
    return spec


EXPERIMENTS = {
    number: _experiment(row)
    for number, row in settings("experiments/registry")["models"].items()
}
PAIRED = {i: spec for i, spec in sorted(EXPERIMENTS.items()) if spec["family"] == "paired"}


def output_root(number):
    """Default root for new fits, separate from the historical reference archives."""
    spec = EXPERIMENTS[number]
    if spec['family'] == "paired":
        return FITS
    return FITS / ("diffusion" if spec['family'] == "ddm" else spec['family'])


@dataclass(frozen=True)
class Job:
    number: int
    monkey: str
    group: str

    @property
    def spec(self):
        return EXPERIMENTS[self.number]

    @property
    def archive(self):
        return self.path(self.spec["root"])

    def path(self, root=None):
        """Resolve a registered or new fit directly from the job identity."""
        root = root or output_root(self.number)
        spec = self.spec
        if spec["family"] == "baseline":
            return fit_path(root, self.group)
        if spec["family"] == "ddm":
            return diffusion_path(root, SUBJECTS[self.monkey])
        if spec["gaze"] == "belief" and root.resolve() != FITS:
            folder = root / f"{spec['update']}_depth" / self.monkey / self.group
        else:
            name = spec["name"] or f"model{self.number}"
            folder = group_dir(root / name, self.monkey, self.group)
        return folder / "fit.joblib"

    @property
    def epochs(self):
        if "max_epochs" in self.spec:
            return self.spec["max_epochs"]
        suffix = "paired" if self.spec["family"] == "paired" else "defaults"
        return settings(f"training/{suffix}")["max_epochs"]


def jobs(number, monkey=None, group=None):
    """Enumerate fits in dataset order, independently of files on disk."""
    family = EXPERIMENTS[number]["family"]
    if family == "baseline":
        extras = [f"Yaya_mask_bhv-c{c}_dedup" for c in CONTRASTS]
        owners = {
            name: subject for subject, key in SUBJECTS.items() for name in group_datasets(key)
        }
        pairs = [(owners[name], name) for name in DATASETS]
        pairs.extend(("yaya", name) for name in extras)
    else:
        groups = ("joint",) if family == "ddm" else FIT_GROUPS
        pairs = ((subject, key) for subject in MONKEYS for key in groups)
    for subject, key in pairs:
        if monkey in (None, subject) and group in (None, key):
            yield Job(number, subject, key)


def fit_one(job, device, output=None, epochs=None, resume=False, smoke=False):
    """Fit one group, without any reporting, simulation or held-out evaluation."""
    if resume and smoke:
        raise ValueError("Smoke checks never resume")
    root = output or output_root(job.number)
    path = job.path(root)
    if not smoke:
        ensure_writable_destination(path)
    family = job.spec['family']
    limit = job.epochs if epochs is None else epochs
    if limit < 1:
        raise ValueError("Epoch count must be positive")
    if path.exists() and not smoke:
        if completed_fit(job, path, limit):
            print("Already complete", path, flush=True)
            return
        if not resume:
            raise FileExistsError(f"Interrupted job: {path}. Use --resume.")
    if family == 'baseline':
        from uncertainty.training.baseline import fit_dataset

        return fit_dataset(
            job.group, root, SEED, device, {"max_epochs": limit}, smoke=smoke, resume=resume
        )

    if family == 'paired':
        from uncertainty.training.bayesian import fit_dataset

        return fit_dataset(
            path.parent,
            monkey=job.monkey,
            group=job.group,
            method=job.spec['update'],
            seed=SEED,
            gaze=job.spec['gaze'],
            device=device,
            epochs=limit,
            smoke_test=smoke,
            resume=resume,
        )
    from uncertainty.training.diffusion import fit

    defaults = settings("training/defaults")
    return fit(
        group=SUBJECTS[job.monkey],
        max_epochs=limit,
        device=device,
        patience=defaults.get("patience", limit + 1),
        validation_interval=defaults["validation_interval"],
        smoke_test=smoke,
        resume=resume,
        destination=path,
    )
