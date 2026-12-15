"""One job per fitted parameter set. The archived location is always read-only."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import joblib
import torch

from uncertainty.config import default_config, settings
from uncertainty.data.datasets import (
    DATASETS,
    SPLIT_MANIFEST,
    SUBJECTS,
    validate_split,
    validation_inputs,
)
from uncertainty.models.factory import SCHEMA, build_model_from_config
from uncertainty.paths import FITS, ROOT
from uncertainty.task import make_geometry
from uncertainty.training.checkpoint import resume_path

from .integrity import check_paired, check_selected, check_signature, require_fingerprints
from .registry import (
    CHOICES,
    EXPERIMENTS,
    SEED,
    VARIANTS,
    ensure_writable_destination,
    output_root,
    paired_run_dir,
)


@dataclass(frozen=True)
class Job:
    number: int
    monkey: str
    group: str
    archive: Path

    @property
    def spec(self):
        return EXPERIMENTS[self.number]

    def path(self, root=None):
        root = root or output_root(self.number)
        if self.spec.family == "paired":
            return (
                paired_run_dir(
                    root,
                    self.spec.update,
                    self.monkey,
                    self.group,
                    self.spec.choice,
                    self.spec.terminal_weight == 1,
                    self.spec.gaze,
                )
                / "fit.joblib"
            )
        return root / self.archive.relative_to(self.spec.root)

    @property
    def epochs(self):
        if self.spec.max_epochs is not None:
            return self.spec.max_epochs
        family = self.spec.family
        suffix = {"standard": "confirmation", "posterior": "confirmation", "paired": "paired"}.get(
            family, "defaults"
        )
        return settings(f"training/{suffix}")["max_epochs"]


def jobs(number, monkey=None, group=None):
    spec = EXPERIMENTS[number]
    for path in spec.checkpoints():
        parts = path.relative_to(spec.root).parts
        if spec.root == FITS:
            m, g = path.parent.name.split("_", 1)
        elif spec.family == "baseline":
            m, g = parts[0].split('_')[0].rstrip('0123456789').lower(), parts[0]
        elif spec.family == "ddm":
            m = next(m for m, v in SUBJECTS.items() if v == parts[0])
            g = "joint"
        elif spec.family == "paired":
            m, g = parts[1:3]
        else:
            m, g = parts[:2]
        if monkey in (None, m) and group in (None, g):
            yield Job(number, m, g, path)


def joint_setup(job):
    """Use the same configuration builders for training and checkpoint checks."""
    family = job.spec.family
    defaults = settings("training/defaults" if family == "ddm" else "training/confirmation")
    factory = build_model_from_config
    if family == 'ddm':
        from .diffusion import build_model as factory
        from .diffusion import evaluate_conditions, initial_record
    elif family == 'posterior':
        from uncertainty.evaluation.posterior import evaluate_conditions

        from .posterior import initial_record as create

        initial_record = partial(create, partition=job.group)
    else:
        from uncertainty.evaluation.standard import evaluate_experiment as evaluate_conditions

        from .standard import initial_record as create

        initial_record = partial(
            create, partition=job.group, variant=VARIANTS[CHOICES.index(job.spec.choice)]
        )
    return defaults, initial_record, factory, evaluate_conditions


def validate_record(job, record, *, epochs=None, check_data=False):
    """Check identity against the requested job, never against the file name alone."""
    family = job.spec.family
    if family == "paired":
        if check_data:
            require_fingerprints(record)
        return check_paired(
            record,
            job.monkey,
            job.group,
            job.spec.update,
            job.spec.choice,
            job.spec.terminal_weight,
            SEED,
            epochs or job.epochs,
            check_data=check_data,
            gaze=job.spec.gaze,
        )
    limit = job.epochs if epochs is None else epochs
    if family == "baseline":
        cfg = default_config()
        cfg["dataset"] = job.group
        cfg["training"]["max_epochs"] = limit
        expected = dict(config=cfg, schema_version=SCHEMA, dataset=job.group, fit_seed=SEED)
        check_signature(record, expected, ("schema_version", "dataset", "fit_seed"))
        if job.group in DATASETS:
            manifest = json.loads(SPLIT_MANIFEST.read_text())['sha256']
            validate_split(job.group, record["split"], manifest[job.group])
        factory = build_model_from_config
    else:
        defaults, create, factory, _ = joint_setup(job)
        expected = create(SUBJECTS[job.monkey], True)
        expected["config"]["training"].update(
            max_epochs=limit,
            patience=defaults.get("patience", limit + 1),
            validation_interval=defaults["validation_interval"],
        )
        check_signature(
            record, expected, ("schema_version", "fit_seed", "group", "partition", "variant", "split")
        )
    with torch.random.fork_rng(devices=[]):
        model = factory(record['config'], make_geometry(**record['config']['task']))
    check_selected(record, model, baseline=family == 'baseline')
    if check_data:
        require_fingerprints(record)
        validation_inputs(record, "cpu", subsets=("train", "validation"))
    return model


def completed_fit(job, path, epochs):
    """One reuse decision for the registry and the model-specific batch commands."""
    if not path.is_file():
        return False
    record = joblib.load(path)
    validate_record(job, record, epochs=epochs, check_data=True)
    if job.spec.family == "paired":
        return True
    stage = record.get("evaluation_stage")
    if stage not in ("validation_only", "test_finalized") or ("test" in record) != (
        stage == "test_finalized"
    ):
        raise ValueError("Inconsistent evaluation stage")
    if job.spec.family in ("standard", "posterior") and stage != "validation_only":
        raise ValueError("Expected a validation-only result")
    return record["stop_reason"] in ("max_epochs", "patience")


def fit_one(job, device, output=None, epochs=None, resume=False, smoke=False):
    """Fit one group, without any reporting, simulation or held-out evaluation."""
    if resume and smoke:
        raise ValueError("Smoke checks never resume")
    root = output or output_root(job.number)
    path = job.path(root)
    if not smoke:
        ensure_writable_destination(path)
    family = job.spec.family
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
        from uncertainty.training.paired import fit

        return fit(
            SimpleNamespace(
                monkey=job.monkey,
                group=job.group,
                output=root,
                method=job.spec.update,
                seed=SEED,
                choice=job.spec.choice,
                gaze=job.spec.gaze,
                device=device,
                unit_weights=job.spec.terminal_weight == 1,
                epochs=limit,
                smoke_test=smoke,
                resume=resume,
                eager=False,
                reference_kernels=False,
            )
        )
    from uncertainty.training.trainer import fit

    defaults, initial_record, factory, evaluate_conditions = joint_setup(job)
    args = SimpleNamespace(
        group=SUBJECTS[job.monkey],
        forgetting=True,
        max_epochs=limit,
        smoke_test=smoke,
        resume=resume,
        device=device,
        patience=defaults.get("patience", limit + 1),
        validation_interval=defaults["validation_interval"],
    )
    return fit(
        args,
        create_record=initial_record,
        model_factory=factory,
        evaluator=evaluate_conditions,
        destination=path,
    )


def run_batch(tasks, workers, device, output=None, epochs=None, smoke=False, dry_run=False):
    """Independent child processes isolate PyTorch settings and random streams."""

    def execute(job):
        path = job.path(output)
        cmd = [
            sys.executable,
            str(ROOT / "scripts/fit.py"),
            "--model-id",
            str(job.number),
            "--monkey",
            job.monkey,
            "--group",
            job.group,
            "--device",
            device,
        ]
        if output is not None:
            cmd.extend(["--output", str(output.resolve())])
        if epochs is not None:
            cmd.extend(["--epochs", str(epochs)])
        if smoke:
            cmd.append("--smoke-test")
        elif resume_path(path, job.spec.family).exists():
            cmd.append("--resume")
        print(" ".join(cmd), flush=True)
        if dry_run:
            return
        if smoke:
            subprocess.run(cmd, cwd=ROOT, check=True)
            return
        ensure_writable_destination(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with (path.parent / "training.log").open("a") as log:
            subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        if not completed_fit(job, path, job.epochs if epochs is None else epochs):
            raise RuntimeError(f"Fit incomplete at {path}. Check STOP and training.log before resuming.")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(execute, tasks))
