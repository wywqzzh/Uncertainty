"""Match saved records to requested experiments before loading or reusing weights."""

import json
import math

import joblib
import torch

from uncertainty.config import SEED, default_config, settings
from uncertainty.data.datasets import (
    DATASETS,
    SPLIT_MANIFEST,
    SUBJECTS,
    prepare_conditions,
    validate_split,
    validation_inputs,
)
from uncertainty.models.baseline import SCHEMA, build_model_from_config
from uncertainty.paths import FITS
from uncertainty.task import make_geometry
from uncertainty.training.checkpoint import load_weights
from uncertainty.training.integrity import (
    check_paired_identity,
    check_selected,
    check_signature,
    require_fingerprints,
)


def check_paired(record, monkey, group, method, seed, epochs, *, check_data=False, gaze="belief"):
    """A directory name alone cannot identify a training run."""
    from uncertainty.training.bayesian import initialize

    model, fresh = initialize(monkey, group, method, seed, gaze=gaze)
    check_paired_identity(record, fresh)
    for key in ('task', 'data', 'model', 'seed'):
        if fresh['config'][key] != record['config'][key]:
            raise ValueError(f"Configuration mismatch: {key}")
    training = fresh['config']['training']
    training['max_epochs'] = epochs
    for key, value in training.items():
        if value != record['config']['training'][key]:
            raise ValueError(f"Training protocol mismatch: {key}")
    if record['epochs'] != epochs or len(record['history']) != epochs:
        raise ValueError("Incomplete fit or wrong epoch count")
    check_selected(record, model, paired=True)
    # A validation-selected checkpoint may still be awaiting its full replay.
    # Reuse and full verification require the final scores for every condition.
    if check_data or 'final_by_condition' in record or 'final_validation' in record:
        if set(record.get("final_by_condition", {})) != set(record["split"]) or not math.isfinite(
            record.get('final_validation', {}).get('score', math.nan)
        ):
            raise ValueError("Missing final validation metrics")
    if check_data and 'input_sha256' in record:
        require_fingerprints(record)
        prepare_conditions(record, ('train', 'validation'), 'cpu')
    return model


def validate_record(job, record, *, epochs=None, check_data=False):
    """Check identity against the requested job, never against the file name alone."""
    family = job.spec['family']
    limit = job.epochs if epochs is None else epochs
    if family == "paired":
        if check_data:
            require_fingerprints(record)
        return check_paired(
            record,
            job.monkey,
            job.group,
            job.spec['update'],
            SEED,
            limit,
            check_data=check_data,
            gaze=job.spec['gaze'],
        )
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
        from uncertainty.models.diffusion import build_model as factory
        from uncertainty.training.diffusion import initial_record as create

        defaults = settings("training/defaults")
        expected = create(SUBJECTS[job.monkey], True)
        expected["config"]["training"].update(
            max_epochs=limit,
            patience=defaults.get("patience", limit + 1),
            validation_interval=defaults["validation_interval"],
        )
        check_signature(
            record,
            expected,
            ("schema_version", "fit_seed", "group", "partition", "variant", "split"),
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
    if job.spec['family'] == "paired":
        return True
    stage = record.get("evaluation_stage")
    if stage not in ("validation_only", "test_finalized") or ("test" in record) != (
        stage == "test_finalized"
    ):
        raise ValueError("Inconsistent evaluation stage")
    return record["stop_reason"] in ("max_epochs", "patience")


def load_job(job, device="cpu", root=None):
    """Load the selected weights. An explicit output root requires input fingerprints."""
    path = job.archive if root is None else job.path(root)
    record = joblib.load(path)
    limit = None if root is None else record["config"]["training"]["max_epochs"]
    model = validate_record(
        job, record, epochs=limit, check_data=root is not None or job.spec['root'] == FITS
    )
    load_weights(model, record)
    return model.to(device).eval(), record


def stored_scores(job, record):
    if job.spec['family'] == "paired":
        return record["final_by_condition"]
    if job.spec['family'] == "baseline":
        return {record["dataset"]: record["validation"]}
    return record["validation"]["conditions"]
