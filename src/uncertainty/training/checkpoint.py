"""Read selected weights and save or restore complete training state."""

from __future__ import annotations

from functools import wraps
from pathlib import Path

import joblib
import torch

from uncertainty.models.baseline import SCHEMA, build_model_from_config
from uncertainty.paths import ensure_writable_destination
from uncertainty.task import make_geometry
from uncertainty.training.integrity import (
    check_selected,
    check_signature,
    check_state,
    require_fingerprints,
    state_digest,
)


def save_result(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        joblib.dump(result, temporary, compress=3)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_result(path: Path) -> dict:
    result = joblib.load(path)
    if result["schema_version"] != SCHEMA:
        raise ValueError(f"Expected {SCHEMA}: {path}")
    return result


def state_copy(model):
    return {key: value.detach().cpu().numpy().copy() for key, value in model.state_dict().items()}


def load_weights(model, record):
    check_state(model, record["state_dict"], record.get("state_sha256"))
    model.load_state_dict({k: torch.as_tensor(v) for k, v in record['state_dict'].items()})


def load_fitted_model(path: str | Path, device: str | torch.device = "cpu"):
    """Return model, geometry and saved result from one joblib fit artifact."""
    result = load_result(Path(path))
    geometry = make_geometry(**result["config"]["task"])
    model = build_model_from_config(result["config"], geometry)
    load_weights(model, result)
    model = model.to(device)
    model.eval()
    return model, geometry, result


def resume_path(path: Path, family: str) -> Path:
    """Optimizer snapshots are distinct from validation-selected weights."""
    if family == "baseline":
        return path.with_suffix(".training.pt")
    return path.parent / ("progress.pt" if family == "paired" else "training_state.pt")


def atomic_save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_training_state(path, model, optimizer, record, rng, meaningful, meaningful_epoch):
    """Current optimizer state and selected model are two different snapshots."""
    state = model.state_dict()
    atomic_save(
        path,
        dict(
            model=state,
            model_sha256=state_digest(state),
            optimizer=optimizer.state_dict(),
            result=record,
            numpy_rng=rng.bit_generator.state,
            torch_rng=torch.get_rng_state(),
            meaningful=meaningful,
            meaningful_epoch=meaningful_epoch,
            cuda_rng=torch.cuda.get_rng_state_all() if next(model.parameters()).is_cuda else None,
        ),
    )


def restore_optimizer(saved, model, optimizer):
    if not saved.get("model_sha256"):
        raise ValueError("No checksum for the latest optimizer snapshot")
    check_state(model, saved["model"], saved["model_sha256"])
    groups = saved["optimizer"]["param_groups"]
    if len(groups) != len(optimizer.param_groups):
        raise ValueError("Resume mismatch: optimizer groups")
    for old, new in zip(groups, optimizer.param_groups):
        for key in ('lr', 'betas', 'eps', 'weight_decay', 'amsgrad', 'maximize', 'fused'):
            if old.get(key) != new.get(key):
                raise ValueError(f"Resume mismatch: optimizer {key}")
    if not saved['optimizer']['state']:
        raise ValueError('Missing Adam state')
    model.load_state_dict(saved['model'])
    optimizer.load_state_dict(saved['optimizer'])
    for param, state in optimizer.state.items():
        step = state.get('step')
        if not torch.is_tensor(step) or step.ndim != 0 or not torch.isfinite(step) or step < 1:
            raise ValueError('Invalid Adam step')
        for key in ('exp_avg', 'exp_avg_sq'):
            if (
                key not in state
                or state[key].shape != param.shape
                or not torch.isfinite(state[key]).all()
            ):
                raise ValueError('Invalid Adam state')


def restore_training_state(path, fresh, model, optimizer, rng, *, baseline=False):
    if not path.is_file():
        raise FileNotFoundError(
            f"No optimizer state at {path}. A best-weight snapshot alone cannot resume."
        )
    saved = torch.load(path, map_location='cpu', weights_only=False)
    record = saved['result']
    check_signature(
        record,
        fresh,
        (
            'schema_version',
            'fit_seed',
            'dataset',
            'group',
            'variant',
            'partition',
            'split',
            'device',
            'input_sha256',
        ),
    )
    if (
        record.get('evaluation_stage') != 'validation_only'
        or 'test' in record
        or 'numerical_audit' in record
    ):
        raise ValueError('Cannot resume a finalized or audited run')
    require_fingerprints(record)
    check_selected(record, model, baseline=baseline)
    if not 1 <= saved['meaningful_epoch'] <= record['epochs']:
        raise ValueError('Invalid early stopping state')
    restore_optimizer(saved, model, optimizer)
    rng.bit_generator.state = saved['numpy_rng']
    torch.set_rng_state(saved['torch_rng'])
    if next(model.parameters()).is_cuda:
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
    return record, saved['meaningful'], saved['meaningful_epoch']


def guard_training(path, state_path, *, resume, overwrite=False):
    """A reconstruction from a progress-only file would silently restart training."""
    ensure_writable_destination(path)
    ensure_writable_destination(state_path)
    if path.exists():
        record = joblib.load(path)
        if (
            record.get('evaluation_stage') == 'test_finalized'
            or 'test' in record
            or 'numerical_audit' in record
        ):
            raise ValueError('Finalized or audited runs cannot re-enter training')
        if resume and record.get('stop_reason') not in ('requested', 'running'):
            raise ValueError('This fit is complete. Use a separate directory for a new experiment.')
    progress = path.with_suffix('.progress.joblib')
    if resume:
        if (path.parent / 'STOP').exists():
            raise ValueError(f'Remove {path.parent / "STOP"} before resuming')
        if not state_path.is_file():
            raise FileNotFoundError(f'No resumable optimizer state at {state_path}')
    elif not overwrite and any(p.exists() for p in (path, progress, state_path)):
        raise FileExistsError(
            f'Existing run in {path.parent}. Use --resume with optimizer state or a new directory.'
        )


def deterministic_fit(fn):
    @wraps(fn)
    def run(*args, **kwargs):
        enabled = torch.are_deterministic_algorithms_enabled()
        warn = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            return fn(*args, **kwargs)
        finally:
            torch.use_deterministic_algorithms(enabled, warn_only=warn)

    return run
