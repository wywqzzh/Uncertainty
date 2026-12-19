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
    check_paired_identity,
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


def record_best(record, model, epoch, validation, **details):
    """一次保存同一轮的权重、摘要和校验值。调用方按各模型的验证指标判断是否更优。"""
    state = state_copy(model)
    record.update(
        best_epoch=epoch,
        state_dict=state,
        state_sha256=state_digest(state),
        validation=validation,
        **details,
    )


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


def _check_adam_state(state, param):
    step = state.get("step")
    if not torch.is_tensor(step) or step.ndim != 0 or not torch.isfinite(step):
        raise ValueError("Invalid Adam step")
    if step < 1 or not float(step).is_integer():
        raise ValueError("Invalid Adam step")
    for key in ("exp_avg", "exp_avg_sq"):
        moment = state.get(key)
        if (
            not torch.is_tensor(moment)
            or moment.shape != param.shape
            or moment.dtype != param.dtype
            or not torch.isfinite(moment).all()
        ):
            raise ValueError(f"Invalid Adam state: {key}")
    if (state["exp_avg_sq"] < 0).any():
        raise ValueError("Negative Adam second moment")


def restore_optimizer(saved, model, optimizer):
    """先校验完整快照，再同时恢复权重和优化器，防止部分参数从零动量继续训练。"""
    if not saved.get("model_sha256"):
        raise ValueError("No checksum for the latest optimizer snapshot")
    check_state(model, saved["model"], saved["model_sha256"])
    snapshot = saved["optimizer"]
    groups = snapshot["param_groups"]
    expected = optimizer.state_dict()["param_groups"]
    if len(groups) != len(expected):
        raise ValueError("Resume mismatch: optimizer groups")
    for old, new in zip(groups, expected):
        for key in ("params", "lr", "betas", "eps", "weight_decay", "amsgrad", "maximize", "fused"):
            if old.get(key) != new.get(key):
                raise ValueError(f"Resume mismatch: optimizer {key}")

    # PyTorch 允许按需初始化缺失的动量。项目中的 Adam 断点保存在完整更新之后，
    # 此时每个参数都应有对应状态。只遍历已保存的条目会漏掉整项缺失的参数。
    ids = [i for group in groups for i in group["params"]]
    states = snapshot["state"]
    if set(ids) != states.keys():
        raise ValueError("Missing or unexpected Adam state")
    params = (p for group in optimizer.param_groups for p in group["params"])
    for index, param in zip(ids, params, strict=True):
        _check_adam_state(states[index], param)
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(snapshot)


def save_progress(path, rec, model, optimizer, rng, sampler):
    state = model.state_dict()
    atomic_save(
        path,
        dict(
            record=rec,
            model=state,
            model_sha256=state_digest(state),
            optimizer=optimizer.state_dict(),
            rng=rng.bit_generator.state,
            sampler=sampler.get_state(),
        ),
    )


def resume_progress(progress, rec, model, optimizer, rng, sampler):
    saved = torch.load(progress, map_location='cpu', weights_only=False)
    for key in ('schema_version', 'split', 'config', 'device', 'cuda_graph', 'replay_seeds'):
        if rec[key] != saved['record'][key]:
            raise ValueError(f'Resume mismatch: {key}')
    if saved["record"].get("input_sha256") != rec.get("input_sha256"):
        raise ValueError("Resume mismatch: training or validation inputs")
    if model.fast_cuda != saved['record'].get('fast_cuda', False):
        raise ValueError('Resume mismatch: fast_cuda')
    if 'epochs' in rec:
        check_paired_identity(saved['record'], rec)
        require_fingerprints(saved['record'])
        check_selected(saved['record'], model, paired=True)
    restore_optimizer(saved, model, optimizer)
    rng.bit_generator.state = saved['rng']
    sampler.set_state(saved['sampler'])
    return saved['record']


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
