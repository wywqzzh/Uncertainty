"""Shared data boundary, eye metrics and frozen validation selection."""

import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[name] = '1'

from dataclasses import replace
import hashlib
from pathlib import Path
import subprocess

import joblib
import numpy as np
import yaml

from uncertainty.categorical import parse_model_config, prepare_data
from uncertainty.task import make_geometry, prepare_trials

ROOT = Path(__file__).resolve().parents[3]
STUDY = Path(__file__).parent / 'configs/study.yaml'


def load_study(path=STUDY):
    study = yaml.safe_load(Path(path).read_text())
    for split in study['folds'].values():
        groups = [split[k] for k in ('train', 'validation', 'development')]
        all_sessions = [s for group in groups for s in group]
        if (len(set(all_sessions)) != len(all_sessions)
                or set(all_sessions) & set(study['excluded_test_sessions'])
                or not max(groups[0]) < min(groups[1]) or not max(groups[1]) < min(groups[2])):
            raise ValueError('Folds must be chronological, disjoint, and exclude the old test.')
    return study


def load_data(study, fold, subset, config, *, trial_limit=None):
    """Select sessions before encoding labels; never create a test subset."""
    sessions = study['folds'][fold][subset]
    path = ROOT / study['path']
    if hashlib.sha256(path.read_bytes()).hexdigest() != study['sha256']:
        raise ValueError('Dataset hash differs from the frozen study.')
    frame = joblib.load(path)
    frame = frame.loc[frame.choice_valid & frame.session_id.astype(str).isin(sessions)].copy()
    if trial_limit is not None:
        frame = frame.iloc[:trial_limit]
    elif set(frame.session_id.astype(str)) != set(sessions):
        raise ValueError('A requested session has no eligible trials.')
    geometry = make_geometry(config['task']['scale'])
    model = parse_model_config(config['model'])
    trials = [dict(trial_id=int(row.trial_uid), node_values=row.node_values,
                   fixation_seq=row.fixation_seq, chosen_path=row.chosen_path,
                   optimal_path=row.optimal_path) for row in frame.itertuples()]
    batch = prepare_trials(trials, geometry)
    data = replace(prepare_data(batch, model), chosen_paths=batch.chosen_paths)
    return data, geometry, model, frame


def eye_metrics(probabilities, losses, data, sessions):
    active = np.arange(data.max_fixations)[None, :] < data.lengths[:, None]
    rows, steps = np.nonzero(active)
    targets = data.fixations[active] - 1
    prob = probabilities[active]
    loss = losses[active]
    if not len(rows) or not np.isfinite(prob).all() or not np.isfinite(loss).all():
        raise ValueError('Eye metrics need finite, nonempty predictions.')
    order = np.argsort(-prob, axis=1, kind='stable')
    hit1 = order[:, 0] == targets
    hit2 = np.any(order[:, :2] == targets[:, None], axis=1)
    brier = np.square(prob).sum(1) - 2 * prob[np.arange(len(rows)), targets] + 1
    conf = np.zeros((14, 14), dtype=np.int64)
    np.add.at(conf, (targets, order[:, 0]), 1)
    step_count = np.bincount(steps, minlength=data.max_fixations)
    calibration_bin = np.minimum((prob.max(1) * 10).astype(int), 9)
    sessions = np.asarray(sessions, dtype=str)
    session_metrics = {}
    for session in np.unique(sessions[rows]):
        mask = sessions[rows] == session
        session_metrics[session] = dict(prediction_count=int(mask.sum()), eye_top1=float(hit1[mask].mean()),
            eye_top2=float(hit2[mask].mean()), eye_nll_mean=float(loss[mask].mean()))
    return dict(prediction_count=len(rows), trial_count=data.trial_count,
        eye_nll=float(loss.sum()), eye_nll_mean=float(loss.mean()),
        eye_top1=float(hit1.mean()), eye_top2=float(hit2.mean()), brier=float(brier.mean()),
        trial_ids=data.trial_ids.copy(), sessions=sessions, trial_prediction_count=data.lengths.copy(),
        trial_eye_hits1=np.bincount(rows, weights=hit1, minlength=data.trial_count).astype(int),
        trial_eye_hits2=np.bincount(rows, weights=hit2, minlength=data.trial_count).astype(int),
        trial_eye_nll=np.bincount(rows, weights=loss, minlength=data.trial_count),
        step_count=step_count,
        step_top1=np.divide(np.bincount(steps, weights=hit1, minlength=len(step_count)), step_count,
                            out=np.full(len(step_count), np.nan), where=step_count>0),
        step_top2=np.divide(np.bincount(steps, weights=hit2, minlength=len(step_count)), step_count,
                            out=np.full(len(step_count), np.nan), where=step_count>0),
        calibration_count=np.bincount(calibration_bin, minlength=10),
        calibration_confidence_sum=np.bincount(calibration_bin, weights=prob.max(1), minlength=10),
        calibration_hit_sum=np.bincount(calibration_bin, weights=hit1, minlength=10),
        confusion=conf, per_session=session_metrics,
        session_mean_top1=float(np.mean([x['eye_top1'] for x in session_metrics.values()])))


def select_result(results, tolerance=0.01):
    """Validation only: NLL guard, then Top-1, NLL, parameter count, seed."""
    lowest = min(r['validation']['eye_nll_mean'] for r in results)
    eligible = [r for r in results if r['validation']['eye_nll_mean'] <= lowest + tolerance]
    return min(eligible, key=lambda r: (-r['validation']['eye_top1'],
        r['validation']['eye_nll_mean'], r['parameter_count'], r['fit_seed']))


def result_path(study, stage, model, fold, seed):
    return (ROOT / study['output'] / stage / model / fold / 'data' / study['dataset']
            / f"{study['dataset']}_seed-{seed}.joblib")


def atomic_save(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    try:
        joblib.dump(payload, temporary, compress=3)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def selection_path(study, stage, model, fold):
    return ROOT / study['output'] / stage / model / fold / 'selection.joblib'


def freeze_selection(study, stage, model, fold, count, *, selection_stage=None):
    paths = [result_path(study, stage, model, fold, study['seed']+i) for i in range(count)]
    results = [joblib.load(p) for p in paths]
    if any(r['study'] != study or r['fit_seed'] != study['seed']+i for i,r in enumerate(results)):
        raise ValueError('Candidate results do not share the frozen study and seed sequence.')
    chosen = select_result(results, study['nll_tolerance'])
    source = paths[chosen['fit_seed']-study['seed']]
    selection = dict(source=str(source.relative_to(ROOT)), sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                     fit_seed=chosen['fit_seed'], count=count, study=study,
                     rule='V NLL within 0.01 of minimum, then highest V Top-1')
    path = selection_path(study, selection_stage or stage, model, fold)
    if path.exists() and joblib.load(path) != selection:
        raise ValueError(f'Selection already frozen differently: {path}')
    atomic_save(selection, path)
    return chosen


def load_selected(study, stage, model, fold):
    selection = joblib.load(selection_path(study, stage, model, fold))
    source = ROOT / selection['source']
    if selection['study'] != study or hashlib.sha256(source.read_bytes()).hexdigest() != selection['sha256']:
        raise ValueError('Frozen selected checkpoint changed.')
    return joblib.load(source)


def code_commit():
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
