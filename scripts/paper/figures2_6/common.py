"""Read-only sources and shared statistics for paper Figures 2–6."""

from pathlib import Path
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from scripts.paper.figure1.analyze import ROOT, CONDITIONS, GROUPS
from scripts.descriptive.bayesian_dynamic_decision.common import DATASET_PATHS, select_trials
from uncertainty.task import make_geometry

DATA = ROOT / "data/paper"
FIGURES = ROOT / "figures/paper"
JOINT = ROOT / "exploration/bayesian_dynamic_decision_race_joint"
VARIANTS = ("no_forgetting", "forgetting")
NON_DDM = "non_ddm_per_condition"
GEOMETRY = make_geometry(1.0)
DEPTH = np.array([0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3])
PARENT = np.array([-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6])
SEEDS = (1234, 1235, 1236)
SOURCES = {}


def load(path):
    path = Path(path)
    if str(path) not in SOURCES:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(2**20), b""):
                digest.update(block)
        SOURCES[str(path)] = digest.hexdigest()
    return joblib.load(path)


def contexts():
    for monkey, (group, prefix, reference) in GROUPS.items():
        records = {v: load(JOINT / group / v / "joint_seed-1234.joblib") for v in VARIANTS}
        for condition in CONDITIONS:
            dataset = reference if condition == "reference" else f"{prefix}-{condition}_dedup"
            frame = select_trials(load(DATASET_PATHS[dataset]), dataset, 2.4).copy()
            frame["session_id"] = frame.session_id.astype(str)
            split = records["no_forgetting"]["split"][dataset]
            assert split == records["forgetting"]["split"][dataset]
            yield dict(
                monkey=monkey,
                group=group,
                condition=condition,
                dataset=dataset,
                frame=frame,
                split=split,
                records=records,
            )


def folder(number):
    path = DATA / f"figure{number}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def write(table, number, name):
    pd.DataFrame(table).to_csv(folder(number) / f"{name}.csv", index=False)


def tags(context):
    return {k: context[k] for k in ("monkey", "condition", "dataset")}


def clusters(frame):
    # One stored reference session cannot support a session bootstrap.
    return (
        frame.session_id.astype(str) if frame.session_id.nunique() > 1 else frame.trial_uid.astype(str)
    )


def interval(boot):
    values = np.asarray(boot)
    finite = values[np.isfinite(values)]
    return np.quantile(finite, [0.025, 0.975]) if len(finite) else (np.nan, np.nan)


def ratio(frame, numerator, denominator=None, draws=2000):
    """Ratio of sums, resampling sessions (tasks for a one-session dataset)."""
    values = np.asarray(numerator, float)
    count = np.ones(len(frame)) if denominator is None else np.asarray(denominator, float)
    codes, names = pd.factorize(clusters(frame), sort=True)
    sums = np.bincount(codes, weights=values, minlength=len(names))
    counts = np.bincount(codes, weights=count, minlength=len(names))
    weights = np.random.default_rng(1234).multinomial(
        len(names), np.full(len(names), 1 / len(names)), draws
    )
    den = weights @ counts
    boot = np.divide(weights @ sums, den, out=np.full(draws, np.nan), where=den > 0)
    mean = values.sum() / count.sum() if count.sum() else np.nan
    low, high = interval(boot)
    return (
        dict(
            mean=mean, lower=low, upper=high, n=len(frame), denominator=count.sum(), clusters=len(names)
        ),
        boot,
    )


def standardized(rows, outcome, group, levels, strata, draws=1000):
    """Common support across groups; weights derived ONLY from real observations.

    Cluster bootstrap resamples paired sessions. In each replicate, unsupported
    strata are removed jointly, then the resampled real weights are normalized.
    Thus no model supplies the target covariate distribution. Seed repeats have
    weight 1/3 and share the original task/session cluster.
    """
    part = rows.dropna(subset=[outcome, group, *strata]).copy()
    part = part.loc[part[group].isin(levels)]
    if part.empty:
        return [], np.full((draws, len(levels)), np.nan)
    if "weight" not in part:
        part["weight"] = 1.0
    part["cluster"] = clusters(part)
    codes, session_names = pd.factorize(part.cluster, sort=True)
    stratum_codes, stratum_names = pd.factorize(pd.MultiIndex.from_frame(part[strata]), sort=True)
    group_codes = pd.Categorical(part[group], categories=levels).codes
    shape = (len(session_names), len(stratum_names), len(levels))
    counts, sums, real = np.zeros(shape), np.zeros(shape), np.zeros(shape[:2])
    index = (codes, stratum_codes, group_codes)
    np.add.at(counts, index, part.weight)
    np.add.at(sums, index, part.weight * part[outcome])
    is_real = part.source.eq("real").to_numpy() if "source" in part else np.ones(len(part), bool)
    np.add.at(real, (codes[is_real], stratum_codes[is_real]), part.weight.to_numpy()[is_real])

    def estimate(s, n, target):
        supported = (n > 0).all(-1)
        w = target * supported
        total = w.sum(-1, keepdims=True)
        w = np.divide(w, total, out=np.zeros_like(w), where=total > 0)
        means = np.divide(s, n, out=np.zeros_like(s), where=n > 0)
        result = (w[..., None] * means).sum(-2)
        result = np.where(total > 0, result, np.nan)
        return result, supported, w

    point, support, weights = estimate(sums.sum(0), counts.sum(0), real.sum(0))
    n_sessions = len(session_names)
    resamples = np.random.default_rng(1234).multinomial(
        n_sessions, np.full(n_sessions, 1 / n_sessions), draws
    )
    boot, _, _ = estimate(
        np.einsum("bs,skg->bkg", resamples, sums),
        np.einsum("bs,skg->bkg", resamples, counts),
        resamples @ real,
    )
    coverage = real.sum(0)[support].sum() / real.sum() if real.sum() else 0.0
    output = []
    for j, level in enumerate(levels):
        lower, upper = interval(boot[:, j])
        output.append(
            dict(
                x=level,
                mean=point[j],
                lower=lower,
                upper=upper,
                n=int(part.loc[(group_codes == j) & support[stratum_codes], "trial_uid"].nunique()),
                events=float(counts.sum(0)[support, j].sum()),
                strata=int(support.sum()),
                real_coverage=coverage,
                bootstrap_valid=int(np.isfinite(boot[:, j]).sum()),
            )
        )
    return output, boot


def save_provenance():
    path = DATA / "figures2_6_sources.json"
    path.write_text(
        json.dumps(
            dict(
                sources=SOURCES,
                bootstrap_seed=1234,
                rule="Read-only existing results; no refit, simulation generation, or model selection.",
            ),
            indent=2,
        )
        + "\n"
    )
