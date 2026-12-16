"""Paired closed-loop validation for Figure 3d–g. No model is fitted or simulated here."""

import joblib
import numpy as np
import pandas as pd

from paper.figure2.measurements import CONDITIONS, intervals
from uncertainty.data.datasets import SUBJECTS, group_datasets, path_targets, validation_inputs
from uncertainty.experiments.jobs import jobs
from uncertainty.paths import FITS

METRICS = ("top1", "top2", "higher_child", "coverage_gap")


def measure(gaze, lengths, choices, rewards, paths):
    """Return visit counts and trial-level numerators/denominators, pooling draws within task."""
    draws, n = lengths.shape
    width = gaze.shape[-1]
    if (gaze.shape[:2] != lengths.shape or choices.shape != lengths.shape
            or np.any((lengths < 0) | (lengths > width))
            or np.any((choices < 0) | (choices >= len(paths)))):
        raise ValueError("Invalid trial dimensions, fixation lengths or choices")
    valid = np.arange(width) < lengths[..., None]
    if np.any(valid & ((gaze < 1) | (gaze > 14))):
        raise ValueError("Invalid fixation ID")
    repeated = valid[..., 1:] & (gaze[..., 1:] == gaze[..., :-1])
    visits = lengths - repeated.sum(-1)

    # First direct fixation, separately in every trajectory. Node 0 is not a fixation.
    first = np.full((draws, n, 15), width, dtype=np.int32)
    a, b, t = np.nonzero(valid)
    np.minimum.at(first, (a, b, gaze[a, b, t]), t)

    # A run of repeats only has one exit. Count that exit if both children are new.
    a, b, t = np.nonzero(valid[..., 1:] & (gaze[..., :-1] <= 6))
    left = 2 * gaze[a, b, t] + 1
    nxt = gaze[a, b, t + 1]
    eligible = (((nxt == left) | (nxt == left + 1))
                & (first[a, b, left] > t) & (first[a, b, left + 1] > t)
                & (rewards[b, left - 1] != rewards[b, left]))
    task = b[eligible]
    chosen = nxt[eligible]
    sibling = 2 * left[eligible] + 1 - chosen
    higher = rewards[task, chosen - 1] > rewards[task, sibling - 1]

    scores = rewards[:, paths - 1].sum(-1)
    best = scores.argmax(1)
    if np.any((scores == scores.max(1, keepdims=True)).sum(1) != 1):
        raise ValueError("Coverage gap requires a unique optimal path")
    idx = np.arange(n)
    selected = scores[idx, choices]
    top1 = selected == scores.max(1)
    top2 = selected >= np.sort(scores, axis=1)[:, -2]
    coverage = (first[:, :, paths] < width).sum(-1)
    best_coverage = coverage[:, idx, best]
    # Scale the gap by 7 so the existing count bootstrap can sum exact integers.
    gap7 = 8 * best_coverage - coverage.sum(-1)
    count = np.full(n, draws)
    hits = np.column_stack([top1.sum(0), top2.sum(0), np.bincount(task[higher], minlength=n),
                            gap7.sum(0)])
    totals = np.column_stack([count, count, np.bincount(task, minlength=n), 7 * count])
    return visits, hits, totals


def simulation(source, fit, dataset, trials, paths):
    with np.load(FITS.parent / "simulation" / source / f"{dataset}.npz") as cache:
        if (cache["split"] != "validation" or cache["truncated"].any()
                or cache["state_sha256"] != fit["state_sha256"]
                or cache["input_sha256"] != fit["input_sha256"][dataset]["validation"]):
            raise ValueError(f"Outdated, unpaired or censored simulation: {source}/{dataset}")
        for field, expected in (("paths", paths), ("node_values", trials.node_values),
                                ("trial_ids", trials.trial_ids)):
            np.testing.assert_array_equal(cache[field], expected)
        return cache["fixations"], cache["lengths"], cache["choice"]


def collect():
    summary, distribution = [], []
    for job in jobs(15):
        main = joblib.load(job.path(FITS))
        hybrid = joblib.load(next(jobs(17, job.monkey, job.group)).path(FITS))
        if main["split"] != hybrid["split"] or main["input_sha256"] != hybrid["input_sha256"]:
            raise ValueError("Unmatched validation inputs")
        names = group_datasets(SUBJECTS[job.monkey])
        for name, part in validation_inputs(main, "cpu")[0].items():
            val = part["subsets"]["validation"]
            trials, geom = val["trials"], part["geometry"]
            keys, hits, totals = [], [], []
            for source, fit in (("monkey", None), ("belief_search", main), ("hybrid", hybrid)):
                if fit is None:
                    gaze, lengths = trials.fixations[None], trials.lengths[None]
                    choices = path_targets(trials, geom)[None]
                else:
                    gaze, lengths, choices = simulation(source, fit, name, trials, geom.paths)
                visits, h, t = measure(gaze, lengths, choices, trials.node_values, geom.paths)
                key = dict(monkey=job.monkey.capitalize(), condition=CONDITIONS[names.index(name)],
                           dataset=name, source=source, trials=trials.trial_count, draws=len(lengths))
                for k, count in enumerate(np.bincount(visits.ravel())):
                    distribution.append(dict(**key, fixations=k, count=count, probability=count/visits.size))
                keys.append(dict(**key, mean_raw=lengths.mean(), mean_fixations=visits.mean()))
                hits.append(h)
                totals.append(t)
            # Same resampled sessions (or trials) for all sources and endpoints.
            unit, (low, high) = intervals(np.column_stack(hits), np.column_stack(totals), val["sessions"])
            for j, key in enumerate(keys):
                for k, metric in enumerate(METRICS):
                    num, den = hits[j][:, k].sum(), totals[j][:, k].sum()
                    i = j * len(METRICS) + k
                    summary.append(dict(**key, metric=metric, estimate=num/den, low=low[i],
                                        high=high[i], unit=unit, numerator=num, denominator=den))
    table, pmf = pd.DataFrame(summary), pd.DataFrame(distribution)
    if len(table) != 120 or not np.isfinite(table[["estimate", "low", "high"]]).all().all():
        raise ValueError("Incomplete Figure 3 data")
    np.testing.assert_allclose(pmf.groupby(["dataset", "source"]).probability.sum(), 1)
    return table, pmf
