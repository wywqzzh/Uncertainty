"""Value guidance before direct fixation. Only frozen validation trajectories are used."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from paper.figure2.measurements import CONDITIONS
from paper.figure3.behavior import simulation
from uncertainty.data.datasets import SUBJECTS, group_datasets, validation_inputs
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.replay import load_job
from uncertainty.paths import FITS, ROOT
from uncertainty.task import make_geometry

TABLES = ROOT / "data/paper/figure4"
SOURCES = ("monkey", "belief_search")
PROBES = ("one_step", "downstream", "local", "intermediate")
DESC = make_geometry(1).descendants
MIN_EVENTS = 20


def sibling_sensitivity(weight, *, entropy=False):
    """Slope of the sibling log odds with respect to j's normalized mean or entropy."""
    if weight.shape != (14, 43):
        raise ValueError("Expected a 14 × 43 fixation readout")
    j = np.arange(14)
    sibling = j ^ 1  # Zero-based pairs (0, 1), (2, 3), ..., (12, 13).
    column = j + (14 if entropy else 0)
    return pd.DataFrame(
        dict(
            node=j + 1,
            sibling=sibling + 1,
            level=np.repeat([1, 2, 3], [2, 4, 8]),
            self_weight=weight[j, column],
            sibling_weight=weight[sibling, column],
            sensitivity=weight[j, column] - weight[sibling, column],
        )
    )


def parameter_tables(output):
    """One row per fitted node. The three low contrasts share one readout."""
    records = []
    for job in jobs(15):
        model, fit = load_job(job, root=FITS)
        records.append(
            sibling_sensitivity(model.gaze.weight.detach().numpy()).assign(
                monkey=job.monkey.capitalize(),
                fit=job.group,
                state_sha256=fit["state_sha256"],
            )
        )
    nodes = pd.concat(records, ignore_index=True)
    levels = nodes.groupby(["monkey", "fit", "level"], as_index=False).agg(
        nodes=("node", "size"), sensitivity=("sensitivity", "mean")
    )
    nodes.to_csv(output / "sensitivity_by_node.csv", index=False)
    levels.to_csv(output / "value_sensitivity.csv", index=False)


def forks(gaze, lengths, values):
    """One first entry per fork and trajectory. No choice labels or future visits."""
    reps, n, width = gaze.shape
    valid = np.arange(width) < lengths[..., None]
    if (
        lengths.shape != (reps, n)
        or values.shape != (n, 14)
        or np.any((lengths < 0) | (lengths > width))
    ):
        raise ValueError("Invalid trajectory dimensions")
    if np.any((gaze[valid] < 1) | (gaze[valid] > 14)):
        raise ValueError("Invalid fixation")
    # A repeated parent is harmless. Only the last gaze before leaving it can enter a child.
    first = np.full((reps, n, 15), width, dtype=int)
    r, i, t = np.nonzero(valid)
    np.minimum.at(first, (r, i, gaze[r, i, t]), t)
    p, dest = gaze[..., :-1], gaze[..., 1:]
    r, i, t = np.nonzero(valid[..., 1:] & (p <= 6) & ((dest - 1) // 2 == p))
    parent = p[r, i, t]
    entered = dest[r, i, t]
    # For the pooled child comparison, earlier gaze on a grandchild is allowed.
    child = 2 * parent + 1
    fresh = (first[r, i, child] > t) & (first[r, i, child + 1] > t)
    clean = np.all((first[r, i] > t[:, None]) | ~DESC[parent], axis=1)
    frames = {}
    for probe in PROBES:
        if probe == "one_step":
            take = fresh
        elif probe == "local":
            take = fresh & (parent >= 3)
        else:
            take = clean & (parent <= 2)
        # a and b are siblings in the fixed task order, not the chosen and rejected nodes.
        trial, par = i[take], parent[take]
        a = 2 * par + 1
        ra, rb = values[trial, a - 1], values[trial, a]
        if probe in ("one_step", "local"):
            va, vb = ra, rb
            x, y = np.minimum(ra, rb), np.maximum(ra, rb)
        else:
            # Reciprocal controls for immediate rewards and leaf maxima from the same level.
            ma = np.maximum(values[trial, 2 * a], values[trial, 2 * a + 1])
            mb = np.maximum(values[trial, 2 * a + 2], values[trial, 2 * a + 3])
            if probe == "downstream":
                va, vb, x, y = ma, mb, ra, rb
            else:
                va, vb, x, y = ra, rb, ma, mb
        frame = pd.DataFrame(
            dict(
                trial=trial,
                step=t[take] + 1,
                parent=par,
                reward_a=ra,
                reward_b=rb,
                target_a=va,
                target_b=vb,
                stratum=(par.astype(int) * 7 + x) * 7 + y,
                high_a=va > vb,
                picked_a=entered[take] == a,
            )
        )
        frame["hit"] = (frame.high_a == frame.picked_a).astype(float)
        frames[probe] = frame.loc[va != vb].copy()
    return frames


def counts(events, units, n_units, strata):
    """Cluster totals. All 128 repeats and all transitions of a trial stay together."""
    ids = strata.get_indexer(events.stratum)
    keep = ids >= 0
    idx = (
        units[events.trial.to_numpy()[keep]],
        ids[keep],
        events.high_a.to_numpy()[keep].astype(int),
    )
    a = np.zeros((n_units, len(strata), 2, 2))
    np.add.at(a[..., 0], idx, 1)
    np.add.at(a[..., 1], idx, events.loc[keep, "hit"].to_numpy(dtype=float))
    return a


def standardize(raw):
    """Balance both orientations inside each stratum, weighting by observed overlap."""
    # batch x stratum x orientation x [sources, (n, sum)]
    den, hits = raw[..., 0], raw[..., 1]
    ref = den[..., 0]
    weight = ref.prod(2) / np.maximum(ref.sum(2), 1)
    weight *= (den > 0).all(axis=(2, 3))
    rate = (hits / np.maximum(den, 1)).mean(2)
    total = weight.sum(1, keepdims=True)
    return np.divide(
        (weight[..., None] * rate).sum(1),
        total,
        out=np.full((len(raw), rate.shape[-1]), np.nan),
        where=total > 0,
    )


def matched(frames, units, weights):
    observed = frames["monkey"]
    strata = pd.Index(observed.stratum.unique())
    stats = [counts(frames[k], units, weights.shape[1], strata) for k in SOURCES]
    hist = np.stack(stats, axis=-2)
    support = (hist[..., 0].sum(0) > 0).all(axis=(1, 2))
    hist = hist[:, support]
    n = hist[..., 0].sum((0, 1, 2)).astype(int)
    if n[0] < MIN_EVENTS:
        return n, int(support.sum()), np.full((len(weights), len(SOURCES)), np.nan)
    flat = hist.reshape(len(hist), -1)
    result = [
        standardize((w @ flat).reshape(len(w), *hist.shape[1:]))
        for w in np.array_split(weights, (len(weights) + 255) // 256)
    ]
    return n, int(support.sum()), np.concatenate(result)


def summary(values):
    good = np.isfinite(values[1:])
    low, high = (
        np.quantile(values[1:][good], [0.025, 0.975]) if good.mean() >= 0.95 else (np.nan, np.nan)
    )
    return dict(estimate=values[0], low=low, high=high, valid_boot=int(good.sum()))


def unadjusted(events, units, weights):
    """Pool individual transitions across levels, resampling entire clusters."""
    cluster = units[events.trial.to_numpy()]
    n = weights @ np.bincount(cluster, minlength=weights.shape[1])
    hits = weights @ np.bincount(cluster, weights=events.hit, minlength=weights.shape[1])
    rate = np.divide(hits, n, out=np.full(len(n), np.nan), where=n > 0)
    return dict(events=int(n[0]), hits=int(hits[0]), **summary(rate))


def resampling(parts, seed, repeats):
    """Use the very same resampled sessions for each of the four mask contrasts."""
    groups = {condition: v["sessions"] for condition, v in parts.items()}
    days = np.unique(np.concatenate([s for c, s in groups.items() if c != "No mask"]))
    rng = np.random.default_rng(seed)

    def draws(n):
        return np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), repeats)])

    common = draws(len(days))
    for c, labels in groups.items():
        if c != "No mask":
            yield c, "session", np.searchsorted(days, labels), common
        else:
            ids, keys = pd.factorize(labels, sort=True)
            trial = len(keys) == 1
            n = len(labels) if trial else len(keys)
            yield c, "trial" if trial else "session", np.arange(n) if trial else ids, draws(n)


def collect(monkey):
    """Use the selected belief model's 128 stored closed-loop draws for each layout."""
    blocks, audit, events = {}, [], []
    datasets = group_datasets(SUBJECTS[monkey])
    for job in jobs(15, monkey):
        fit = joblib.load(job.path(FITS))
        data, _ = validation_inputs(fit, "cpu")
        for name, part in data.items():
            condition = CONDITIONS[datasets.index(name)]
            val = part["subsets"]["validation"]
            tr = val["trials"]
            gaze, lengths, _ = simulation("belief_search", fit, name, tr, part["geometry"].paths)
            with np.load(FITS.parent / "simulation" / "belief_search" / f"{name}.npz") as cache:
                sim_seed = int(cache["seed"])
                if (
                    cache["dataset"] != name
                    or cache["model"] != "belief_search"
                    or len(lengths) != 128
                ):
                    raise ValueError(f"Unexpected simulation metadata for {name}")
            block = dict(
                sessions=val["sessions"],
                monkey=forks(tr.fixations[None], tr.lengths[None], tr.node_values),
                belief_search=forks(gaze, lengths, tr.node_values),
            )
            for probe, frame in block["monkey"].items():
                events.append(
                    frame.assign(
                        dataset=name,
                        trial_id=tr.trial_ids[frame.trial],
                        session=val["sessions"][frame.trial],
                        probe=probe,
                    )
                )
            for key in SOURCES:
                audit.append(
                    dict(
                        dataset=name,
                        source=key,
                        trials=len(tr.lengths),
                        sessions=len(set(val["sessions"])),
                        draws=1 if key == "monkey" else len(lengths),
                        split="validation",
                        **{probe: len(block[key][probe]) for probe in PROBES},
                        simulation_seed=sim_seed if key == "belief_search" else "",
                        input_sha256=fit["input_sha256"][name]["validation"],
                        state_sha256=fit["state_sha256"] if key == "belief_search" else "",
                    )
                )
            blocks[condition] = block
            print(
                name,
                "one_step",
                len(block["monkey"]["one_step"]),
                "downstream",
                len(block["monkey"]["downstream"]),
                flush=True,
            )
    return blocks, audit, events


def analyze(output, seed, repeats):
    output.mkdir(exist_ok=True, parents=True)
    parameter_tables(output)
    sources, trials, results, contrasts, gaps = [], [], [], [], []
    raw = []
    for monkey in ("xixi", "yaya"):
        blocks, audit, events = collect(monkey)
        sources.extend(audit)
        trials.extend(events)
        changes = {}
        for condition, unit, ids, weights in resampling(blocks, seed, repeats):
            block = blocks[condition]
            for source in SOURCES:
                raw.append(
                    dict(
                        monkey=monkey.capitalize(),
                        condition=condition,
                        source=source,
                        unit=unit,
                        **unadjusted(block[source]["one_step"], ids, weights),
                    )
                )
            for probe in PROBES:
                n, groups, prob = matched({s: block[s][probe] for s in SOURCES}, ids, weights)
                gaps.append(
                    dict(
                        monkey=monkey.capitalize(),
                        condition=condition,
                        probe=probe,
                        **summary(prob[:, 0] - prob[:, 1]),
                    )
                )
                for i, source in enumerate(SOURCES):
                    results.append(
                        dict(
                            monkey=monkey.capitalize(),
                            condition=condition,
                            unit=unit,
                            units=len(np.unique(ids)),
                            seed=seed,
                            boot=repeats,
                            probe=probe,
                            source=source,
                            matched_n=n[i],
                            strata=groups,
                            **summary(prob[:, i]),
                        )
                    )
                    if condition in ("0.0625", "1"):
                        changes.setdefault((probe, source), {})[condition] = prob[:, i]
        for (probe, source), series in changes.items():
            diff = series["1"] - series["0.0625"]
            effects = {probe: diff}
            if probe != "downstream":
                other = changes["downstream", source]
                effects[probe + "_minus_downstream"] = diff - (other["1"] - other["0.0625"])
            for label, contrast in effects.items():
                contrasts.append(
                    dict(
                        monkey=monkey.capitalize(),
                        probe=label,
                        source=source,
                        contrast="1 minus 0.0625",
                        **summary(contrast),
                    )
                )
    for name, table in [
        ("sources", pd.DataFrame(sources)),
        ("observed_forks", pd.concat(trials)),
        ("estimates", pd.DataFrame(results)),
        ("one_step_raw", pd.DataFrame(raw)),
        ("monkey_minus_belief", pd.DataFrame(gaps)),
        ("contrast_effects", pd.DataFrame(contrasts)),
    ]:
        table.to_csv(output / f"{name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1234, help="Bootstrap seed")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--output", type=Path, default=TABLES)
    args = parser.parse_args()
    torch.set_num_threads(1)
    analyze(args.output, args.seed, args.bootstrap)
