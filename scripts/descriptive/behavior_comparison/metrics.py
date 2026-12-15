"""Observable-behaviour comparison on saved validation layouts and closed-loop simulations."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from uncertainty.task.geometry import make_geometry

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "exploration"
STANDARD = EXP / "bayesian_dynamic_decision_choice_confirmation_standard"
OUTPUT = EXP / "twelve_model_behavior"
CONDITIONS = ("No mask", "1", "0.25", "0.125", "0.0625")
MONKEYS = ("Xixi", "Yaya")
GROUPS = ((4, 5, 6), (8, 9, 10), (11, 12, 13), (14, 15, 16))
PAIRED_RUNS = (
    ("paired_belief_updates", "sampled"),
    ("paired_belief_updates_unit", "sampled"),
    ("paired_belief_updates_expected_unit", "expected"),
)
MODELS = (0, *sum(GROUPS, ()))
GEOMETRY = make_geometry(1.0, layout="bhv")
PATHS = GEOMETRY.paths
# Allow longer observed trials than the 30-fixation simulation horizon.
REWARDS = ("None", "3–9", "10–12", "13–18")


def collapse(fix, lengths):
    """One row per trial. Collapse only consecutive equal nodes within a trial."""
    t = np.arange(fix.shape[1])
    live = t[None, :] < lengths[:, None]
    if not (
        np.all(lengths >= 0)
        and np.all(lengths <= fix.shape[1])
        and np.all((fix[live] >= 1) & (fix[live] <= 14))
    ):
        raise ValueError("Invalid fixation ID or length")
    live[:, 1:] &= fix[:, 1:] != fix[:, :-1]
    i, j = np.nonzero(live)
    time = live.cumsum(axis=1, dtype=int)[i, j]
    count = live.sum(axis=1)
    # Position zero and the three positions after the end are always padding.
    seq = np.zeros((len(count), count.max(initial=0) + 4), dtype=np.int8)
    seq[i, time] = fix[i, j]
    return seq, count, i, time


def statistics(values, fix, lengths, choice, horizon):
    """Return additive counts. Values and fixation IDs are 1-based, path indices 0-based."""
    n = len(choice)
    row = np.arange(n)
    if not (np.all((choice >= 0) & (choice < 8)) and np.all((values >= 1) & (values <= 6))):
        raise ValueError("Invalid reward or path")
    if not np.equal(values, np.floor(values)).all():
        raise ValueError("Node rewards must be integers")
    values = values.astype(np.int16, copy=False)
    seq, count, i, t = collapse(fix, lengths)
    node = seq[i, t]
    # First fixation step for each node and first completion step for each path.
    first = np.full((n, 15), horizon + 1, dtype=np.int32)
    np.minimum.at(first, (i, node), t)
    complete = first[:, PATHS].max(axis=-1)
    scores = values[:, PATHS - 1].sum(axis=-1)
    regret = scores.max(1) - scores[row, choice]
    out = {
        "optimal": np.array([(regret == 0).sum(), n]),
        "regret": np.array([regret.sum(), n, regret @ regret]),
        "hist": np.bincount(count, minlength=horizon + 1),
    }

    # Chosen middle branch only. A tie has no better leaf for metric 3.
    chosen = PATHS[choice, 2]
    other = PATHS[choice ^ 1, 2]
    seen = first[row, chosen] <= count
    seen_other = first[row, other] <= count
    exposure = seen.astype(int) + seen_other
    r, s = values[row, chosen - 1], values[row, other - 1]
    out["better_leaf"] = np.stack([np.bincount(exposure[mask], minlength=3) for mask in (r > s, r != s)])
    # Ties belong in metric 4. They still have a unique fixated leaf.
    viewed = np.where(seen, r, s)
    out["unseen_choice"] = np.stack(
        [np.bincount(viewed[mask], minlength=7)[1:] for mask in (~seen & seen_other, exposure == 1)]
    )

    # The first leaf anywhere, whether or not the animal ultimately chose its branch.
    first_leaf = first[:, 7:].min(1)
    eligible = first_leaf + 3 <= count
    ix = row[eligible]
    t0 = first_leaf[ix]
    sibling = 7 + ((seq[ix, t0] - 7) ^ 1)
    lag = first[ix, sibling] - t0
    out["sibling"] = np.array([(lag == 1).sum(), ((lag == 2) | (lag == 3)).sum(), len(ix)])

    # A transition exists only when the next recorded fixation is present.
    valid = (t < count[i]) & (node <= 6)
    source, idx = node[valid], i[valid]
    dest = seq[idx, t[valid] + 1]
    cell = (source > 2).astype(int) * 6 + values[idx, source - 1] - 1
    hit = GEOMETRY.descendants[source, dest]
    out["descent"] = np.stack(
        [np.bincount(cell[mask], minlength=12) for mask in (hit, np.ones(len(cell), dtype=bool))]
    )

    # A path first enters the risk-set statistic when its last unseen node is visited.
    # Several paths can be completed at the same time by a single fixation.
    best = np.zeros((n, seq.shape[1]), dtype=np.int16)
    rr, pp = np.nonzero(complete <= count[:, None])
    np.maximum.at(best, (rr, complete[rr, pp]), scores[rr, pp])
    np.maximum.accumulate(best, axis=1, out=best)
    cells = np.concatenate((np.zeros(n, dtype=int), t * 19 + best[i, t]))
    final = count * 19 + best[row, count]
    out["stop"] = np.stack(
        [np.bincount(x, minlength=(horizon + 1) * 19) for x in (final, cells)]
    ).reshape(2, horizon + 1, 19)
    assert out["stop"][0].sum() == n and out["stop"][1].sum() == n + count.sum()
    return out


def simulations(monkey, condition, dataset, trials):
    """Yield model ID, R × N × T sequences, R × N lengths and path choices."""
    ids = trials.trial_ids
    part = "no_mask" if condition == "No mask" else "mask"
    group = "no_mask" if part == "no_mask" else "c1" if condition == "1" else "low"
    for model, name in zip(GROUPS[0], ("path_entropy", "depth_weights", "node_weights")):
        folder = STANDARD / monkey / part / name
        saved = joblib.load(folder / "validation" / dataset / "metrics.joblib")
        np.testing.assert_array_equal(saved["trial_ids"], ids)
        np.testing.assert_array_equal(saved["trial_fixation_count"], trials.lengths)
        f = np.zeros((3, len(ids), 30), dtype=np.int16)
        length = np.zeros((3, len(ids)), dtype=int)
        y = np.zeros_like(length)
        for rep, seed in enumerate((1234, 1235, 1236)):
            frame = joblib.load(folder / "simulation" / dataset / f"stochastic_seed-{seed}.joblib")
            np.testing.assert_array_equal(frame.trial_uid, ids)
            np.testing.assert_array_equal(np.stack(frame.node_values), trials.node_values)
            paths = np.stack(frame.chosen_path).astype(int)
            y[rep] = paths[:, 2] - 7
            np.testing.assert_array_equal(PATHS[y[rep]], paths)
            for j, seq in enumerate(frame.fixation_seq):
                length[rep, j] = len(seq)
                f[rep, j, : len(seq)] = seq
        yield model, f, length, y

    for family, (root, update) in zip(GROUPS[1:], PAIRED_RUNS, strict=True):
        for model, suffix in zip(family, ("", "_depth", "_node"), strict=True):
            folder = EXP / root / (update + suffix) / monkey / group / "validation" / dataset
            with np.load(folder / "simulation.npz") as saved:
                np.testing.assert_array_equal(saved["trial_ids"], ids)
                if saved["truncated"].any():
                    raise ValueError("Truncated trials require explicit censoring")
                assert saved["lengths"].shape == (128, len(ids))
                assert saved["choice"].shape == saved["lengths"].shape
                assert saved["fixations"].shape[:2] == saved["lengths"].shape
                yield model, saved["fixations"], saved["lengths"], saved["choice"].astype(int)


def aggregate(values, fix, lengths, choice, horizon):
    """Pool numerator and denominator over repeats within a dataset, retaining each count PMF."""
    n = len(values)
    counts, hist = {}, []
    for start in range(0, len(fix), max(1, 12000 // n)):
        sl = slice(start, start + max(1, 12000 // n))
        reps = len(fix[sl])
        seqs = fix[sl].reshape(reps * n, fix.shape[-1])
        lens = lengths[sl].reshape(-1)
        stat = statistics(np.tile(values, (reps, 1)), seqs, lens, choice[sl].reshape(-1), horizon)
        for k, v in stat.items():
            counts[k] = counts.get(k, 0) + v
        live = np.arange(seqs.shape[1])[None, :] < lens[:, None]
        live[:, 1:] &= seqs[:, 1:] != seqs[:, :-1]
        for trial_counts in live.sum(1).reshape(reps, n):
            hist.append(np.bincount(trial_counts, minlength=horizon + 1))
    np.testing.assert_array_equal(counts["hist"], np.sum(hist, axis=0))
    return counts, np.array(hist) / n


def stop_standardization(tables):
    """Direct standardization within a subject and condition at identical fixation counts."""
    bands = [(0, 1), (3, 10), (10, 13), (13, 19)]
    # Model × [stops, at risk] × time × reward category.
    raw = np.stack([table["stop"] for table in tables])
    grouped = np.stack([raw[..., lo:hi].sum(-1) for lo, hi in bands], axis=-1)
    risk = grouped[:, 1]
    common = (risk > 0).all(axis=(0, 2))
    weight = risk[0].sum(axis=1) * common
    if weight.sum() == 0:
        raise ValueError("No common steps for a standardized comparison")
    weight = weight / weight.sum()
    rates = grouped[:, 0, common, :] / risk[:, common, :]
    return (rates * weight[None, common, None]).sum(axis=1), grouped, weight


def rows_for_dataset(monkey, condition, dataset, trials, observed_choice):
    horizon = max(30, int(trials.lengths.max()))
    n = len(trials.lengths)
    tables, reps, pmfs = {}, {}, {}
    tables[0] = statistics(trials.node_values, trials.fixations, trials.lengths, observed_choice, horizon)
    assert np.array_equal(tables[0]["hist"], np.bincount(trials.lengths, minlength=horizon + 1))
    pmfs[0] = tables[0]["hist"][None, :] / n
    reps[0] = 1
    for j, fix, lengths, choice in simulations(monkey.lower(), condition, dataset, trials):
        reps[j] = len(fix)
        tables[j], pmfs[j] = aggregate(trials.node_values, fix, lengths, choice, horizon)
    assert tuple(tables) == MODELS
    adjusted, grouped, weights = stop_standardization(list(tables.values()))
    print(monkey, condition, n, "trials, matched steps", np.flatnonzero(weights), flush=True)
    rows, steps, tv = [], [], []
    for idx, model in enumerate(MODELS):
        s = tables[model]
        meta = dict(
            monkey=monkey,
            condition=condition,
            dataset=dataset,
            model=model,
            layouts=n,
            repeats=reps[model],
        )

        def add(metric, level, num, den, estimate=None):
            if estimate is None:
                estimate = num / den if den else np.nan
            rows.append(
                dict(
                    **meta, metric=metric, level=level, numerator=num, denominator=den, estimate=estimate
                )
            )

        add("optimal", 0, *s["optimal"])
        add("regret", 0, *s["regret"][:2])
        for k, val in enumerate(s["hist"]):
            add("count", k, val, n * reps[model])
        tv.append(
            dict(
                **meta,
                mean_count=pmfs[model].mean(axis=0) @ np.arange(horizon + 1),
                pooled_tv=np.abs(pmfs[model].mean(0) - pmfs[0][0]).sum() / 2,
                mean_repeat_tv=np.abs(pmfs[model] - pmfs[0]).sum(axis=1).mean() / 2,
            )
        )
        for k, (num, den) in enumerate(s["better_leaf"].T):
            add("better_leaf", k, num, den)
        for k, (num, den) in enumerate(s["unseen_choice"].T, 1):
            add("unseen_choice", k, num, den)
        for k, name in enumerate(("immediate", "delayed")):
            add(name, 0, s["sibling"][k], s["sibling"][2])
        for k, (num, den) in enumerate(s["descent"].T):
            add("descend_root" if k < 6 else "descend_middle", 1 + k % 6, num, den)
        for b, band in enumerate(REWARDS):
            use = weights > 0
            # Counts describe support only. The rate uses the same time weights in every cell.
            den = grouped[idx, 1, use, b].sum()
            add("matched_stop", b, None, den, adjusted[idx, b])
            for t in range(horizon + 1):
                num, risk = grouped[idx, :, t, b]
                if risk:
                    steps.append(
                        dict(
                            **meta,
                            step=t,
                            reward_band=band,
                            stops=num,
                            at_risk=risk,
                            probability=num / risk,
                            weight=weights[t],
                        )
                    )
    return rows, steps, tv


def compute(output):
    from scripts.descriptive.bayesian_dynamic_decision.common import (
        default_config,
        load_dataset,
        path_targets,
    )

    rows, steps, tv = [], [], []
    for monkey, ref, masked in (("Xixi", "Xixi5", "Xixi_mask_bhv"), ("Yaya", "Yaya20", "Yaya_mask_mvb")):
        for condition in CONDITIONS:
            part = "no_mask" if condition == "No mask" else "mask"
            name = ref if part == "no_mask" else f"{masked}-c{condition}"
            dataset = name + "_dedup"
            src = STANDARD / monkey.lower() / part / "depth_weights" / "validation" / dataset
            ids = joblib.load(src / "metrics.joblib")["trial_ids"]
            data = load_dataset(dataset, default_config(), split={"validation": ids})
            trials = data["subsets"]["validation"]["trials"]
            np.testing.assert_array_equal(ids, trials.trial_ids)
            result = rows_for_dataset(monkey, condition, dataset, trials, path_targets(trials, GEOMETRY))
            for collection, values in zip((rows, steps, tv), result):
                collection.extend(values)
    out = output / "data"
    out.mkdir(exist_ok=True, parents=True)
    for name, data in (("metrics", rows), ("stop_by_step", steps), ("count_summary", tv)):
        pd.DataFrame(data).to_csv(out / (name + ".csv"), index=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    compute(args.output)
