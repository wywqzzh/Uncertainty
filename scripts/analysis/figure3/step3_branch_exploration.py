"""Figure 3f–i. Paired search statistics from all eligible trajectories."""

import joblib
import numpy as np
import pandas as pd

from scripts.analysis.shared.bootstrap import remaining_conditions
from scripts.analysis.shared.samples import all_inputs, simulation
from scripts.paper import CONDITIONS, PAPER_DATA
from scripts.paper import SUBJECTS as MONKEYS
from uncertainty.data.datasets import SUBJECTS, group_datasets
from uncertainty.experiments.jobs import jobs
from uncertainty.paths import FITS
from uncertainty.task import make_geometry

GEOM = make_geometry(1)
BINS = ("1–2", "3–4", "5–6")
RELATIVE = ("Lower", "Higher")
STEPS = tuple(range(2, 8))


def measures(gaze, lengths, rewards, paths):
    """Sum eligible events within each paired task."""
    np.testing.assert_array_equal(paths, GEOM.paths)
    n = len(rewards)
    valid = np.arange(gaze.shape[-1]) < lengths[..., None]
    if np.any(valid & ((gaze < 1) | (gaze > 14))):
        raise ValueError("Invalid fixation ID")
    cur, nxt = gaze[..., :-1], gaze[..., 1:]
    valid[..., 1:] &= cur != nxt
    a, b, t = np.nonzero(valid[..., 1:] & (cur <= 6))
    node, target = cur[a, b, t], nxt[a, b, t]
    reward_bin = (rewards[b, node - 1].astype(int) - 1) // 2
    # Each exit contributes once. A move from L1 to a grandchild counts as descent.
    moves = np.zeros((n, 6, len(BINS), 2), dtype=int)
    np.add.at(moves[..., 0], (b, node - 1, reward_bin), GEOM.descendants[node, target])
    np.add.at(moves[..., 1], (b, node - 1, reward_bin), 1)
    stats = {}

    a, b, t = np.nonzero(valid & (gaze > 2))
    visits = np.zeros((*lengths.shape, 7), dtype=int)
    for parent in range(1, 7):
        use = GEOM.descendants[parent, gaze[a, b, t]]
        np.add.at(visits[..., parent], (a[use], b[use]), 1)
    for level, pairs in ((1, ((1, 2),)), (2, ((3, 4), (5, 6)))):
        sl = slice(0, 2) if level == 1 else slice(2, 6)
        stats[f"grouped_l{level}"] = moves[:, sl]
        # Give each eligible sibling pair per trajectory one vote, excluding ties.
        relative = np.zeros((n, 2, 2))
        for x, y in pairs:
            total = visits[..., x] + visits[..., y]
            eligible = (total > 0).sum(0)
            for j, sibling in ((x, y), (y, x)):
                share = np.divide(
                    visits[..., j], total, out=np.zeros_like(total, dtype=float), where=total > 0
                )
                compare = rewards[:, j - 1] - rewards[:, sibling - 1]
                use = compare != 0
                relative[np.flatnonzero(use), (compare[use] > 0).astype(int)] += np.column_stack(
                    [share.sum(0), eligible]
                )[use]
        stats[f"relative_l{level}"] = relative

    count = visits[..., 1] + visits[..., 2]
    both = (visits[..., 1] > 0) & (visits[..., 2] > 0)
    stats["both_contrast"] = np.column_stack((both.sum(0), np.full(n, len(lengths))))[:, None]
    stats["both_length"] = np.stack(
        [np.column_stack([((count == k) & both).sum(0), (count == k).sum(0)]) for k in STEPS],
        axis=1,
    )
    return stats


def get_blocks(monkey):
    names = group_datasets(SUBJECTS[monkey.lower()])
    blocks = {}
    for job in jobs(15, monkey.lower()):
        fit = joblib.load(job.path(FITS))
        for name, part in all_inputs(fit).items():
            condition = CONDITIONS[names.index(name)]
            val, paths = part["subsets"]["all"], part["geometry"].paths
            tr = val["trials"]
            gaze, lengths, _ = simulation("belief_search", fit, name, tr, paths)
            if len(lengths) != 1:
                raise ValueError("Expected one closed-loop draw per task")
            real = measures(tr.fixations[None], tr.lengths[None], tr.node_values, paths)
            sim = measures(gaze, lengths, tr.node_values, paths)
            blocks[condition] = (val["sessions"], {k: np.stack([real[k], sim[k]], 1) for k in real})
    return blocks


def divide(num, den):
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0)


def matched_descent(moves):
    """Match the node × contrast mix across reward sizes, also for the model."""
    den = moves[..., 1]
    lo, hi = den[:, 0, :, 0], den[:, 0, :, 2]
    w = lo * hi / np.maximum(lo + hi, 1)
    w *= (den[..., [0, 2]] > 0).all(axis=(1, 3))
    rates = divide(moves[..., 0], den)
    weight = w[:, None, :, None] * np.isfinite(rates)
    return divide((np.nan_to_num(rates) * weight).sum(2), weight.sum(2)), den[0].sum(1)


def summarize(subject, condition, blocks, rng, repeats=10_000):
    sessions, ids = np.unique(np.concatenate([b[0] for b in blocks]), return_inverse=True)
    unit = "session" if len(sessions) > 1 else "trial"
    if unit == "trial":
        ids = np.arange(len(ids))
    units = ids.max() + 1
    weights = rng.multinomial(units, np.full(units, 1 / units), size=repeats)
    weights = np.vstack([np.ones(units), weights])

    def resample(field):
        parts = []
        start = 0
        for labels, stats in blocks:
            values = stats[field]
            cells = np.zeros((units, *values.shape[1:]))
            np.add.at(cells, ids[start : start + len(labels)], values)
            start += len(labels)
            parts.append(cells)
        # Keep separate node strata for f. Pool eligible pair/trial counts for g–i.
        cells = np.concatenate(parts, axis=2) if field.startswith("grouped") else sum(parts)
        return (weights @ cells.reshape(units, -1)).reshape(repeats + 1, *cells.shape[1:])

    def records(metric, groups, rates, sizes):
        for k, group in enumerate(groups):
            row = dict(
                subject=subject,
                condition=condition,
                metric=metric,
                group=group,
                unit=unit,
                units=units,
            )
            for j, source in enumerate(("monkey", "belief_search", "observed_minus_model")):
                if j < 2:
                    row[source + "_n"] = int(sizes[j, k])
                    samples = rates[:, j, k]
                else:
                    samples = rates[:, 0, k] - rates[:, 1, k]
                valid = samples[1:][np.isfinite(samples[1:])]
                row[source] = samples[0]
                row[source + "_low"], row[source + "_high"] = (
                    np.quantile(valid, [0.025, 0.975])
                    if len(valid) >= 0.95 * repeats
                    else (np.nan, np.nan)
                )
            yield row

    yield from records("grouped_l1", BINS, *matched_descent(resample("grouped_l1")))
    if condition != "Mask":
        yield from records("grouped_l2", BINS, *matched_descent(resample("grouped_l2")))
    metrics = {"relative_l1": RELATIVE}
    if condition != "Mask":
        metrics.update(
            relative_l2=RELATIVE, both_contrast=(condition,), both_length=tuple(map(str, STEPS))
        )
    for metric, labels in metrics.items():
        totals = resample(metric)
        yield from records(
            metric, labels, divide(totals[..., 0], totals[..., 1]), totals[0, ..., 1]
        )


def collect():
    rng = np.random.default_rng(1234)
    pooled_rng = np.random.default_rng(1234)
    rows = []
    for subject in MONKEYS:
        blocks = get_blocks(subject)
        for condition in CONDITIONS:
            if subject == "Xixi" and condition == CONDITIONS[1]:
                rng = remaining_conditions("branch")
            rows.extend(summarize(subject, condition, [blocks[condition]], rng))
        rows.extend(summarize(subject, "Mask", [blocks[c] for c in CONDITIONS[1:]], pooled_rng))
    return pd.DataFrame(rows).assign(split="all")


def main():
    from .supp.branch_coverage import save_details

    folder = PAPER_DATA / "figure3"
    folder.mkdir(parents=True, exist_ok=True)
    branches = collect()
    for name, metric in (("f_descend", "grouped_l1"), ("g_gaze_share", "relative_l1")):
        sub = branches[(branches.metric == metric) & branches.condition.isin(["No mask", "Mask"])]
        sub.to_csv(folder / f"{name}.csv", index=False)
    save_details(branches, folder / "supp")


if __name__ == "__main__":
    main()
