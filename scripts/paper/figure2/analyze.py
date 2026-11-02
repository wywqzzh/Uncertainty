#!/usr/bin/env python
"""Figure 2: full exploration sequences and TRAIN-only sequential controls."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np
import pandas as pd
from scripts.paper.figures2_6.common import (
    DATA,
    SOURCES,
    GEOMETRY,
    DEPTH,
    PARENT,
    contexts,
    tags,
    ratio,
    standardized,
    interval,
)

OUT = DATA / "figure2/process"
# Roots are separate regions, not assigned to either of their child branches.
REGION = np.array([-1, 0, 1, 2, 3, 4, 5, 2, 2, 3, 3, 4, 4, 5, 5])
MOTIFS = ("connected_descent", "leaf_comparison", "branch_return")
SEED = 1234


def bouts(sequence):
    """Maximal contiguous regions; the final bout is right-censored by trial end."""
    s = np.asarray(sequence, int)
    if not len(s):
        return []
    r = REGION[s]
    starts = np.r_[0, np.flatnonzero(r[1:] != r[:-1]) + 1]
    ends = np.r_[starts[1:], len(s)]
    return [(int(r[a]), int(a), int(b - a), bool(b == len(s))) for a, b in zip(starts, ends)]


def motif_presence(sequence):
    s = np.asarray(sequence, int)
    descent = comparison = False
    if len(s) >= 3:
        a, b, c = s[:-2], s[1:-1], s[2:]
        descent = np.any((DEPTH[a] == 1) & (PARENT[b] == a) & (PARENT[c] == b))
        comparison = np.any((DEPTH[a] == 2) & (PARENT[b] == a) & (PARENT[c] == a) & (b != c))
    r = np.array([b[0] for b in bouts(s)], int)
    returning = len(r) >= 3 and np.any((r[:-2] >= 2) & (r[1:-1] >= 2) & (r[2:] == r[:-2]))
    return np.array([descent, comparison, returning], float)


def sequence_tables(frame):
    trial_rows, events, bout_rows, visit_rows = [], [], [], []
    for row in frame.itertuples(index=False):
        seq = np.asarray(row.fixation_seq, int)
        values = np.asarray(row.node_values)
        base = dict(trial_uid=row.trial_uid, session_id=str(row.session_id))
        bs = bouts(seq)
        branch_bs = [b for b in bs if b[0] >= 2]
        trial_rows.append(
            dict(
                **base,
                length=len(seq),
                entry_root=int(len(seq) > 0 and DEPTH[seq[0]] == 1),
                **dict(zip(MOTIFS, motif_presence(seq))),
                revisit_count=len(seq) - len(set(seq)),
                branch_bouts=len(branch_bs),
                branch_visits=sum(b[2] for b in branch_bs),
            )
        )
        for region, start, length, terminal in branch_bs:
            bout_rows.append(
                dict(**base, region=region, start=start + 1, length=length, terminal=terminal)
            )
        seen = set()
        for step, node in enumerate(seq, 1):
            revisit = node in seen
            seen.add(int(node))
            coverage = sum(REGION[n] == REGION[node] for n in seen)
            visit_rows.append(
                dict(
                    **base,
                    step=step,
                    node=node,
                    region=REGION[node],
                    depth=DEPTH[node],
                    revisit=int(revisit),
                )
            )
            if step == len(seq):
                continue
            target = seq[step]
            same_side = GEOMETRY.side[target] == GEOMETRY.side[node]
            within = REGION[target] == REGION[node]
            events.append(
                dict(
                    **base,
                    step=step,
                    node=node,
                    depth=DEPTH[node],
                    revisit=int(revisit),
                    reward_group=int((values[node - 1] - 1) // 2),
                    coverage=coverage,
                    within=int(within),
                    same_side_other=int(same_side and not within),
                    cross_side=int(not same_side),
                    next_revisit=int(target in seen),
                    descend=int(PARENT[target] == node),
                )
            )
    return tuple(pd.DataFrame(x) for x in (trial_rows, events, bout_rows, visit_rows))


def observed_transitions(visits):
    """Empirical all-trial transitions; terminal visits have no outgoing event."""
    ordered = visits.sort_values(["trial_uid", "step"])
    target = ordered.groupby("trial_uid", sort=False).node.shift(-1)
    edges = ordered.loc[target.notna(), ["trial_uid", "node"]]
    counts = np.zeros((14, 14), dtype=int)
    np.add.at(counts, (edges.node.to_numpy(int) - 1, target.dropna().to_numpy(int) - 1), 1)
    totals = counts.sum(axis=1)
    probability = np.divide(
        counts, totals[:, None], out=np.full((14, 14), np.nan), where=totals[:, None] > 0
    )
    source_trials = edges.groupby("node").trial_uid.nunique().reindex(range(1, 15), fill_value=0)
    return pd.DataFrame(
        dict(
            source=np.repeat(np.arange(1, 15), 14),
            target=np.tile(np.arange(1, 15), 14),
            count=counts.ravel(),
            source_count=np.repeat(totals, 14),
            source_trials=np.repeat(source_trials.to_numpy(), 14),
            probability=probability.ravel(),
        )
    )


def refresh_observed_transitions():
    """Update panel a directly from the saved full-trial visit table."""
    visits = pd.read_csv(OUT / "visits.csv", low_memory=False)
    rows = []
    for (monkey, condition, dataset), part in visits.groupby(
        ["monkey", "condition", "dataset"], sort=False
    ):
        rows.append(
            observed_transitions(part).assign(monkey=monkey, condition=condition, dataset=dataset)
        )
    result = pd.concat(rows, ignore_index=True)
    result.to_csv(OUT / "observed_transitions.csv", index=False)
    print(
        f"Observed transitions: {int(result['count'].sum()):,} events across {len(rows)} datasets",
        flush=True,
    )


def transition_models(train):
    """Off-diagonal Jeffreys smoothing; no center and no dedup self-transition."""
    counts = np.full((14, 14), 0.5)
    np.fill_diagonal(counts, 0)
    second = np.zeros((14, 14, 14))
    for sequence in train.fixation_seq:
        s = np.asarray(sequence, int) - 1
        if len(s) >= 2:
            np.add.at(counts, (s[:-1], s[1:]), 1)
        if len(s) >= 3:
            np.add.at(second, (s[:-2], s[1:-1], s[2:]), 1)
    return counts / counts.sum(-1, keepdims=True), second


def second_order(first, counts, strength):
    if np.isinf(strength):
        return np.broadcast_to(first, counts.shape).copy()
    return (counts + strength * first[None]) / (counts.sum(-1, keepdims=True) + strength)


def sequence_nll(frame, first, second):
    output = []
    for row in frame.itertuples(index=False):
        s = np.asarray(row.fixation_seq, int) - 1
        if len(s) < 3:
            continue
        p1 = first[s[1:-1], s[2:]]
        p2 = second[s[:-2], s[1:-1], s[2:]]
        output.append(
            dict(
                trial_uid=row.trial_uid,
                session_id=str(row.session_id),
                events=len(s) - 2,
                nll_first=-np.log(p1).sum(),
                nll_second=-np.log(p2).sum(),
            )
        )
    return pd.DataFrame(output)


def markov_sequences(first, initial, length, repeats, rng):
    """Statistical sequences conditioned on actual first node and length."""
    result = np.empty((repeats, length), int)
    if not length:
        return result
    result[:, 0] = initial
    cdf = np.cumsum(first, axis=-1)
    cdf[:, -1] = 1
    for t in range(1, length):
        result[:, t] = (rng.random(repeats)[:, None] >= cdf[result[:, t - 1] - 1]).sum(-1) + 1
    return result


def control_analysis(context, repeats, draws):
    frame, split = context["frame"], context["split"]
    train = frame.loc[frame.trial_uid.isin(split["train"])]
    valid = frame.loc[frame.trial_uid.isin(split["validation"])]
    test = frame.loc[frame.trial_uid.isin(split["test"])]
    first, counts = transition_models(train)
    validation = []
    for strength in (5.0, 20.0, 100.0, np.inf):
        p2 = second_order(first, counts, strength)
        score = sequence_nll(valid, first, p2)
        validation.append(
            dict(strength=strength, nll_event=score.nll_second.sum() / score.events.sum())
        )
    # Simpler (stronger shrinkage) wins an exact tie. TEST never selects strength.
    selected = min(validation, key=lambda r: (r["nll_event"], -r["strength"]))["strength"]
    score = sequence_nll(test, first, second_order(first, counts, selected))
    score["gain"] = score.nll_first - score.nll_second
    stats, _ = ratio(score, score.gain, score.events, draws=draws)
    scoring = dict(
        **stats,
        strength=selected,
        nll_first=score.nll_first.sum() / score.events.sum(),
        nll_second=score.nll_second.sum() / score.events.sum(),
    )
    rng = np.random.default_rng(SEED)
    raw, distributions = [], []
    for row in test.itertuples(index=False):
        s = np.asarray(row.fixation_seq, int)
        null = markov_sequences(first, s[0] if len(s) else 0, len(s), repeats, rng)
        flags = np.array([motif_presence(x) for x in null])
        item = dict(trial_uid=row.trial_uid, session_id=str(row.session_id), length=len(s))
        for i, name in enumerate(MOTIFS):
            item[name] = motif_presence(s)[i]
            item[name + "_null"] = flags[:, i].mean()
            item[name + "_mcse"] = flags[:, i].std(ddof=1) / np.sqrt(repeats)
        raw.append(item)
        real_b = [b[2] for b in bouts(s) if b[0] >= 2]
        null_b = [b[2] for x in null for b in bouts(x) if b[0] >= 2]
        for length in range(1, 7):
            distributions.append(
                dict(
                    trial_uid=row.trial_uid,
                    session_id=str(row.session_id),
                    x=length,
                    real=sum(min(b, 6) == length for b in real_b),
                    real_total=len(real_b),
                    null=sum(min(b, 6) == length for b in null_b) / repeats,
                    null_total=len(null_b) / repeats,
                )
            )
    raw = pd.DataFrame(raw)
    eligible = raw.loc[raw.length >= 3]
    estimates = []
    for name in MOTIFS:
        stats, _ = ratio(eligible, eligible[name] - eligible[name + "_null"], draws=draws)
        real, _ = ratio(eligible, eligible[name], draws=draws)
        null, _ = ratio(eligible, eligible[name + "_null"], draws=draws)
        estimates.append(
            dict(
                metric=name,
                **stats,
                observed=real["mean"],
                control=null["mean"],
                observed_lower=real["lower"],
                observed_upper=real["upper"],
                control_lower=null["lower"],
                control_upper=null["upper"],
                null_mcse=np.sqrt(np.square(eligible[name + "_mcse"]).sum()) / len(eligible),
            )
        )
    dist = pd.DataFrame(distributions)
    distribution = []
    for length, part in dist.groupby("x"):
        for source in ("real", "null"):
            stats, _ = ratio(part, part[source], part[source + "_total"], draws=draws)
            distribution.append(dict(x=length, source=source, **stats))
    return estimates, distribution, scoring, validation, raw, score, first


def describe(trials, draws):
    metrics = []
    definitions = [
        ("root_entry", trials.length > 0, "entry_root", None),
        *[(m, trials.length >= 3, m, None) for m in MOTIFS],
        ("revisit", trials.length > 0, "revisit_count", "length"),
        ("mean_bout", trials.branch_bouts > 0, "branch_visits", "branch_bouts"),
    ]
    for metric, mask, numerator, denominator in definitions:
        part = trials.loc[mask]
        stats, _ = ratio(
            part, part[numerator], None if denominator is None else part[denominator], draws=draws
        )
        metrics.append(dict(metric=metric, **stats))
    return metrics


def turn_analysis(events, draws):
    result = []
    for monkey, rows in events.groupby("monkey"):
        # Match exact step/node, condition, repeat status and current reward.
        branch = rows.loc[rows.depth >= 2]
        for outcome in ("within", "same_side_other", "cross_side"):
            estimates, _ = standardized(
                branch,
                outcome,
                "coverage",
                [1, 2, 3],
                ["condition", "step", "node", "revisit", "reward_group"],
                draws=draws,
            )
            result += [
                dict(monkey=monkey, analysis="coverage", metric=outcome, depth=0, **s)
                for s in estimates
            ]
        # Source-depth-specific reward associations, controlling branch coverage.
        for depth in (1, 2, 3):
            part = rows.loc[rows.depth == depth]
            outcome = "descend" if depth == 1 else "within"
            strata = ["condition", "step", "node", "revisit", "coverage"]
            estimates, boot = standardized(
                part, outcome, "reward_group", [0, 1, 2], strata, draws=draws
            )
            if estimates:
                low, high = interval(boot[:, 2] - boot[:, 0])
                support = part.groupby(strata).reward_group.nunique().eq(3).rename("supported")
                kept = part.join(support, on=strata).loc[lambda r: r.supported]
                result.append(
                    dict(
                        monkey=monkey,
                        analysis="reward",
                        metric=outcome,
                        depth=depth,
                        x=depth,
                        mean=estimates[2]["mean"] - estimates[0]["mean"],
                        lower=low,
                        upper=high,
                        n=kept.trial_uid.nunique(),
                        n_low=estimates[0]["n"],
                        n_high=estimates[2]["n"],
                        real_coverage=estimates[0]["real_coverage"],
                        strata=estimates[0]["strata"],
                        bootstrap_valid=int(np.isfinite(boot[:, 2] - boot[:, 0]).sum()),
                    )
                )
    return pd.DataFrame(result)


def run(repeats=128, draws=1000):
    OUT.mkdir(parents=True, exist_ok=True)
    outputs = {
        name: []
        for name in (
            "description",
            "motifs",
            "bouts",
            "scores",
            "validation",
            "control_trials",
            "score_trials",
            "trials",
            "visits",
            "branch_bouts",
            "events",
            "counts",
            "transitions",
            "observed_transitions",
        )
    }
    examples, rasters = {}, []
    for context in contexts():
        meta = tags(context)
        frame = context["frame"]
        print("analyze", context["dataset"], flush=True)
        trials, events, bs, visits = sequence_tables(frame)
        for name, table in [
            ("trials", trials),
            ("events", events),
            ("branch_bouts", bs),
            ("visits", visits),
        ]:
            outputs[name].append(table.assign(**meta))
        outputs["observed_transitions"].append(observed_transitions(visits).assign(**meta))
        estimates, dist, score, validation, raw, score_trials, first = control_analysis(
            context, repeats, draws
        )
        for name, table in [
            ("description", describe(trials, draws)),
            ("motifs", estimates),
            ("bouts", dist),
            ("scores", [score]),
            ("validation", validation),
            ("control_trials", raw),
            ("score_trials", score_trials),
        ]:
            outputs[name].append(pd.DataFrame(table).assign(**meta))
        outputs["transitions"].append(
            pd.DataFrame(
                [
                    dict(source=i + 1, target=j + 1, probability=first[i, j])
                    for i in range(14)
                    for j in range(14)
                ]
            ).assign(**meta)
        )
        outputs["counts"].append(
            pd.DataFrame(
                [
                    dict(
                        **meta,
                        trials=len(frame),
                        visits=int(trials.length.sum()),
                        zero=int(trials.length.eq(0).sum()),
                        test=len(context["split"]["test"]),
                        null_repeats=repeats,
                    )
                ]
            )
        )
        rng = np.random.default_rng(SEED)
        sampled = frame.iloc[rng.choice(len(frame), min(50, len(frame)), replace=False)].copy()
        sampled = sampled.assign(length=sampled.fixation_seq.map(len)).sort_values(
            ["length", "trial_uid"]
        )
        for row in sampled.itertuples(index=False):
            rasters.append(dict(**meta, trial_uid=row.trial_uid, sequence=list(row.fixation_seq)))
        if context["condition"] == "c1":
            lengths = frame.fixation_seq.map(len).to_numpy()
            distance = abs(lengths - np.median(lengths))
            index = np.random.default_rng(SEED).choice(np.flatnonzero(distance == distance.min()))
            row = frame.iloc[index]
            examples[context["monkey"]] = dict(
                **meta,
                trial_uid=int(row.trial_uid),
                sequence=list(row.fixation_seq),
                node_values=list(row.node_values),
            )
    merged = {k: pd.concat(v, ignore_index=True) for k, v in outputs.items()}
    events = merged["events"].copy()
    events["trial_uid"] = events.dataset + ":" + events.trial_uid.astype(str)
    merged["turns"] = turn_analysis(events, draws)
    for name, table in merged.items():
        table.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / "examples.json").write_text(json.dumps(examples, indent=2) + "\n")
    (OUT / "rasters.json").write_text(json.dumps(rasters, indent=2) + "\n")
    (OUT / "provenance.json").write_text(
        json.dumps(
            dict(
                sources=SOURCES,
                seed=SEED,
                bootstrap_draws=draws,
                control_repeats=repeats,
                control="TRAIN first-order transitions; actual initial node and T; no self transitions",
                motifs="Prespecified connected descent, leaf comparison, branch return; overlapping presence per T>=3 trial",
                second_order="Shrinkage chosen on VALIDATION; target 3 onward scored on existing TEST",
                scope="Real behavior only. No original model, checkpoint or simulation modified.",
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        merged["scores"][["monkey", "condition", "mean", "lower", "upper", "strength"]].to_string(
            index=False
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-repeats", type=int, default=128)
    parser.add_argument("--bootstrap-draws", type=int, default=1000)
    parser.add_argument(
        "--transitions-only",
        action="store_true",
        help="Rebuild panel a from the saved full-trial visit table.",
    )
    args = parser.parse_args()
    if args.transitions_only:
        refresh_observed_transitions()
    else:
        run(args.control_repeats, args.bootstrap_draws)
