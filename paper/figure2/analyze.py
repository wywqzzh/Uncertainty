#!/usr/bin/env python
"""Fit TRAIN-only fixation transitions and check held-out exploration behavior."""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import joblib
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from statsmodels.stats.multitest import multipletests

from paper.figures2_6.common import (
    DATA,
    DEPTH,
    GEOMETRY,
    PARENT,
    SOURCES,
    contexts,
    interval,
    ratio,
    standardized,
    tags,
)
from uncertainty.models.transition import TransitionModel
from uncertainty.paths import ROOT

OUT = DATA / "figure2/transition"
SCHEMA = "first-order-fixation-transition-v1"
SIDE = GEOMETRY.side.astype(int)
LOCAL = np.array([-1, 0, 1, 2, 3, 4, 5, 2, 2, 3, 3, 4, 4, 5, 5])
MOTIFS = (
    "descent",
    "sibling_comparison",
    "backtrack_alternative",
    "local_switch_descent",
    "cross_side_descent",
    "side_return",
)
SEED = 1234


def motif_presence(sequence):
    """Six prespecified, overlapping motifs; one binary flag per sequence."""
    s = np.asarray(sequence, dtype=int)
    if s.ndim == 1:
        return motif_presence(s[None])[0]
    result = np.zeros((len(s), len(MOTIFS)), dtype=float)
    if s.shape[1] < 3:
        return result
    a, b, c = s[:, :-2], s[:, 1:-1], s[:, 2:]
    result[:, 0] = ((PARENT[b] == a) & (PARENT[c] == b)).any(axis=1)
    result[:, 1] = ((PARENT[b] == a) & (PARENT[c] == a) & (b != c)).any(axis=1)
    result[:, 2] = ((PARENT[a] == b) & (PARENT[c] == b) & (a != c)).any(axis=1)
    result[:, 3] = (
        (LOCAL[a] >= 2) & (DEPTH[b] == 2) & (LOCAL[a] != LOCAL[b]) & (SIDE[a] == SIDE[b]) & (PARENT[c] == b)
    ).any(axis=1)
    result[:, 4] = ((SIDE[a] != SIDE[b]) & (PARENT[c] == b)).any(axis=1)
    # After compressing same-side bouts, two switches imply left-right-left or its reverse.
    result[:, 5] = (SIDE[s[:, 1:]] != SIDE[s[:, :-1]]).sum(axis=1) >= 2
    return result


def side_bouts(sequence):
    s = np.asarray(sequence, dtype=int)
    if not len(s):
        return np.array([], dtype=int), np.array([], dtype=bool)
    starts = np.r_[0, np.flatnonzero(SIDE[s[1:]] != SIDE[s[:-1]]) + 1]
    lengths = np.diff(np.r_[starts, len(s)])
    terminal = np.zeros(len(starts), dtype=bool)
    terminal[-1] = True
    return lengths, terminal


def history_statistics(sequence, simulated, values, model):
    """Generated-history statistics and exact predictions on the SAME real states."""
    sequence = np.asarray(sequence, dtype=int)
    repeats, length = simulated.shape
    real_seen = np.zeros(15, dtype=bool)
    model_seen = np.zeros((repeats, 15), dtype=bool)
    trajectories, states = [], []
    for t, current in enumerate(sequence):
        revisit = bool(real_seen[current])
        real_seen[current] = True
        model_seen[np.arange(repeats), simulated[:, t]] = True
        point = dict(
            step=t + 1,
            unique_real=int(real_seen.sum()),
            unique_model=model_seen.sum(axis=1).mean(),
            unique_mcse=model_seen.sum(axis=1).std(ddof=1) / np.sqrt(repeats),
        )
        if t + 1 < length:
            target = sequence[t + 1]
            model_new = ~model_seen[np.arange(repeats), simulated[:, t + 1]]
            point.update(
                new_real=int(not real_seen[target]),
                new_model=model_new.mean(),
                new_mcse=model_new.std(ddof=1) / np.sqrt(repeats),
            )
            p = model.predict(current)
            side_mask = SIDE[1:] == SIDE[current]
            states.append(
                dict(
                    step=t + 1,
                    node=int(current),
                    depth=int(DEPTH[current]),
                    revisit=int(revisit),
                    reward=int(values[current - 1]),
                    reward_group=int((values[current - 1] - 1) // 2),
                    side_coverage=int(real_seen[1:][side_mask].sum()),
                    new=int(not real_seen[target]),
                    p_new=float(p[~real_seen[1:]].sum()),
                    down=int(PARENT[target] == current),
                    p_down=float(p[PARENT[1:] == current].sum()),
                    cross=int(SIDE[target] != SIDE[current]),
                    p_cross=float(p[~side_mask].sum()),
                )
            )
        trajectories.append(point)
    return trajectories, states


def frequency_predictor(train):
    counts = np.full(14, 0.5)
    for s in train.fixation_seq:
        np.add.at(counts, np.asarray(s, dtype=int)[1:] - 1, 1)
    probabilities = np.tile(counts, (14, 1))
    np.fill_diagonal(probabilities, 0)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def prediction_rows(frame, model, frequency):
    output = []
    for row in frame.itertuples(index=False):
        s = np.asarray(row.fixation_seq, dtype=int) - 1
        if len(s) < 2:
            continue
        p = model.probabilities[s[:-1]]
        f = frequency[s[:-1]]
        output.append(
            dict(
                trial_uid=row.trial_uid,
                session_id=str(row.session_id),
                events=len(s) - 1,
                nll=-np.log(p[np.arange(len(s) - 1), s[1:]]).sum(),
                frequency_nll=-np.log(f[np.arange(len(s) - 1), s[1:]]).sum(),
                hits=(p.argmax(axis=1) == s[1:]).sum(),
                frequency_hits=(f.argmax(axis=1) == s[1:]).sum(),
            )
        )
    return pd.DataFrame(output)


def pair_summary(rows, real, model, denominator=None, draws=1000):
    """Identical task/session resamples for observed, model and their difference."""
    denominator = None if denominator is None else rows[denominator]
    result = []
    for source, values in [
        ("real", rows[real]),
        ("model", rows[model]),
        ("difference", rows[real] - rows[model]),
    ]:
        stats, _ = ratio(rows, values, denominator, draws=draws)
        stats.update(events=len(rows), n=rows.trial_uid.nunique())
        result.append(dict(source=source, **stats, tasks=rows.trial_uid.nunique()))
    return result


def trial_t_result(mean, se, count):
    """Two-sided t inference and an unadjusted 95% interval, using trial df."""
    if se > 0:
        statistic = mean / se
        p = 2 * student_t.sf(abs(statistic), df=count - 1)
    else:
        # A constant residual has no estimable sampling variance.
        statistic, p = (0.0, 1.0) if mean == 0 else (np.nan, np.nan)
    half_width = student_t.ppf(0.975, df=count - 1) * se
    return dict(
        mean=mean,
        se=se,
        lower=mean - half_width,
        upper=mean + half_width,
        statistic=statistic,
        df=count - 1,
        p_value=p,
        n=count,
        unit="trial",
    )


def paired_residual_test(rows):
    """One-sample two-sided t test on paired trial differences; sessions are ignored."""
    difference = (rows.real - rows.model).to_numpy(float)
    count = len(difference)
    sd = difference.std(ddof=1)
    return dict(
        **trial_t_result(difference.mean(), sd / np.sqrt(count), count),
        sd=sd,
        mcse=np.sqrt(np.square(rows.mcse).sum()) / count,
    )


def cross_side_test(rows):
    """Keep the state-weighted mean; cluster all states from the same trial."""
    trials = (
        rows.assign(difference=rows.cross - rows.p_cross)
        .groupby("trial_uid")
        .agg(total=("difference", "sum"), events=("difference", "size"))
    )
    count = len(trials)
    events = trials.events.sum()
    mean = trials.total.sum() / events
    scores = trials.total - trials.events * mean
    se = np.sqrt(count / (count - 1) * np.square(scores).sum()) / events
    return dict(**trial_t_result(mean, se, count), events=events, weighting="state")


def adjust_tests(rows):
    """One Holm family across every displayed comparison."""
    rows = rows.copy()
    finite = rows.p_value.notna()
    adjusted = multipletests(rows.p_value.fillna(1).to_numpy(), method="holm")[1]
    rows["p_holm"] = np.where(finite, adjusted, np.nan)
    rows["significant"] = rows.p_holm.lt(0.05)
    rows["family_size"] = len(rows)
    return rows


def run_motif_tests():
    """Test saved paired task residuals; do not refit or regenerate sequences."""
    counts = pd.read_csv(OUT / "counts.csv")
    records, sources = [], {}
    for meta in counts[["monkey", "condition", "dataset"]].to_dict("records"):
        path = OUT / meta["dataset"] / "motif_trials.csv"
        sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        trials = pd.read_csv(path).loc[lambda r: r.length.ge(3)]
        for metric in MOTIFS:
            part = trials.loc[trials.metric.eq(metric)]
            records.append(dict(**meta, metric=metric, **paired_residual_test(part)))
    tests = adjust_tests(pd.DataFrame(records))
    tests.to_csv(OUT / "motif_tests.csv", index=False)
    for dataset, part in tests.groupby("dataset", sort=False):
        part.to_csv(OUT / dataset / "motif_tests.csv", index=False)
    (OUT / "motif_inference.json").write_text(
        json.dumps(
            dict(
                null="mean(real motif presence - within-task model mean) = 0",
                test="one-sample two-sided t test of trial differences; df=N-1",
                unit="trial; session labels are not used",
                multiplicity="Holm across all displayed monkey x condition x motif cells",
                family_size=len(tests),
                significant=int(tests.significant.sum()),
                intervals="motifs: mean +/- t(0.975,N-1) * SD(d_i)/sqrt(N); unadjusted 95% CI",
                scope="exploratory, conditional on fixed TRAIN Q; no TRAIN parameter uncertainty",
                simulation="128 repeats averaged within each task; no repeat pseudoreplication",
                assumption="trials treated as independent; no session correlation adjustment",
                sources=sources,
                references=[
                    "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_1samp.html",
                    "https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html",
                ],
            ),
            indent=2,
        )
        + "\n"
    )
    print(f"Motif tests complete: {tests.significant.sum()}/{len(tests)} Holm p<0.05.")
    return tests


def run_search_tests():
    """Infer search-progression differences from saved histories, with no new simulation."""
    counts = pd.read_csv(OUT / "counts.csv")
    records, sources = [], {}
    for meta in counts[["monkey", "condition", "dataset"]].to_dict("records"):
        for name in ("trajectory_trials", "states"):
            path = OUT / meta["dataset"] / f"{name}.csv"
            sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
            rows = pd.read_csv(path)
            if name == "trajectory_trials":
                for step, part in rows.loc[rows.step.le(15)].groupby("step"):
                    if part.trial_uid.nunique() < 20:
                        continue
                    result = paired_residual_test(
                        part.rename(
                            columns={
                                "unique_real": "real",
                                "unique_model": "model",
                                "unique_mcse": "mcse",
                            }
                        )
                    )
                    records.append(dict(**meta, metric="unique", x=step, weighting="trial", **result))
            else:
                for coverage, part in rows.groupby("side_coverage"):
                    if part.trial_uid.nunique() < 20:
                        continue
                    records.append(
                        dict(**meta, metric="cross_coverage", x=coverage, **cross_side_test(part))
                    )
    tests = adjust_tests(pd.DataFrame(records))
    tests.to_csv(OUT / "search_tests.csv", index=False)
    for dataset, part in tests.groupby("dataset", sort=False):
        part.to_csv(OUT / dataset / "search_tests.csv", index=False)
    (OUT / "search_inference.json").write_text(
        json.dumps(
            dict(
                coverage="one-sample two-sided t test on trial differences; SE=SD/sqrt(N)",
                switching="state-weighted ratio; CR1 variance clustered by trial; df=N-1",
                unit="trial; no session adjustment; repeated states are not independent trials",
                support="at least 20 distinct tasks per point; coverage shown only at steps 1-15",
                multiplicity="one Holm family for all displayed search-progression points, including fixed zeros",
                family_size=len(tests),
                significant=int(tests.significant.sum()),
                intervals="pointwise 95% t intervals from the same trial SE, unadjusted",
                scope="exploratory; fixed TRAIN Q; no TRAIN parameter uncertainty",
                sources=sources,
            ),
            indent=2,
        )
        + "\n"
    )
    print(f"Search tests complete: {tests.significant.sum()}/{len(tests)} Holm p<0.05.")
    return tests


def reward_residual_tests(rows):
    """Six common-support reward means and trial-level delta-method uncertainty."""
    strata = ["step", "node", "revisit", "side_coverage"]
    codes, names = pd.factorize(pd.MultiIndex.from_frame(rows[strata]), sort=True)
    groups = rows.reward.to_numpy(int) - 1
    counts = np.zeros((len(names), 6))
    np.add.at(counts, (codes, groups), 1)
    supported = (counts > 0).all(axis=1)
    if not supported.any():
        return pd.DataFrame(), np.empty((0, 6))
    selected = supported[codes]
    part = rows.loc[selected]
    codes, groups = codes[selected], groups[selected]
    counts[~supported] = 0
    weights = counts.sum(axis=1) / len(part)
    real = np.zeros_like(counts)
    model = np.zeros_like(counts)
    np.add.at(real, (codes, groups), part.outcome)
    np.add.at(model, (codes, groups), part.prediction)
    real = np.divide(real, counts, out=np.zeros_like(real), where=counts > 0)
    model = np.divide(model, counts, out=np.zeros_like(model), where=counts > 0)
    means = real - model
    point = weights @ means
    trial_codes, trial_names = pd.factorize(part.trial_uid, sort=True)
    count = len(trial_names)
    # Derivative of the target-stratum weights, shared by all reward groups.
    influence = np.zeros((count, 6))
    np.add.at(influence, trial_codes, (means[codes] - point) / len(part))
    # Derivative of each reward-by-stratum mean; repeated states stay in their trial.
    difference = (part.outcome - part.prediction).to_numpy()
    scores = weights[codes] / counts[codes, groups] * (difference - means[codes, groups])
    np.add.at(influence, (trial_codes, groups), scores)
    se = np.sqrt(count / (count - 1) * np.square(influence).sum(axis=0))
    output = []
    for group in range(6):
        actual = part.loc[part.reward.eq(group + 1)]
        result = trial_t_result(point[group], se[group], count)
        result.update(
            x=group + 1,
            n=actual.trial_uid.nunique(),
            n_inference=count,
            events=len(actual),
            real_mean=weights @ real[:, group],
            model_mean=weights @ model[:, group],
            strata=int(supported.sum()),
            real_coverage=len(part) / len(rows),
        )
        output.append(result)
    return pd.DataFrame(output), influence


def reward_absolute_curves(rows):
    """Separate source probabilities on the existing six-reward common support."""
    strata = ["step", "node", "revisit", "side_coverage"]
    codes, names = pd.factorize(pd.MultiIndex.from_frame(rows[strata]), sort=True)
    groups = rows.reward.to_numpy(int) - 1
    counts = np.zeros((len(names), 6))
    np.add.at(counts, (codes, groups), 1)
    support = (counts > 0).all(axis=1)
    if not support.any():
        return pd.DataFrame(), {}
    keep = support[codes]
    part = rows.loc[keep]
    codes, groups = codes[keep], groups[keep]
    counts[~support] = 0
    weights = counts.sum(axis=1) / len(part)
    trial_codes, trial_names = pd.factorize(part.trial_uid, sort=True)
    count = len(trial_names)
    output, influences = [], {}
    for source, column in (("real", "outcome"), ("model", "prediction")):
        means = np.zeros_like(counts)
        np.add.at(means, (codes, groups), part[column])
        means = np.divide(means, counts, out=np.zeros_like(means), where=counts > 0)
        point = weights @ means
        influence = np.zeros((count, 6))
        np.add.at(influence, trial_codes, (means[codes] - point) / len(part))
        scores = weights[codes] / counts[codes, groups] * (part[column].to_numpy() - means[codes, groups])
        np.add.at(influence, (trial_codes, groups), scores)
        influences[source] = influence
        se = np.sqrt(count / (count - 1) * np.square(influence).sum(axis=0))
        half_width = student_t.ppf(0.975, count - 1) * se
        for group in range(6):
            actual = part.loc[part.reward.eq(group + 1)]
            output.append(
                dict(
                    source=source,
                    x=group + 1,
                    mean=point[group],
                    se=se[group],
                    lower=point[group] - half_width[group],
                    upper=point[group] + half_width[group],
                    n=actual.trial_uid.nunique(),
                    n_inference=count,
                    df=count - 1,
                    events=len(actual),
                    strata=int(support.sum()),
                    real_coverage=len(part) / len(rows),
                    included=actual.trial_uid.nunique() >= 20,
                )
            )
    return pd.DataFrame(output), influences


def run_reward_absolute_curves():
    """Read saved TEST states; leave parameters, simulations and residual tests intact."""
    counts = pd.read_csv(OUT / "counts.csv")
    residuals = pd.read_csv(OUT / "reward_tests.csv")
    records, sources = [], {}
    for meta in counts[["monkey", "condition", "dataset"]].to_dict("records"):
        path = OUT / meta["dataset"] / "states.csv"
        sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        states = pd.read_csv(path)
        for metric, depth in (("root_down", 1), ("middle_down", 2), ("reward_cross", 0)):
            part = states if depth == 0 else states.loc[states.depth.eq(depth)]
            outcome = "cross" if depth == 0 else "down"
            estimates, _ = reward_absolute_curves(
                part.assign(outcome=part[outcome], prediction=part["p_" + outcome])
            )
            old = residuals.loc[
                residuals.dataset.eq(meta["dataset"]) & residuals.metric.eq(metric)
            ].sort_values("x")
            for source, column in (("real", "real_mean"), ("model", "model_mean")):
                new = estimates.loc[estimates.source.eq(source)].sort_values("x")
                np.testing.assert_allclose(new["mean"], old[column], atol=1e-14, rtol=0)
                np.testing.assert_array_equal(new.n, old.n)
            records.append(estimates.assign(**meta, metric=metric))
    curves = pd.concat(records, ignore_index=True)
    curves.to_csv(OUT / "reward_absolute.csv", index=False)
    (OUT / "reward_absolute_inference.json").write_text(
        json.dumps(
            dict(
                sources=sources,
                reward_levels=[1, 2, 3, 4, 5, 6],
                matching="Same six-reward common support and real target weights as reward_tests.csv.",
                interval="Separate source trial-influence SE, including target-weight and stratum-mean terms; pointwise 95% t, df=N-1.",
                display="Real points and transition curves, n>=20; residual stars remain in supplementary figure.",
                limitations="Fixed common support and TRAIN Q; no session correction or fitting uncertainty; t intervals may extend beyond [0,1].",
                read_only="No refit, new simulation, changed residual tests or altered trial split.",
            ),
            indent=2,
        )
        + "\n"
    )
    print(f"Absolute reward curves complete: {len(curves)} source points.", flush=True)
    return curves


def run_reward_tests():
    """Reanalyze saved real states in six reward levels; do not regenerate behavior."""
    counts = pd.read_csv(OUT / "counts.csv")
    records, sources = [], {}
    for meta in counts[["monkey", "condition", "dataset"]].to_dict("records"):
        path = OUT / meta["dataset"] / "states.csv"
        sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        states = pd.read_csv(path)
        for metric, depth in [("root_down", 1), ("middle_down", 2), ("reward_cross", 0)]:
            part = states if depth == 0 else states.loc[states.depth.eq(depth)]
            outcome = "cross" if depth == 0 else "down"
            estimates, _ = reward_residual_tests(
                part.assign(outcome=part[outcome], prediction=part["p_" + outcome])
            )
            records.append(estimates.assign(**meta, metric=metric))
    tests = pd.concat(records, ignore_index=True)
    tests["included"] = tests.n.ge(20)
    accepted = adjust_tests(tests.loc[tests.included])
    omitted = tests.loc[~tests.included].assign(p_holm=np.nan, significant=False, family_size=len(accepted))
    tests = pd.concat([accepted, omitted]).sort_index()
    tests.to_csv(OUT / "reward_tests.csv", index=False)
    for dataset, part in tests.groupby("dataset", sort=False):
        part.to_csv(OUT / dataset / "reward_tests.csv", index=False)
    (OUT / "reward_inference.json").write_text(
        json.dumps(
            dict(
                reward_levels=[1, 2, 3, 4, 5, 6],
                strata=["step", "node", "revisit", "side_coverage"],
                matching="all six rewards present; common target weights from real states only",
                estimate="target-weighted stratum means of observed outcome minus model probability",
                uncertainty="trial delta-method influence includes target-weight and stratum-mean terms",
                inference="two-sided t with df=all matched contributing trials-1; no session adjustment",
                support="display and test reward cells with at least 20 distinct matched trials",
                n="distinct matched trials for the specific reward; n_inference determines df",
                multiplicity="one Holm family across all included reward cells",
                candidates=len(tests),
                family_size=len(accepted),
                significant=int(tests.significant.sum()),
                intervals="pointwise unadjusted 95% t intervals using the same SE",
                limits="fixed common support; first-order approximation; no TRAIN parameter uncertainty",
                interpretation="each star tests a residual against zero, not a contrast between rewards",
                sources=sources,
            ),
            indent=2,
        )
        + "\n"
    )
    print(f"Reward tests complete: {tests.significant.sum()}/{len(accepted)} Holm p<0.05.")
    return tests


def conditional_curves(states, draws):
    curves, effects = [], []
    for coverage, part in states.groupby("side_coverage"):
        result = pair_summary(part, "cross", "p_cross", draws=draws)
        curves += [dict(metric="cross_coverage", x=int(coverage), **r) for r in result]
    # Match all reward groups to the same real node, step, revisit and coverage distribution.
    for metric, depth in [("root_down", 1), ("middle_down", 2), ("reward_cross", 0)]:
        part = states if depth == 0 else states.loc[states.depth.eq(depth)]
        outcome = "cross" if depth == 0 else "down"
        copies = []
        for source, column in [("real", outcome), ("model", "p_" + outcome)]:
            copies.append(
                part.assign(
                    source=source,
                    cell=source + ":" + part.reward_group.astype(str),
                    outcome=part[column],
                )
            )
        combined = pd.concat(copies, ignore_index=True)
        levels = [f"{s}:{g}" for s in ("real", "model") for g in range(3)]
        estimates, boot = standardized(
            combined,
            "outcome",
            "cell",
            levels,
            ["step", "node", "revisit", "side_coverage"],
            draws=draws,
        )
        if not estimates:
            continue
        for j, row in enumerate(estimates):
            source, group = row.pop("x").split(":")
            curves.append(dict(metric=metric, source=source, x=int(group), **row))
        for source, offset in [("real", 0), ("model", 3)]:
            delta = boot[:, offset + 2] - boot[:, offset]
            low, high = interval(delta)
            effects.append(
                dict(
                    metric=metric,
                    source=source,
                    mean=estimates[offset + 2]["mean"] - estimates[offset]["mean"],
                    lower=low,
                    upper=high,
                    real_coverage=estimates[offset]["real_coverage"],
                    n=estimates[offset]["n"],
                    strata=estimates[offset]["strata"],
                )
            )
        delta = (boot[:, 2] - boot[:, 0]) - (boot[:, 5] - boot[:, 3])
        low, high = interval(delta)
        effects.append(
            dict(
                metric=metric,
                source="difference",
                mean=(estimates[2]["mean"] - estimates[0]["mean"])
                - (estimates[5]["mean"] - estimates[3]["mean"]),
                lower=low,
                upper=high,
                real_coverage=estimates[0]["real_coverage"],
                n=estimates[0]["n"],
                strata=estimates[0]["strata"],
            )
        )
    return pd.DataFrame(curves), pd.DataFrame(effects)


def analyze_context(context, repeats, draws, seed):
    meta = tags(context)
    dataset, frame, split = context["dataset"], context["frame"], context["split"]
    destination = OUT / dataset
    destination.mkdir(parents=True, exist_ok=True)
    print("fit and generate", dataset, flush=True)
    train = frame.loc[frame.trial_uid.isin(split["train"])]
    validation = frame.loc[frame.trial_uid.isin(split["validation"])]
    test = frame.loc[frame.trial_uid.isin(split["test"])]
    model = TransitionModel.fit(train.fixation_seq)
    frequency = frequency_predictor(train)
    checkpoint = dict(
        schema=SCHEMA,
        model="first_order",
        probabilities=model.probabilities,
        pseudocount=0.5,
        fit_trial_uids=train.trial_uid.tolist(),
        split=split,
        dataset=dataset,
        **{k: meta[k] for k in ("monkey", "condition")},
        zero_order_probabilities=frequency,
        conditioning="actual first node and trial length",
    )
    joblib.dump(checkpoint, destination / "model.joblib", compress=3)
    tables = {}
    predictions = []
    for label, part in [("validation", validation), ("test", test)]:
        scores = prediction_rows(part, model, frequency)
        scores.assign(subset=label).to_csv(destination / f"{label}_predictions.csv", index=False)
        for source, nll, hits in [
            ("model", "nll", "hits"),
            ("frequency", "frequency_nll", "frequency_hits"),
        ]:
            for metric, column in [("nll", nll), ("top1", hits)]:
                stats, _ = ratio(scores, scores[column], scores.events, draws=draws)
                predictions.append(dict(subset=label, source=source, metric=metric, **stats))
        gain, _ = ratio(scores, scores.frequency_nll - scores.nll, scores.events, draws=draws)
        predictions.append(dict(subset=label, source="gain", metric="nll", **gain))
    tables["prediction"] = pd.DataFrame(predictions)
    lengths = test.fixation_seq.map(len).to_numpy()
    generated = np.zeros((len(test), repeats, int(lengths.max())), dtype=np.int8)
    motifs, trajectories, events, bouts = [], [], [], []
    for task_index, row in enumerate(test.itertuples(index=False)):
        sequence = np.asarray(row.fixation_seq, dtype=int)
        # Each trial has its own stable stream: task ordering and worker count cannot change samples.
        digest = hashlib.sha256(f"{seed}:{dataset}:{row.trial_uid}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        simulated = model.sample(sequence[0] if len(sequence) else 0, len(sequence), repeats, rng)
        generated[task_index, :, : len(sequence)] = simulated
        base = dict(trial_uid=row.trial_uid, session_id=str(row.session_id), length=len(sequence))
        real_flags, simulated_flags = motif_presence(sequence), motif_presence(simulated)
        for j, metric in enumerate(MOTIFS):
            motifs.append(
                dict(
                    **base,
                    metric=metric,
                    real=real_flags[j],
                    model=simulated_flags[:, j].mean(),
                    mcse=simulated_flags[:, j].std(ddof=1) / np.sqrt(repeats),
                )
            )
        traj, state = history_statistics(sequence, simulated, row.node_values, model)
        trajectories += [dict(**base, **r) for r in traj]
        events += [dict(**base, **r) for r in state]
        real_bouts, terminal = side_bouts(sequence)
        hist = np.bincount(np.minimum(real_bouts, 8), minlength=9)[1:9]
        simulated_hist = np.zeros((repeats, 8))
        for j, sample in enumerate(simulated):
            sizes, _ = side_bouts(sample)
            simulated_hist[j] = np.bincount(np.minimum(sizes, 8), minlength=9)[1:9]
        for k in range(8):
            bouts.append(
                dict(
                    **base,
                    x=k + 1,
                    real=hist[k],
                    model=simulated_hist[:, k].mean(),
                    real_total=len(real_bouts),
                    model_total=simulated_hist.sum(axis=1).mean(),
                    terminal_real=int(((np.minimum(real_bouts, 8) == k + 1) & terminal).sum()),
                )
            )
    joblib.dump(
        dict(
            schema=SCHEMA,
            seed=seed,
            repeats=repeats,
            dataset=dataset,
            trial_uid=test.trial_uid.to_numpy(),
            session_id=test.session_id.astype(str).tolist(),
            node_values=np.asarray(test.node_values.tolist()),
            lengths=lengths,
            fixation_seq=generated,
            real_fixation_seq=test.fixation_seq.tolist(),
            axis_order="trial,repeat,visit",
            padding=0,
            conditioned_on="actual first node and actual T; not a stopping-time model",
        ),
        destination / "simulation.joblib",
        compress=3,
    )
    raw = {
        "motif_trials": pd.DataFrame(motifs),
        "trajectory_trials": pd.DataFrame(trajectories),
        "states": pd.DataFrame(events),
        "bout_trials": pd.DataFrame(bouts),
    }
    for name, rows in raw.items():
        rows.to_csv(destination / f"{name}.csv", index=False)
    summary = []
    for metric, part in raw["motif_trials"].loc[lambda r: r.length.ge(3)].groupby("metric", sort=False):
        summary += [dict(metric=metric, **r) for r in pair_summary(part, "real", "model", draws=draws)]
    tables["motifs"] = pd.DataFrame(summary)
    summary = []
    for step, part in raw["trajectory_trials"].groupby("step"):
        for metric in ("unique", "new"):
            valid = part.dropna(subset=[metric + "_real", metric + "_model"])
            if len(valid):
                summary += [
                    dict(metric=metric, x=step, **r)
                    for r in pair_summary(valid, metric + "_real", metric + "_model", draws=draws)
                ]
    tables["trajectories"] = pd.DataFrame(summary)
    tables["conditional"], tables["reward_effects"] = conditional_curves(raw["states"], draws)
    summary = []
    for x, part in raw["bout_trials"].groupby("x"):
        for source in ("real", "model"):
            stats, _ = ratio(part, part[source], part[source + "_total"], draws=draws)
            summary.append(dict(x=x, source=source, **stats))
    tables["side_bouts"] = pd.DataFrame(summary)
    tables["transitions"] = pd.DataFrame(
        dict(
            source=np.repeat(np.arange(1, 15), 14),
            target=np.tile(np.arange(1, 15), 14),
            probability=model.probabilities.ravel(),
        )
    )
    tables["counts"] = pd.DataFrame(
        [
            dict(
                train=len(train),
                validation=len(validation),
                test=len(test),
                test_visits=int(lengths.sum()),
                zero_test=int((lengths == 0).sum()),
                fit_events=int(train.fixation_seq.map(lambda s: max(len(s) - 1, 0)).sum()),
                repeats=repeats,
                seed=seed,
                motif_test=int((lengths >= 3).sum()),
            )
        ]
    )
    for name, rows in tables.items():
        tables[name] = rows.assign(**meta)
        tables[name].to_csv(destination / f"{name}.csv", index=False)
    print("complete", dataset, flush=True)
    return tables


def run(repeats=128, draws=1000, seed=SEED, max_workers=3, dataset=None, smoke_test=False):
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for context in contexts():
        if dataset and context["dataset"] != dataset:
            continue
        # Only frames and pre-existing trial IDs enter this statistical analysis.
        jobs.append({k: context[k] for k in ("monkey", "condition", "dataset", "frame", "split")})
    provenance = dict(
        schema=SCHEMA,
        sources=dict(SOURCES),
        seed=seed,
        repeats=repeats,
        bootstrap_draws=draws,
        bootstrap_seed=1234,
        fit="TRAIN only; fixed pseudocount .5; no hyperparameter or threshold selection",
        generation="128 repeats/task by default; actual first node and T retained; TEST tasks only",
        interpretation="internal exploratory checks; existing TEST previously viewed",
        original_models="parameters and saved simulations are read-only",
    )
    if smoke_test:
        context = jobs[0]
        train = context["frame"].loc[lambda r: r.trial_uid.isin(context["split"]["train"])].head(8)
        valid = context["frame"].loc[lambda r: r.trial_uid.isin(context["split"]["validation"])].head(8)
        model = TransitionModel.fit(train.fixation_seq)
        for row in valid.itertuples():
            seq = np.asarray(row.fixation_seq)
            simulation = model.sample(seq[0] if len(seq) else 0, len(seq), 4, np.random.default_rng(seed))
            history_statistics(seq, simulation, row.node_values, model)
            motif_presence(simulation)
        print("CPU TRAIN/VALIDATION smoke passed; no TEST or model outputs written.")
        return
    results = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        pending = {pool.submit(analyze_context, c, repeats, draws, seed): c["dataset"] for c in jobs}
        for future in as_completed(pending):
            results.append(future.result())
            (OUT / "status.json").write_text(
                json.dumps(
                    dict(completed=[r["counts"].dataset.iloc[0] for r in results], total=len(jobs)),
                    indent=2,
                )
                + "\n"
            )
    for name in results[0]:
        combined = pd.concat([r[name] for r in results], ignore_index=True).sort_values(
            ["monkey", "dataset"]
        )
        combined.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (OUT / "status.json").write_text(
        json.dumps(
            dict(
                stage="complete",
                completed=sorted(result["counts"].dataset.iloc[0] for result in results),
                total=len(jobs),
            ),
            indent=2,
        )
        + "\n"
    )
    run_motif_tests()
    run_search_tests()
    run_reward_tests()
    run_reward_absolute_curves()
    print("All transition fits, saved simulations and statistics complete.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=128)
    parser.add_argument("--bootstrap-draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-workers", type=int, default=3)
    parser.add_argument("--dataset")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument(
        "--motif-tests-only",
        action="store_true",
        help="Test existing saved paired motif statistics.",
    )
    parser.add_argument(
        "--search-tests-only",
        action="store_true",
        help="Test existing search-progression differences.",
    )
    parser.add_argument(
        "--reward-tests-only",
        action="store_true",
        help="Analyze matched transitions at six rewards.",
    )
    parser.add_argument(
        "--reward-curves-only",
        action="store_true",
        help="Read saved states to summarize absolute six-reward probabilities without refitting.",
    )
    args = parser.parse_args()
    if args.motif_tests_only:
        run_motif_tests()
    elif args.search_tests_only:
        run_search_tests()
    elif args.reward_tests_only:
        run_reward_tests()
        run_reward_absolute_curves()
    elif args.reward_curves_only:
        run_reward_absolute_curves()
    else:
        run(
            args.repeats,
            args.bootstrap_draws,
            args.seed,
            args.max_workers,
            args.dataset,
            args.smoke_test,
        )
