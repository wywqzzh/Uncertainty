"""Figure 4c,d. Replay frozen model 15 on observed and simulated validation histories."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from scipy.special import expit
from scipy.stats import t as student_t

from paper.figure2.measurements import CONDITIONS
from paper.figure3.behavior import simulation
from paper.figure4.search import SOURCES, TABLES, matched, sibling_sensitivity, summary
from uncertainty.belief.statistics import node_value
from uncertainty.data.datasets import SUBJECTS, group_datasets, validation_inputs
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.replay import load_job
from uncertainty.paths import FITS
from uncertainty.task import make_geometry

DIST = make_geometry(1).distances
TOL = 1e-10


def transitions(gaze, lengths, values):
    """Actual parent-to-child moves, including reward ties. Step counts completed fixations."""
    width = gaze.shape[-1]
    if gaze.shape[:2] != lengths.shape or values.shape != (gaze.shape[1], 14):
        raise ValueError("Inconsistent gaze and reward shapes")
    valid = np.arange(width) < lengths[..., None]
    if np.any((lengths < 0) | (lengths > width)) or np.any((gaze[valid] < 1) | (gaze[valid] > 14)):
        raise ValueError("Invalid fixation or length")
    first = np.full((*lengths.shape, 15), width, dtype=np.int32)
    r, i, t = np.nonzero(valid)
    np.minimum.at(first, (r, i, gaze[r, i, t]), t)
    p, dest = gaze[..., :-1], gaze[..., 1:]
    r, i, t = np.nonzero(valid[..., 1:] & (p <= 6) & ((dest - 1) // 2 == p))
    parent = p[r, i, t].astype(int)
    a = 2 * parent + 1
    visited_a = first[r, i, a] <= t
    visited_b = first[r, i, a + 1] <= t
    # Index of the first fixation in the current uninterrupted run at the parent.
    starts = np.maximum.accumulate(np.where(p != dest, np.arange(1, width), 0), axis=-1)
    start = np.where(t > 0, starts[r, i, t - 1], 0)
    previous = np.where(start > 0, gaze[r, i, start - 1], 0)
    ev = pd.DataFrame(
        dict(
            draw=r,
            trial=i,
            step=t + 1,
            parent=parent,
            level=np.where(parent < 3, 2, 3),
            previous=previous,
            return_parent=first[r, i, parent] < start,
            picked_a=dest[r, i, t] == a,
            reward_a=values[i, a - 1].astype(int),
            reward_b=values[i, a].astype(int),
        )
    )
    one = visited_a ^ visited_b
    new = ev.loc[one].copy()
    new["new_a"] = ~visited_a[one]
    new["hit"] = (new.new_a == new.picked_a).astype(float)
    new["gap"] = (new.reward_a - new.reward_b) * np.where(new.new_a, 1, -1)
    new["immediate"] = previous[one] == (a[one] + new.new_a.to_numpy(int))
    fresh = ev.loc[~visited_a & ~visited_b].copy()
    return new.reset_index(drop=True), fresh.reset_index(drop=True)


@torch.no_grad()
def replay_fresh(model, condition, gaze, values, fresh, batch=4096):
    """Replay through the parent only. Never include the impending saccade in its belief."""
    fresh = fresh.copy()
    # A single replay covers all eligible forks in the same trajectory.
    width = gaze.shape[1]
    ids = fresh.draw.to_numpy() * width + fresh.trial.to_numpy()
    keys, inverse = np.unique(ids, return_inverse=True)
    end = np.zeros(len(keys), dtype=int)
    t = fresh.step.to_numpy()
    np.maximum.at(end, inverse, t)
    order = np.argsort(end)
    sequence = np.argsort(order)[inverse]
    rows = np.argsort(sequence)
    cuts = np.searchsorted(sequence[rows], np.arange(batch, len(keys), batch))
    mu = np.zeros(len(fresh))
    dh = np.zeros(len(fresh))
    a = 2 * fresh.parent.to_numpy()  # zero-based index of the first candidate
    for k, row in enumerate(np.split(rows, cuts)):
        if not len(row):
            continue
        sel = order[k * batch : (k + 1) * batch]
        draw, task = np.divmod(keys[sel], width)
        length = end[sel]
        x = torch.as_tensor(gaze[draw, task, : length.max()], dtype=torch.long)
        previous = torch.nn.functional.pad(x, (1, 0))
        active = torch.arange(previous.shape[1])[None, :] <= torch.as_tensor(length)[:, None]
        previous[~active] = 0
        truth = torch.as_tensor(values[task], dtype=torch.long) - 1
        b = model.states(truth, previous, active, None, condition)[0]
        # The centre is state 0. State t already contains the parent observation.
        pair = a[row, None] + [0, 1]
        probs = b[(sequence[row] - k * batch)[:, None], t[row, None], 0, pair]
        mean, h = model.belief.statistics(probs)
        mu[row] = node_value(mean[:, 0]).numpy() - node_value(mean[:, 1]).numpy()
        dh[row] = (h[:, 0] - h[:, 1]).numpy()
    fresh["delta_mu"] = mu
    fresh["delta_h"] = np.where(abs(dh) < TOL, 0.0, dh)
    fresh["delta_dist"] = DIST[fresh.previous, a + 1] - DIST[fresh.previous, a + 2]
    return fresh


def collect_subject(subject):
    labels = group_datasets(SUBJECTS[subject])
    novelty, entropy, params, audit = [], [], [], []
    for job in jobs(15, subject):
        model, fit = load_job(job, root=FITS)
        params.append(
            sibling_sensitivity(model.gaze.weight.detach().numpy(), entropy=True).assign(
                monkey=subject.capitalize(), fit=job.group, state_sha256=fit["state_sha256"]
            )
        )
        data, _ = validation_inputs(fit, "cpu")
        for k, name in enumerate(fit["config"]["model"]["joint_contrast"]["datasets"]):
            condition = CONDITIONS[labels.index(name)]
            val = data[name]["subsets"]["validation"]
            tr = val["trials"]
            sim, sim_lengths, _ = simulation(
                "belief_search", fit, name, tr, data[name]["geometry"].paths
            )
            if len(sim_lengths) != 128:
                raise ValueError("Expected 128 paired closed-loop draws")
            print(name, flush=True)
            for source, gaze, lengths in [
                (SOURCES[0], tr.fixations[None], tr.lengths[None]),
                (SOURCES[1], sim, sim_lengths),
            ]:
                new, fresh = transitions(gaze, lengths, tr.node_values)
                fresh = replay_fresh(model, k, gaze, tr.node_values, fresh)
                for frame in (new, fresh):
                    frame["session"] = np.asarray(val["sessions"])[frame.trial]
                    frame["trial_id"] = tr.trial_ids[frame.trial]
                    frame["condition"] = condition
                    frame["source"] = source
                novelty.append(new)
                entropy.append(fresh)
                audit.append(
                    dict(
                        monkey=subject.capitalize(),
                        dataset=name,
                        condition=condition,
                        split="validation",
                        source=source,
                        draws=len(gaze),
                        trials=len(tr.lengths),
                        one_visited=len(new),
                        both_new=len(fresh),
                        state_sha256=fit["state_sha256"],
                        input_sha256=fit["input_sha256"][name]["validation"],
                    )
                )
    return (
        pd.concat(novelty, ignore_index=True),
        pd.concat(entropy, ignore_index=True),
        pd.concat(params, ignore_index=True),
        pd.DataFrame(audit),
    )


def estimate_logit(x, y, cluster, n_clusters):
    """Binomial logit and one influence vector per session for paired contrasts."""
    # Scale columns for numerical conditioning. The first coefficient is the entropy slope.
    x = sparse.csr_matrix(x, dtype=float)
    scale = np.sqrt(np.asarray(x.power(2).mean(0)).ravel())
    if np.any(scale == 0):
        raise ValueError("A regression column has no support")
    x = x.multiply(1 / scale).tocsr()
    beta = np.zeros(x.shape[1])
    for _ in range(60):
        prob = expit(x @ beta)
        info = (x.T @ x.multiply((prob * (1 - prob))[:, None])).toarray()
        change = np.linalg.solve(info, x.T @ (y - prob))
        beta += change
        if np.max(abs(change)) < 1e-9:
            break
    else:
        raise ValueError("Entropy regression failed to converge")
    influence = (y - prob) * (x @ np.linalg.solve(info, np.eye(len(beta))[0])) / scale[0]
    totals = np.bincount(cluster, weights=influence, minlength=n_clusters)
    correction = n_clusters / (n_clusters - 1) * (len(y) - 1) / (len(y) - len(beta))
    return beta[0] / scale[0], totals * np.sqrt(correction)


def uncertainty_slope(frame, sessions, *, controls):
    """One candidate has the smaller ID throughout. No outcome-dependent relabeling."""
    strata = ["parent", "condition"]
    if controls == "entry":
        strata.append("previous")
    # Strata with just one observed direction contain no within-stratum comparisons.
    f = frame.loc[frame.groupby(strata).picked_a.transform("nunique") == 2]
    cell = f.groupby(strata).ngroup().to_numpy()
    condition = pd.factorize(f.condition)[0]
    rows = np.arange(len(f))
    features = [
        f.delta_h.to_numpy()[:, None] / 0.01,
        sparse.csr_matrix((np.ones(len(f)), (rows, cell))),
        sparse.csr_matrix((f.delta_mu.to_numpy(), (rows, condition))),
    ]
    if controls == "history":
        # Current parent is equidistant from both children. Use the origin of the incoming move.
        features.append(f.delta_dist.to_numpy()[:, None])
    if controls != "value":
        features.append(np.column_stack([np.log(f.step), f.return_parent]))
    b, influence = estimate_logit(
        sparse.hstack(features),
        f.picked_a.to_numpy(float),
        sessions.get_indexer(f.session),
        len(sessions),
    )
    return b, influence, len(f)


def regression_summary(b, influence):
    df = len(influence) - 1
    se = np.linalg.norm(influence)
    radius = student_t.ppf(0.975, df) * se
    return dict(
        estimate=b,
        se=se,
        low=b - radius,
        high=b + radius,
        p_two_sided=2 * student_t.sf(abs(b) / se, df),
        sessions=df + 1,
    )


def regressions(monkey, fresh, sessions):
    rows = []
    for source in SOURCES:
        for controls in ("value", "history", "entry"):
            fits = {}
            for level in (2, 3):
                frame = fresh.loc[(fresh.source == source) & (fresh.level == level)]
                fits[str(level)] = uncertainty_slope(frame, sessions, controls=controls)
            b2, inf2, n2 = fits["2"]
            b3, inf3, n3 = fits["3"]
            fits["3-2"] = (b3 - b2, inf3 - inf2, n2 + n3)
            for level, (coef, inf, n) in fits.items():
                rows.append(
                    dict(
                        monkey=monkey,
                        source=source,
                        level=level,
                        events=n,
                        controls=controls,
                        **regression_summary(coef, inf)
                    )
                )
    return rows


def novelty_summary(df, groups, weights):
    """Every eligible move contributes once. Repeated draws stay in their original session."""
    codes = groups.get_indexer(df.unit)
    totals = np.bincount(codes, minlength=len(groups))
    hits = np.bincount(codes, weights=df.hit, minlength=len(groups))
    den = weights @ totals
    prob = np.divide(weights @ hits, den, out=np.full(len(den), np.nan), where=den > 0)
    row = summary(prob)
    if hits.sum() in (0, totals.sum()):
        # Resampling cannot give a meaningful interval for all successes or all failures.
        row["low"] = row["high"] = np.nan
    return (
        dict(events=int(totals.sum()), hits=int(hits.sum()), units=int((totals > 0).sum()), **row),
        prob,
    )


def balanced_novelty(frame, groups, weights):
    """Sensitivity check: balance which sibling is new within each fork × contrast."""
    events = frame.assign(
        stratum=frame.groupby(["condition", "parent"]).ngroup(),
        high_a=frame.new_a,
        trial=groups.get_indexer(frame.unit),
    )
    sources = {source: events[events.source == source] for source in SOURCES}
    return matched(sources, np.arange(len(groups)), weights)


def novelty_rates(monkey, new, fresh, seed, repeats):
    rows, comparisons, paired = [], [], []
    rng = np.random.default_rng(seed)
    for masked in (True, False):
        group = fresh.loc[(fresh.condition != "No mask") == masked]
        f = new.loc[(new.condition != "No mask") == masked].copy()
        unit = "session" if group.session.nunique() > 1 else "trial_id"
        groups = pd.Index(pd.concat([f[unit], group[unit]]).unique()).sort_values()
        n = len(groups)
        weights = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), repeats)])
        f["unit"] = f[unit]
        pools = [("Mask", f)] if masked else []
        pools.extend(f.groupby("condition"))
        for condition, subset in pools:
            curves = {}
            for src in SOURCES:
                by_source = subset[subset.source == src]
                for level in ("all", "2", "3"):
                    part = by_source if level == "all" else by_source[by_source.level == int(level)]
                    types = [("all", part)]
                    if condition == "Mask":
                        types += [("exclude_return", part[~part.immediate])]
                    for history, events in types:
                        for reward, select in [
                            ("lower", events.gap < 0),
                            ("equal", events.gap == 0),
                            ("higher", events.gap > 0),
                            ("all", events.gap.notna()),
                        ]:
                            result, prob = novelty_summary(events[select], groups, weights)
                            rows.append(
                                dict(
                                    monkey=monkey,
                                    source=src,
                                    condition=condition,
                                    level=level,
                                    history=history,
                                    reward=reward,
                                    unit=unit,
                                    **result
                                )
                            )
                            if condition == "Mask" and history == "all":
                                curves[src, level, reward] = prob
            if condition == "Mask":
                for level in ("all", "2", "3"):
                    for reward in ("lower", "equal", "higher", "all"):
                        observed, simulated = (curves[src, level, reward] for src in SOURCES)
                        paired.append(
                            dict(
                                monkey=monkey,
                                level=level,
                                reward=reward,
                                **summary(observed - simulated)
                            )
                        )
                    part = subset if level == "all" else subset[subset.level == int(level)]
                    support, _, balanced = balanced_novelty(part, groups, weights)
                    for i, src in enumerate(SOURCES):
                        comparisons.append(
                            dict(
                                monkey=monkey,
                                source=src,
                                level=level,
                                statistic="position_balanced",
                                events=support[i],
                                **summary(balanced[:, i])
                            )
                        )
                        diff = curves[src, level, "higher"] - curves[src, level, "lower"]
                        comparisons.append(
                            dict(
                                monkey=monkey,
                                source=src,
                                level=level,
                                statistic="higher_minus_lower",
                                **summary(diff)
                            )
                        )
    return rows, comparisons, paired


def support_table(monkey, fresh):
    rows = []
    for condition, group in [
        ("Mask", fresh[fresh.condition != "No mask"]),
        *fresh.groupby("condition"),
    ]:
        for (src, level), f in group.groupby(["source", "level"]):
            diff = f[f.delta_h != 0]
            hits = (diff.picked_a == (diff.delta_h > 0)).sum()
            rows.append(
                dict(
                    monkey=monkey,
                    condition=condition,
                    source=src,
                    level=level,
                    events=len(f),
                    tied=len(f) - len(diff),
                    informative=len(diff),
                    higher_entropy_hits=hits,
                    raw_probability=hits / len(diff) if len(diff) else np.nan,
                    median_abs_delta=f.delta_h.abs().median(),
                )
            )
    return rows


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    corrected = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    return np.minimum(1, corrected[np.argsort(order)])


def save_tables(output, subjects, seed, repeats):
    output.mkdir(exist_ok=True, parents=True)
    novelty, comparisons, paired = [], [], []
    slopes, support, parameters, sources = [], [], [], []
    for subject, (new, fresh, params, audit) in subjects:
        monkey = subject.capitalize()
        parameters.append(params)
        sources.append(audit)
        estimates, checks, differences = novelty_rates(monkey, new, fresh, seed, repeats)
        novelty.extend(estimates)
        comparisons.extend(checks)
        paired.extend(differences)
        support.extend(support_table(monkey, fresh))
        mask = fresh.loc[fresh.condition != "No mask"]
        sessions = pd.Index(
            pd.concat([mask.session, new[new.condition != "No mask"].session]).unique()
        )
        slopes.extend(regressions(monkey, mask, sessions))
    effects = pd.DataFrame(slopes)
    # Primary family: two subjects × two target levels. Test level differences separately.
    primary = (effects.source == "monkey") & (effects.controls == "history")
    for selected in [primary & (effects.level != "3-2"), primary & (effects.level == "3-2")]:
        effects.loc[selected, "p_holm"] = holm(effects.loc[selected, "p_two_sided"])
    nodes = pd.concat(parameters, ignore_index=True)
    levels = nodes.groupby(["monkey", "fit", "level"], as_index=False).agg(
        nodes=("node", "size"), sensitivity=("sensitivity", "mean")
    )
    for name, table in [
        ("uncertainty_sources", pd.concat(sources)),
        ("entropy_by_node", nodes),
        ("entropy_sensitivity", levels),
        ("novelty", pd.DataFrame(novelty)),
        ("novelty_checks", pd.DataFrame(comparisons)),
        ("novelty_monkey_minus_belief", pd.DataFrame(paired)),
        ("entropy_support", pd.DataFrame(support)),
        ("entropy_effects", effects),
    ]:
        table.to_csv(output / (name + ".csv"), index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--output", type=Path, default=TABLES)
    args = parser.parse_args()
    torch.set_num_threads(1)
    save_tables(
        args.output, ((s, collect_subject(s)) for s in ("xixi", "yaya")), args.seed, args.bootstrap
    )
