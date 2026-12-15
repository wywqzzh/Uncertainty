"""Validation-only diagnostics of reward sensitivity at matched gaze histories.

Run from the project root with PYTHONPATH=src:. python -m analysis.comparison.hybrid_belief.
The original fits and all figures are read-only.
"""

from collections import defaultdict

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.special import log_softmax

from uncertainty.data.datasets import validation_inputs
from uncertainty.evaluation.validation import audit
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.registry import validation_path
from uncertainty.experiments.replay import load_job
from uncertainty.models.tree_search import build_choices, history_logp
from uncertainty.paths import FITS, ROOT
from uncertainty.training.tree import sequences

OUTPUT = ROOT / "exploration" / "hybrid_belief_diagnostics"
MAIN, CONTROL = "belief_search", "hybrid"


def summarize(scores, weights, groups):
    """Ratio of sums and pointwise percentile intervals, resampling entire clusters."""
    data = np.column_stack([scores, weights])
    n = scores.shape[1]
    _, idx = np.unique(groups, return_inverse=True)
    block = np.zeros((idx.max() + 1, data.shape[1]))
    np.add.at(block, idx, data)
    full = block.sum(axis=0)
    estimate = full[:n] / full[n:]
    ci = np.full((2, n), np.nan)
    if len(block) > 1:
        rng = np.random.default_rng(1234)
        draws = rng.multinomial(len(block), np.full(len(block), 1 / len(block)), size=10_000)
        totals = draws @ block
        valid = totals[:, n:] > 0
        out = np.full_like(totals[:, :n], np.nan)
        np.divide(totals[:, :n], totals[:, n:], out=out, where=valid)
        ci = np.nanquantile(out, [0.025, 0.975], axis=0)
    return estimate, *ci


def by_trial(trials, events, lp, cache=None):
    """Score the same transitions, and count a single terminal state per trial."""
    n = trials.trial_count
    lens = trials.lengths
    ones = np.ones(n)
    transitions = np.maximum(lens - 1, 0)
    rank = np.argsort(-lp, kind="stable")[:, :2]
    correct = rank == events.choice[:, None]

    def total(a):
        return np.bincount(events.trial, weights=a, minlength=n)

    result = {
        "transition_top1": (total(correct[:, 0]), transitions),
        "transition_top2": (total(correct.any(1)), transitions),
        "transition_nll": (total(-lp[np.arange(len(lp)), events.choice]), transitions),
    }
    if cache is None:
        return result
    stop = cache["stop_log_probabilities"]
    stay = np.arange(stop.shape[1])[None] < lens[:, None]
    t = np.arange(n), lens
    cont_hits = ((stop.argmax(-1) == 0) & stay).sum(1)
    stop_hits = stop[t].argmax(-1) == 1
    choice = cache["choice_log_probabilities"]
    match = np.argsort(-choice, kind="stable")[:, :2] == cache["choice"][:, None]
    result.update(
        continue_top1=(cont_hits, lens),
        terminal_stop_top1=(stop_hits, ones),
        stop_top1=(cont_hits + stop_hits, lens + 1),
        stopping_time_nll=(-stop[t][:, 1] - (stop[:, :, 0] * stay).sum(1), ones),
        choice_top1=(match[:, 0], ones),
        choice_top2=(match.any(1), ones),
        choice_nll=(-choice[np.arange(n), cache["choice"]], ones),
    )
    return result


def paired_metrics(trials, sessions, scores, ref):
    rows = []
    units = sessions if len(set(sessions)) > 1 else np.arange(trials.trial_count)
    for other in (CONTROL, "tree"):
        numerators, denominators = [], []
        for key, (control, w) in scores[other].items():
            main, wm = scores[MAIN][key]
            np.testing.assert_array_equal(wm, w)
            for model, v in ((MAIN, main), (other, control)):
                np.testing.assert_allclose(
                    v.sum() / w.sum(), ref[f"{model}_{key}"], atol=1e-10, rtol=0
                )
            # A positive difference always favours the belief-guided model.
            delta = main.astype(float) - control
            numerators.append(-delta if key.endswith("nll") else delta)
            denominators.append(w)
        est, lo, hi = summarize(np.array(numerators).T, np.array(denominators).T, units)
        for i, key in enumerate(scores[other]):
            rows.append(
                dict(
                    comparator=other,
                    metric=key,
                    denominator=int(denominators[i].sum()),
                    main=ref[f"{MAIN}_{key}"],
                    control=ref[f"{other}_{key}"],
                    gain=est[i],
                    low=lo[i],
                    high=hi[i],
                    unit="session" if len(set(sessions)) > 1 else "trial",
                )
            )
    return rows


def matched_pairs(trials, sessions, ids, steps, outcome, rules):
    """Only discordant pairs from the same session, condition and decision step."""
    keys = defaultdict(list)
    histories, seen = [], []
    for a, (i, t) in enumerate(zip(ids, steps, strict=True)):
        prefix = trials.fixations[i, :t]
        histories.append(prefix.tobytes())
        seen.append(trials.node_values[i, prefix - 1].tobytes())
        keys[sessions[i], t].append(a)
    histories = pd.factorize(pd.Series(histories))[0]
    seen = pd.factorize(pd.Series(seen))[0]
    for (session, step), group in keys.items():
        i, j = np.triu_indices(len(group), 1)
        a, b = np.asarray(group)[i], np.asarray(group)[j]
        diff = outcome[a] != outcome[b]
        a, b = a[diff], b[diff]
        same = histories[a] == histories[b]
        for rule in rules:
            if rule == "step":
                mask = np.ones(len(a), dtype=bool)
            elif rule == "history":
                mask = same
            elif rule == "history_seen_rewards":
                mask = same & (seen[a] == seen[b])
            else:
                raise ValueError(rule)
            if mask.any():
                yield rule, session, step, a[mask], b[mask]


def diagnostic(trials, sessions, task, ids, steps, y, predictions, *, node_entropy=None):
    """Does the fitted policy assign two observed actions to their own reward layouts?"""
    rows = []
    rules = ["history", "history_seen_rewards"]
    if task == "stop":
        rules.insert(0, "step")
    for rule, session, t, a, b in matched_pairs(trials, sessions, ids, steps, y, rules):
        u, v = y[a], y[b]
        if rule != "step" and node_entropy is not None:
            np.testing.assert_allclose(node_entropy[a], node_entropy[b], atol=1e-10, rtol=0)
        for model, logp in predictions.items():
            # Log odds of the true pairing over swapping actions. Marginal biases cancel.
            margin = logp[a, u] - logp[a, v] + logp[b, v] - logp[b, u]
            tie = np.abs(margin) <= 1e-10
            if task == "gaze" and model == CONTROL:
                assert tie.all()
            gap = (
                np.exp(logp[a, u]) - np.exp(logp[b, u]) + np.exp(logp[b, v]) - np.exp(logp[a, v])
            ) / 2
            rows.append(
                dict(
                    task=task,
                    match=rule,
                    policy=model,
                    session=session,
                    t=t,
                    pairs=len(a),
                    correct=(margin > 1e-10).sum() + 0.5 * tie.sum(),
                    ties=tie.sum(),
                    probability_gap=gap.sum(),
                    log_odds=margin.sum(),
                )
            )
    return rows


@torch.no_grad()
def replay(model, condition, batch, cache):
    """Check every cached probability and recover the two terms of the STOP logit."""
    value, fix, lens = batch.value_indices, batch.fixations, batch.lengths
    t = torch.arange(fix.shape[1] + 1)
    active = t[None] <= lens[:, None]
    prev = torch.nn.functional.pad(fix, (1, 0)).masked_fill(~active, 0)
    states, _ = model.states(value, prev, active, None, condition)
    i, k = active.nonzero(as_tuple=True)
    last = model.gaze.visits(prev)[i, k] if model.uses_history else None
    b = states[i, k]
    gaze, stop, choice = model.readout(b, prev[i, k], k, condition, last)
    terminal = k == lens[i]
    np.testing.assert_allclose(choice[terminal, 0], cache["choice_log_probabilities"], atol=1e-9)
    np.testing.assert_allclose(stop[:, 0], cache["stop_log_probabilities"][i, k], atol=1e-9)
    np.testing.assert_allclose(
        gaze[~terminal, 0],
        cache["fixation_log_probabilities"][i[~terminal], k[~terminal]],
        atol=1e-9,
    )
    _, h = model.belief.statistics(b[:, 0])
    node = (gaze[:, 0].exp() * (1 - h)).sum(-1)
    z = stop[:, 0, 1] - stop[:, 0, 0]
    contribution = model.log_certainty[condition, 0].exp() * (node - 0.5)
    return h.numpy(), contribution.numpy(), (z - contribution).numpy()


def behavior(trials, sessions, paths, events, gaze, si, st, stop, choice, labels):
    """Observable diagnostics, one eligible decision per trial for each question."""
    rows = []
    values, fix = trials.node_values, trials.fixations
    # For the first transition, fix the identity of the first node. Only non-leaves
    # can be followed by a child. Both policies use the same 13 alternatives.
    for a in np.flatnonzero((events.step == 2) & (events.current <= 6)):
        i, x = events.trial[a], events.current[a]
        reward = values[i, x - 1]
        if reward in (3, 4):
            continue
        children = np.isin(events.targets[a], [2 * x + 1, 2 * x + 2])
        rows.append(
            dict(
                task="next_child",
                session=sessions[i],
                stratum=x,
                high=reward >= 5,
                observed=children[events.choice[a]],
                **{m: np.exp(gaze[m][a, children]).sum() for m in (MAIN, CONTROL)},
            )
        )

    # Earliest state with a fully fixated path. If several complete on the same
    # fixation, use the highest observed total; stratify by step and coverage.
    first = np.full((len(values), 14), trials.max_fixations + 1)
    idx, t = np.nonzero(fix > 0)
    np.minimum.at(first, (idx, fix[idx, t] - 1), t + 1)
    completed = first[:, paths - 1].max(-1)
    when = completed.min(1)
    for a in np.flatnonzero(st == when[si]):
        i, t = si[a], st[a]
        r = values[i, paths[completed[i] == t] - 1].sum(1).max()
        rows.append(
            dict(
                task="stop_on_completion",
                session=sessions[i],
                stratum=(int(t), int((first[i] <= t).sum())),
                high=r > 10.5,
                observed=trials.lengths[i] == t,
                **{m: np.exp(stop[m][a, 1]) for m in (MAIN, CONTROL)},
            )
        )
    # Within the chosen parent, compare two siblings, excluding equal rewards.
    # The siblings share exactly the first two nodes of the route.
    np.testing.assert_array_equal(paths[::2, :2], paths[1::2, :2])
    for i, p in enumerate(labels):
        brothers = np.array([p, p ^ 1])
        nodes = paths[brothers, 2]
        rewards = values[i, nodes - 1]
        if rewards[0] == rewards[1]:
            continue
        last = np.max(np.where(fix[i] == nodes[:, None], np.arange(fix.shape[1]) + 1, 0), axis=1)
        best = np.argmax(rewards)
        seen = int(np.count_nonzero(last))
        if seen == 1:
            continue
        prob = {m: np.exp(log_softmax(choice[m][i, brothers])[best]) for m in (MAIN, CONTROL)}
        tasks = ["siblings_both"] if seen else ["siblings_neither"]
        if seen and last[best] < last[1 - best]:
            tasks.append("siblings_lower_seen_last")
        for task in tasks:
            rows.append(
                dict(
                    task=task,
                    session=sessions[i],
                    stratum="all",
                    high=True,
                    observed=best == 0,
                    **prob,
                )
            )
    return rows


def behavior_summary(table):
    cols = ["observed", MAIN, CONTROL]
    rows = []
    for subset, data in [("all_mask", table[table.group != "no_mask"]), *table.groupby("group")]:
        for (monkey, task), d in data.groupby(["monkey", "task"]):
            meta = dict(monkey=monkey, subset=subset, task=task)
            if task.startswith("siblings"):
                numer = d[cols].to_numpy(float)
                denom = np.ones((len(d), 1))
                units = d.session
                n = len(d)
                low_arm = high_arm = np.full(3, np.nan)
            else:
                by = d.groupby(["dataset", "session", "stratum", "high"], sort=False)
                means = by[cols].mean().unstack("high").dropna()
                if means.empty:
                    continue
                counts = by.size().unstack("high").loc[means.index]
                # Use identical overlap weights for high and low within each matched stratum.
                w = 1 / (1 / counts[True] + 1 / counts[False]).to_numpy()
                high, low = (means.xs(flag, axis=1, level=1).to_numpy() for flag in (True, False))
                high_arm, low_arm = (np.average(x, axis=0, weights=w) for x in (high, low))
                denom = w[:, None]
                numer = (high - low) * denom
                units = means.index.get_level_values("session")
                n = int(counts.to_numpy().sum())
            est, lo, hi = summarize(numer, denom, units)
            for j, col in enumerate(cols):
                rows.append(
                    dict(
                        **meta,
                        source=col,
                        eligible_trials=n,
                        sessions=len(set(units)),
                        high_arm=high_arm[j],
                        low_arm=low_arm[j],
                        estimate=est[j],
                        low=lo[j] if len(set(units)) >= 5 else np.nan,
                        high=hi[j] if len(set(units)) >= 5 else np.nan,
                    )
                )
    return pd.DataFrame(rows)


def process(job, ref):
    alt = next(jobs(17, job.monkey, job.group))
    tasks = {MAIN: job, CONTROL: alt}
    models, records = {}, {}
    for key, entry in tasks.items():
        models[key], records[key] = load_job(entry, root=FITS)
    tree = joblib.load(FITS / "tree_history" / f"{job.monkey}_{job.group}" / "fit.joblib")
    for key in ("split", "input_sha256", "monkey", "group"):
        assert records[MAIN][key] == records[CONTROL][key] == tree[key]
    data, tensors = validation_inputs(records[MAIN], "cpu")
    summaries, pairs, checks = [], [], []
    for c, (name, part) in enumerate(data.items()):
        trial = part["subsets"]["validation"]["trials"]
        sessions = part["subsets"]["validation"]["sessions"]
        batch = tensors[name]["validation"]
        meta = dict(monkey=job.monkey, group=job.group, dataset=name)
        ev = build_choices(sequences(trial))
        log_tree = history_logp(ev, tree["state_dict"]["baseline"], tree["state_dict"]["history"])
        scores = {"tree": by_trial(trial, ev, log_tree)}
        si, st = np.nonzero(np.arange(trial.max_fixations + 1)[None] <= trial.lengths[:, None])
        outcome = (st == trial.lengths[si]).astype(int)
        gaze, stop, choice = {}, {}, {}
        for key, entry in tasks.items():
            record = records[key]
            assert record["config"]["model"]["joint_contrast"]["datasets"][c] == name
            assert (
                record["best_epoch"]
                == ref.loc[name, "best_epoch" if key == MAIN else "hybrid_best_epoch"]
            )
            cache = joblib.load(validation_path(entry.path(FITS).parent, name))
            audit(cache, trial, batch.choices.numpy(), record["final_by_condition"][name])
            h, node, rest = replay(models[key], c, batch, cache)
            fx = cache["fixation_log_probabilities"][ev.trial, ev.step - 1]
            gaze[key] = log_softmax(np.take_along_axis(fx, ev.targets - 1, axis=1), axis=1)
            stop[key] = cache["stop_log_probabilities"][si, st]
            if key == MAIN:
                h_main = h
                for feature, z in (("node_term", node), ("path_term", rest)):
                    stop[feature] = log_softmax(np.column_stack([np.zeros_like(z), z]), axis=1)
            choice[key] = cache["choice_log_probabilities"]
            scores[key] = by_trial(trial, ev, gaze[key], cache)
        summaries.extend(
            dict(**meta, **row) for row in paired_metrics(trial, sessions, scores, ref.loc[name])
        )
        # ev.step is the one-based ordinal of the target, which is not yet observed.
        t = ev.step - 1
        np.testing.assert_array_equal(trial.fixations[ev.trial, t - 1], ev.current)
        np.testing.assert_array_equal(
            trial.fixations[ev.trial, t], ev.targets[np.arange(len(t)), ev.choice]
        )
        entries = diagnostic(trial, sessions, "gaze", ev.trial, t, ev.choice, gaze)
        # t=0 is not a node visit. Exclude that state from matched STOP comparisons.
        mask = st > 0
        entries.extend(
            diagnostic(
                trial,
                sessions,
                "stop",
                si[mask],
                st[mask],
                outcome[mask],
                {k: v[mask] for k, v in stop.items()},
                node_entropy=h_main[mask],
            )
        )
        entries.extend(
            diagnostic(
                trial,
                sessions,
                "choice",
                np.arange(trial.trial_count),
                trial.lengths,
                batch.choices.numpy(),
                choice,
            )
        )
        pairs.extend(dict(**meta, **row) for row in entries)
        assert any(row["task"] == "gaze" and row["match"] == "history" for row in entries)
        tests = behavior(
            trial,
            sessions,
            part["geometry"].paths,
            ev,
            gaze,
            si,
            st,
            stop,
            choice,
            batch.choices.numpy(),
        )
        checks.extend(dict(**meta, **row) for row in tests)
    return summaries, pairs, checks


def summarize_pairs(table):
    rows = []
    mask = table[table.group != "no_mask"]
    for group, frame in [
        ("all_mask", mask),
        ("mask_after_two_fixations", mask[mask.t >= 2]),
        *table.groupby("group"),
        *table.groupby("dataset"),
    ]:
        for keys, d in frame.groupby(["monkey", "task", "match", "policy"]):
            m, task, rule, policy = keys
            blocks = d.groupby("session")[
                ["correct", "probability_gap", "log_odds", "pairs", "ties"]
            ].sum()
            stats = blocks[["correct", "probability_gap", "log_odds"]].to_numpy()
            mean, low, high = summarize(stats, blocks[["pairs"]].to_numpy(), blocks.index)
            if len(blocks) < 5:
                low[:] = high[:] = np.nan
            rows.append(
                dict(
                    monkey=m,
                    subset=group,
                    task=task,
                    match=rule,
                    policy=policy,
                    sessions=len(blocks),
                    pairs=d.pairs.sum(),
                    ties=d.ties.sum(),
                    accuracy=mean[0],
                    low=low[0],
                    high=high[0],
                    probability_gap=mean[1],
                    gap_low=low[1],
                    gap_high=high[1],
                    log_odds=mean[2],
                    odds_low=low[2],
                    odds_high=high[2],
                )
            )
    return pd.DataFrame(rows)


def pooled_metrics(table):
    """Each transition, decision or trial contributes once according to its metric."""
    rows = []
    for subset, part in [
        ("all", table),
        ("all_mask", table[table.group != "no_mask"]),
        *table.groupby("group"),
    ]:
        for (monkey, comparator, metric), d in part.groupby(["monkey", "comparator", "metric"]):
            avg = np.average(d[["main", "control", "gain"]], weights=d.denominator, axis=0)
            rows.append(
                dict(
                    monkey=monkey,
                    subset=subset,
                    comparator=comparator,
                    metric=metric,
                    denominator=d.denominator.sum(),
                    main=avg[0],
                    control=avg[1],
                    gain=avg[2],
                )
            )
    return pd.DataFrame(rows)


def main():
    torch.set_num_threads(1)
    ref = pd.read_csv(FITS / "validation.csv").set_index("dataset")
    results, pairs, checks = [], [], []
    for job in jobs(15):
        stats, matched, observed = process(job, ref)
        results.extend(stats)
        pairs.extend(matched)
        checks.extend(observed)
        print(job.monkey, job.group, "verified", flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    performance = pd.DataFrame(results)
    performance.to_csv(OUTPUT / "paired_validation.csv", index=False)
    pooled_metrics(performance).to_csv(OUTPUT / "pooled_validation.csv", index=False)
    table = pd.DataFrame(pairs)
    table.to_csv(OUTPUT / "pairs_by_session_step.csv", index=False)
    summarize_pairs(table).to_csv(OUTPUT / "matched_histories.csv", index=False)
    behavior_summary(pd.DataFrame(checks)).to_csv(OUTPUT / "behavior.csv", index=False)


if __name__ == "__main__":
    main()
