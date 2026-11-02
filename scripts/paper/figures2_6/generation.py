"""Closed-loop checks on matched TEST tasks, preserving all saved simulations."""

import numpy as np
import pandas as pd
from scripts.paper.figures2_6.common import (
    JOINT,
    VARIANTS,
    SEEDS,
    DEPTH,
    load,
    tags,
    clusters,
    ratio,
    interval,
)
from scripts.paper.figures2_6.behavior import tables, paired_effects


def count_distribution(frame, real, simulated):
    maximum = max(30, int(real.max()), int(simulated.max()))
    bins = np.arange(maximum + 1)
    real_p = (real[:, None] == bins).astype(float)
    sim_p = (simulated[:, :, None] == bins).mean(1)
    codes, names = pd.factorize(clusters(frame), sort=True)
    cluster_real = np.zeros((len(names), len(bins)))
    cluster_sim = np.zeros_like(cluster_real)
    np.add.at(cluster_real, codes, real_p)
    np.add.at(cluster_sim, codes, sim_p)
    n = np.bincount(codes, minlength=len(names))
    draws = np.random.default_rng(1234).multinomial(
        len(names), np.full(len(names), 1 / len(names)), 2000
    )
    denom = (draws @ n)[:, None]
    br = (draws @ cluster_real) / denom
    bs = (draws @ cluster_sim) / denom
    w1 = np.abs(np.cumsum(sim_p.mean(0) - real_p.mean(0))).sum()
    boot_w1 = np.abs(np.cumsum(bs - br, axis=1)).sum(1)
    return bins, real_p.mean(0), sim_p.mean(0), br, bs, w1, boot_w1


def revisit_rows(frame, source, metadata):
    """All-task descriptive revisit check, separate from TEST generation checks."""
    rows = []
    for trial in frame.itertuples(index=False):
        last = {}
        visited = set()
        seq = trial.fixation_seq
        for index, node in enumerate(seq):
            step = index + 1
            if node in last and step < len(seq):
                lag = step - last[node]
                rows.append(
                    dict(
                        trial_uid=trial.trial_uid,
                        session_id=str(trial.session_id),
                        source=source,
                        step=step,
                        depth=int(DEPTH[node]),
                        last_value=int(trial.node_values[node - 1]),
                        lag_group=0 if lag <= 3 else 1 if lag <= 6 else 2,
                        next_new=int(seq[step] not in visited and seq[step] != node),
                        weight=1.0 if source == "real" else 1 / 3,
                    )
                )
            visited.add(node)
            last[node] = step
    return pd.DataFrame(rows).assign(**metadata)


def analyze(context, real_states, real_trials, outputs, bootstrap):
    meta = tags(context)
    dataset = context["dataset"]
    ids = set(context["split"]["test"])
    frame = context["frame"].loc[context["frame"].trial_uid.isin(ids)].copy()
    observed = real_trials.loc[real_trials.trial_uid.isin(ids)].copy()
    real_states = real_states.loc[real_states.trial_uid.isin(ids)].copy()
    real_states["weight"] = 1.0
    observed["weight"] = 1.0
    state_parts = [real_states]
    trial_parts = [observed]
    outputs["revisit_all_states"].append(revisit_rows(context["frame"], "real", meta))
    real = frame.fixation_seq.map(len).to_numpy()
    for model in VARIANTS:
        lengths, optimals, truncations = [], [], []
        for seed in SEEDS:
            root = JOINT / context["group"] / model / "data" / dataset / "simulation"
            generated = load(root / f"stochastic_maxfix-30_seed-{seed}.joblib")
            np.testing.assert_array_equal(generated.trial_uid, context["frame"].trial_uid)
            outputs["revisit_all_states"].append(revisit_rows(generated, model, meta))
            keep = generated.trial_uid.isin(ids).to_numpy()
            sim = generated.loc[keep].copy()
            np.testing.assert_array_equal(sim.trial_uid, frame.trial_uid)
            state = load(root / f"adaptive_state_seed-{seed}.joblib")
            truncations.append(state.truncated[keep])
            del state
            states, trials, _ = tables(sim, model)
            states["weight"] = 1 / 3
            trials["weight"] = 1 / 3
            state_parts.append(states)
            trial_parts.append(trials)
            lengths.append(trials.length.to_numpy())
            optimals.append(trials.optimal.to_numpy())
            outputs["audit"].append(
                dict(
                    model=model,
                    seed=seed,
                    trials=len(trials),
                    fixations=int(trials.length.sum()),
                    consecutive_repeats=int(trials.consecutive_repeats.sum()),
                    truncated=int(truncations[-1].sum()),
                    **meta,
                )
            )
        sim_counts = np.array(lengths).T
        bins, pr, ps, br, bs, w1, bw = count_distribution(frame, real, sim_counts)
        bootstrap[(dataset, model)] = bw
        for source, probs, boot in [("real", pr, br), (model, ps, bs)]:
            if source == "real" and model == "forgetting":
                continue
            lower, upper = np.quantile(boot, [0.025, 0.975], axis=0)
            for x, p, lo, hi in zip(bins, probs, lower, upper):
                outputs["counts"].append(
                    dict(x=int(x), mean=p, lower=lo, upper=hi, model=source, n=len(frame), **meta)
                )
        lower, upper = interval(bw)
        outputs["distances"].append(
            dict(model=model, metric="wasserstein", mean=w1, lower=lower, upper=upper, **meta)
        )
        for metric, value in [
            ("mean_count_difference", sim_counts.mean(1) - real),
            ("tail_ge12_difference", (sim_counts >= 12).mean(1) - (real >= 12)),
            ("truncation", np.array(truncations).mean(0)),
        ]:
            stat, _ = ratio(frame, value)
            outputs["distances"].append(dict(model=model, metric=metric, **stat, **meta))
        for q in (0.1, 0.25, 0.5, 0.75, 0.9):
            outputs["quantiles"].append(
                dict(
                    model=model,
                    q=q,
                    observed=np.quantile(real, q),
                    simulated=np.quantile(sim_counts, q),
                    **meta,
                )
            )
        stat, _ = ratio(frame, np.array(optimals).mean(0))
        outputs["quality"].append(dict(model=model, **stat, **meta))
    stat, _ = ratio(frame, observed.optimal)
    outputs["quality"].append(dict(model="real", **stat, **meta))
    outputs["audit"].append(
        dict(
            model="real",
            seed=-1,
            trials=len(frame),
            fixations=int(real.sum()),
            consecutive_repeats=int(observed.consecutive_repeats.sum()),
            truncated=0,
            **meta,
        )
    )
    joined_states = pd.concat(state_parts, ignore_index=True)
    outputs["effects"] += paired_effects(joined_states, pd.concat(trial_parts, ignore_index=True), meta)
    revisit = joined_states.loc[joined_states.lag.notna() & joined_states["continue"].eq(1)].copy()
    revisit["lag_group"] = np.select([revisit.lag <= 3, revisit.lag <= 6], [0, 1], 2)
    outputs["revisit_states"].append(
        revisit[
            [
                "source",
                "trial_uid",
                "session_id",
                "weight",
                "step",
                "depth",
                "last_value",
                "next_new",
                "lag_group",
            ]
        ].assign(**meta)
    )
    low, high = interval(bootstrap[(dataset, "forgetting")] - bootstrap[(dataset, "no_forgetting")])
    dist = pd.DataFrame(outputs["distances"])
    values = dist.loc[(dist.dataset == dataset) & (dist.metric == "wasserstein")].set_index("model")[
        "mean"
    ]
    outputs["differences"].append(
        dict(
            metric="wasserstein",
            mean=values["forgetting"] - values["no_forgetting"],
            lower=low,
            upper=high,
            **meta,
        )
    )
