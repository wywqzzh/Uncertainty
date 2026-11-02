"""Observable behavior: topology, reward-guided search, stopping and choice."""

import json
import numpy as np
import pandas as pd
from scripts.descriptive.bayesian_dynamic_decision.mechanism.observable import event_tables
from scripts.paper.figures2_6.common import GEOMETRY, DEPTH, PARENT, tags, ratio, interval, standardized


def tables(frame, source="real"):
    states, trials = event_tables(frame, source)
    extra, visit_rows = [], []
    for row in frame.itertuples(index=False):
        sequence = np.asarray(row.fixation_seq, int)
        rewards = np.asarray(row.node_values)[GEOMETRY.paths - 1].sum(-1)
        early = sequence[:-2] if len(sequence) >= 2 else np.array([], int)
        extra.append(
            dict(
                trial_uid=row.trial_uid,
                optimal_chance=(rewards == rewards.max()).mean(),
                attention_drop2=int((2 * GEOMETRY.side[early] - 1).sum()),
                drop2_valid=len(sequence) > 2,
                consecutive_repeats=int((np.diff(sequence) == 0).sum()),
            )
        )
        last_seen = {}
        for t, node in enumerate(sequence, 1):
            previous = 0 if t == 1 else int(sequence[t - 2])
            relation = (
                "child"
                if PARENT[node] == previous
                else (
                    "parent"
                    if PARENT[previous] == node
                    else "sibling" if PARENT[node] == PARENT[previous] else "other"
                )
            )
            lag = t - last_seen[node] if node in last_seen else np.nan
            visit_rows.append(
                dict(
                    trial_uid=row.trial_uid,
                    session_id=str(row.session_id),
                    step=t,
                    node=int(node),
                    previous=previous,
                    depth=int(DEPTH[node]),
                    relation=relation,
                    lag=lag,
                    revisit=int(node in last_seen),
                    value=int(row.node_values[node - 1]),
                )
            )
            last_seen[node] = t
    visits = pd.DataFrame(visit_rows)
    trials = trials.merge(pd.DataFrame(extra), on="trial_uid", validate="one_to_one")
    states = states.merge(
        visits[["trial_uid", "step", "lag"]], on=["trial_uid", "step"], how="left", validate="one_to_one"
    )
    states["reward_group"] = ((states.last_value - 1) // 2).astype(int)
    states["complete_group"] = np.select(
        [states.best_complete_reward <= 7, states.best_complete_reward <= 10], [0, 1], 2
    )
    return states, trials, visits


def simple_curve(rows, outcome, x_column, positions, **metadata):
    output = []
    for x in positions:
        part = rows.loc[rows[x_column].eq(x)]
        if part.empty:
            continue
        stats, _ = ratio(part, part[outcome])
        output.append(dict(x=x, **stats, **metadata))
    return output


def reward_curves(states, metadata):
    curves, effects = [], []
    for metric, depths in [("descend", (1, 2)), ("switch_side", (1, 2, 3))]:
        for depth in depths:
            rows = states.loc[(states.depth == depth) & (states["continue"] == 1)]
            result, boot = standardized(
                rows, metric, "reward_group", [0, 1, 2], ["step", "last_node", "last_new"]
            )
            curves += [dict(**r, metric=metric, depth=depth, **metadata) for r in result]
            if result:
                lower, upper = interval(boot[:, 2] - boot[:, 0])
                effects.append(
                    dict(
                        metric=metric,
                        depth=depth,
                        mean=result[2]["mean"] - result[0]["mean"],
                        lower=lower,
                        upper=upper,
                        real_coverage=result[0]["real_coverage"],
                        **metadata,
                    )
                )
    return curves, effects


def attention_curve(trials, metadata):
    output = []
    for label, column in [("all", "attention_imbalance"), ("drop_last_2", "attention_drop2")]:
        part = trials if label == "all" else trials.loc[trials.drop2_valid]
        part = part.copy()
        part["attention_bin"] = part[column].clip(-8, 8).astype(int)
        # Standardize each bin to one common reward-gap distribution. Sparse bins
        # are omitted before defining support, not connected across missing bins.
        sizes = part.groupby("attention_bin").size()
        levels = sizes[sizes >= 20].index.to_list()
        if not levels:
            continue
        result, _ = standardized(
            part, "choose_left", "attention_bin", levels, ["side_reward_difference"]
        )
        output += [dict(**row, sequence=label, **metadata) for row in result]
    return output


def real_analysis(context, states, trials, visits, outputs, examples):
    meta = tags(context)
    condition = context["condition"]
    if condition == "c1":
        lengths = context["frame"].fixation_seq.map(len).to_numpy()
        distance = abs(lengths - np.median(lengths))
        row = context["frame"].iloc[
            np.random.default_rng(1234).choice(np.flatnonzero(distance == distance.min()))
        ]
        examples[context["monkey"]] = dict(
            trial_uid=int(row.trial_uid),
            node_values=list(map(int, row.node_values)),
            sequence=list(map(int, row.fixation_seq)),
            chosen_path=list(map(int, row.chosen_path)),
        )
    for depth in (1, 2, 3):
        part = visits.assign(indicator=(visits.depth == depth).astype(int))
        outputs["depth"] += simple_curve(part, "indicator", "step", range(1, 11), depth=depth, **meta)
    train = visits.loc[visits.trial_uid.isin(context["split"]["train"])]
    transitions = np.zeros((15, 14))
    np.add.at(transitions, (train.previous.to_numpy(), train.node.to_numpy() - 1), 1)
    total = transitions.sum(1, keepdims=True)
    transitions = np.divide(transitions, total, out=np.full_like(transitions, 1 / 14), where=total > 0)
    test = visits.loc[visits.trial_uid.isin(context["split"]["test"]) & visits.step.gt(1)]
    nodes = np.arange(1, 15)
    for relation in ("child", "parent", "sibling", "other"):
        expected, opportunities = [], []
        for previous in test.previous:
            relation_labels = np.where(
                PARENT[nodes] == previous,
                "child",
                np.where(
                    PARENT[previous] == nodes,
                    "parent",
                    np.where(PARENT[nodes] == PARENT[previous], "sibling", "other"),
                ),
            )
            possible = relation_labels == relation
            expected.append(transitions[previous, possible].sum())
            opportunities.append(possible.sum() / 14)
        for source, values in [
            ("Observed", (test.relation == relation).astype(float)),
            ("TRAIN transition", expected),
            ("Uniform targets", opportunities),
        ]:
            stat, _ = ratio(test, values)
            outputs["transitions"].append(dict(relation=relation, source=source, **stat, **meta))
    curves, effects = reward_curves(states, meta)
    outputs["reward"] += curves
    outputs["reward_effects"] += effects
    for t in range(0, int(trials.length.max()) + 1):
        risk = trials.loc[trials.length >= t]
        stat, _ = ratio(risk, (risk.length == t).astype(int))
        outputs["hazard"].append(dict(x=t, **stat, **meta))
    complete = states.loc[states.complete_paths.gt(0) & states.step.lt(30)]
    result, _ = standardized(
        complete, "stop", "complete_group", [0, 1, 2], ["step", "complete_paths", "last_node"]
    )
    outputs["completion"] += [dict(**r, **meta) for r in result]
    trials = trials.assign(gap_group=trials.gap.clip(upper=3).astype(int))
    for metric in ("length", "optimal", "optimal_chance"):
        outputs["difficulty"] += simple_curve(
            trials, metric, "gap_group", range(4), metric=metric, **meta
        )
    outputs["attention"] += attention_curve(trials, meta)
    # Revisit association: current-node reward and depth, exact t matched.
    revisit = states.loc[states.lag.notna() & states.step.gt(0)].copy()
    revisit["lag_group"] = np.select([revisit.lag <= 3, revisit.lag <= 6], [0, 1], 2)
    result, _ = standardized(revisit, "stop", "lag_group", [0, 1, 2], ["step", "depth", "last_value"])
    outputs["revisit"] += [dict(**r, **meta) for r in result]


def paired_effects(rows, trials, meta):
    output = []
    models = ["real", *VARIANTS]
    definitions = [
        (
            "descend_depth1",
            "descend",
            rows.loc[(rows.depth == 1) & rows["continue"].eq(1)],
            "reward_group",
            [0, 2],
            ["step", "last_node", "last_new"],
        ),
        (
            "descend_depth2",
            "descend",
            rows.loc[(rows.depth == 2) & rows["continue"].eq(1)],
            "reward_group",
            [0, 2],
            ["step", "last_node", "last_new"],
        ),
        (
            "completed_reward_stop",
            "stop",
            rows.loc[rows.complete_paths.gt(0) & rows.step.lt(30)],
            "complete_group",
            [0, 2],
            ["step", "complete_paths", "last_node"],
        ),
    ]
    att = trials.copy()
    att["side_group"] = np.sign(att.attention_imbalance).astype(int)
    definitions.append(
        ("attention_choice", "choose_left", att, "side_group", [-1, 1], ["side_reward_difference"])
    )
    for name, outcome, part, group, levels, strata in definitions:
        part = part.loc[part[group].isin(levels)].copy()
        part["cell"] = part.source + ":" + part[group].astype(str)
        cells = [f"{m}:{g}" for m in models for g in levels]
        results, boot = standardized(part, outcome, "cell", cells, strata)
        if not results:
            continue
        for j, model in enumerate(models):
            lower, upper = interval(boot[:, 2 * j + 1] - boot[:, 2 * j])
            output.append(
                dict(
                    effect=name,
                    model=model,
                    mean=results[2 * j + 1]["mean"] - results[2 * j]["mean"],
                    lower=lower,
                    upper=upper,
                    n_low=results[2 * j]["n"],
                    n_high=results[2 * j + 1]["n"],
                    real_coverage=results[2 * j]["real_coverage"],
                    strata=results[2 * j]["strata"],
                    **meta,
                )
            )
    return output
