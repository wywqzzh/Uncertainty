"""Forward-only diffusion filtering, reward-dependent drift and behavior."""

import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import t as student_t

from paper.figure5.temporal import fit_weights
from paper.figures2_6.common import (
    DATA,
    GEOMETRY,
    JOINT,
    SEEDS,
    SOURCES,
    VARIANTS,
    clusters,
    contexts,
    load,
    tags,
)
from uncertainty.data.datasets import DATASET_PATHS
from uncertainty.data.tensors import TrialTensors
from uncertainty.experiments.diffusion import condition_snapshot, load_model

OUT = DATA / "figure5"
METHOD = "forward-mechanism-drift-v2"


def tensors(frame, device):
    lengths = frame.fixation_seq.map(len).to_numpy()
    fixations = np.full((len(frame), int(lengths.max(initial=0))), -1)
    for i, sequence in enumerate(frame.fixation_seq):
        fixations[i, : len(sequence)] = sequence
    chosen = np.asarray(frame.chosen_path.tolist())
    choices = (chosen[:, None] == GEOMETRY.paths).all(-1).argmax(1)
    arrays = (np.asarray(frame.node_values.tolist()) - 1, fixations, lengths, choices)
    return TrialTensors(*(torch.as_tensor(a, dtype=torch.long, device=device) for a in arrays))


@torch.no_grad()
def forward_states(model, batch):
    """State at the START of each interval, conditional only on past survival.

    The final choices are not read. Lengths only mask padding and end processing;
    the same prefix has the same filtered state regardless of its later outcome.
    """
    beliefs = model.belief(batch.value_indices, batch.fixations, batch.lengths)
    scores = model.drifts(beliefs)
    previous = torch.cat((torch.zeros_like(scores[:, :1]), scores[:, :-1]), 1)
    drift = model.drift_from_scores(scores, previous)
    mean = torch.zeros_like(scores)
    hazard = torch.zeros_like(scores[..., 0])
    boundary, solver = model.boundary, model.race
    mass = torch.ones_like(drift[:, 0, :, None])
    hazard[:, 0] = solver.stop_logits(mass, drift[:, 0], boundary.expand_as(mass)).softmax(-1)[:, 1]
    mass = solver.transition(drift[:, 0], boundary.expand_as(drift[:, 0]))
    mass /= mass.sum(-1, keepdim=True)
    for step in range(1, scores.shape[1]):
        active = (batch.lengths >= step).nonzero().flatten()
        if not len(active):
            break
        mean[active, step] = (boundary - (mass[active] * solver.grid).sum(-1)) / boundary
        hazard[active, step] = solver.stop_logits(mass[active], drift[active, step], solver.grid).softmax(
            -1
        )[:, 1]
        continues = active[batch.lengths[active] > step]
        if len(continues):
            mass[continues] = solver.propagate(mass[continues], drift[continues, step])
    return dict(
        scores=scores.cpu().numpy(),
        drift=drift.cpu().numpy(),
        evidence=mean.cpu().numpy(),
        hazard=hazard.cpu().numpy(),
    )


def state_rows(frame, result, truncated, train_uids):
    lengths = frame.fixation_seq.map(len).to_numpy()
    index, step = np.where(np.arange(result["scores"].shape[1])[None] <= lengths[:, None])
    values = result["evidence"][index, step]
    order = np.argsort(values, axis=1)
    leader = order[:, -1]
    choices = (np.asarray(frame.chosen_path.tolist())[:, None] == GEOMETRY.paths).all(-1).argmax(1)
    return pd.DataFrame(
        dict(
            trial_uid=frame.trial_uid.to_numpy()[index],
            session_id=frame.session_id.astype(str).to_numpy()[index],
            step=step,
            maximum=values[np.arange(len(index)), leader],
            gap=values[np.arange(len(index)), leader] - values[np.arange(len(index)), order[:, -2]],
            leader=leader,
            leader_chosen=(leader == choices[index]).astype(int),
            stop=(step == lengths[index]).astype(int),
            censored=(step == lengths[index]) & truncated[index],
            hazard=result["hazard"][index, step],
            train=frame.trial_uid.isin(train_uids).to_numpy()[index],
        )
    )


def reward_drift_rows(frame, drift):
    """Actual post-visit drift, with path groups defined without final choice."""
    rows = []
    for i, trial in enumerate(frame.itertuples(index=False)):
        seen = set()
        for step, node in enumerate(trial.fixation_seq, start=1):
            member = (GEOMETRY.paths == node).any(-1)
            inside = drift[i, step, member].mean()
            outside = drift[i, step, ~member].mean()
            rows.append(
                dict(
                    trial_uid=trial.trial_uid,
                    session_id=str(trial.session_id),
                    step=step,
                    node=node,
                    reward=trial.node_values[node - 1],
                    new=node not in seen,
                    drift=float(inside - outside),
                    inside=float(inside),
                    outside=float(outside),
                )
            )
            seen.add(node)
    return pd.DataFrame(rows)


def replay(frame, model, truncated, train_uids, batch_size=256, *, collect_drifts=True):
    batch = tensors(frame, next(model.parameters()).device)
    states, drifts = [], []
    for start in range(0, len(frame), batch_size):
        stop = start + batch_size
        part = batch.select(slice(start, stop))
        part.fixations = part.fixations[:, : int(part.lengths.max())]
        output = forward_states(model, part)
        table = frame.iloc[start:stop]
        states.append(state_rows(table, output, truncated[start:stop], train_uids))
        if collect_drifts:
            drifts.append(reward_drift_rows(table, output["drift"]))
    return pd.concat(states, ignore_index=True), pd.concat(drifts, ignore_index=True) if drifts else None


def cluster_mean(part, outcome, weights=None, center=None):
    """A weighted mean with a cluster-influence t interval."""
    weights = np.ones(len(part)) if weights is None else np.asarray(weights)
    values = part[outcome].to_numpy(float)
    estimate = np.dot(weights, values) / weights.sum()
    codes, names = pd.factorize(clusters(part), sort=True)
    residual = values - (estimate if center is None else np.asarray(center))
    influence = np.bincount(codes, weights=weights * residual) / weights.sum()
    se = np.sqrt(np.dot(influence, influence) * len(names) / (len(names) - 1)) if len(names) > 1 else np.nan
    critical = student_t.ppf(0.975, len(names) - 1)
    return dict(
        mean=estimate,
        lower=estimate - critical * se,
        upper=estimate + critical * se,
        se=se,
        n=part.trial_uid.nunique(),
        events=len(part),
        clusters=len(names),
    )


def reward_drift_summary(events):
    """Node-standardized actual first-visit drift, six displayed rewards."""
    part = events.loc[events["new"]].copy()
    counts = part.groupby(["node", "reward"]).size().unstack(fill_value=0)
    nodes = counts.index[(counts > 0).all(1)]
    part = part.loc[part.node.isin(nodes)]
    output = []
    for reward, cells in part.groupby("reward"):
        counts = cells.node.value_counts()
        weight = cells.node.map(1 / counts).to_numpy()
        for metric in ("drift", "inside", "outside"):
            center = cells.groupby("node")[metric].transform("mean")
            output.append(
                dict(
                    reward=int(reward),
                    metric=metric,
                    nodes=len(nodes),
                    **cluster_mean(cells, metric, weight, center),
                )
            )
    return pd.DataFrame(output)


def competition_summary(states):
    """Bins are defined by observed TRAIN prefixes, never by terminal labels.

    Real/simulated conditional rates share bin edges. State composition can vary
    across bins; these are associations, not causal effects or calibration plots.
    """
    states = states.copy()
    states["censored_run"] = states.groupby(["source", "seed", "trial_uid"]).censored.transform("any")
    usable = states.loc[states.step.gt(0) & states.gap.gt(1e-9) & ~states.censored].copy()
    train = usable.loc[usable.source.eq("Observed") & usable.train]
    curves, edges_out = [], []
    for metric, feature, outcome in (("stopping", "maximum", "stop"), ("choice", "gap", "leader_chosen")):
        edges = np.unique(np.quantile(train[feature], np.linspace(0, 1, 7)))
        edges[0], edges[-1] = -np.inf, np.inf
        edges_out.append(dict(metric=metric, edges=edges.tolist()))
        part = usable if metric == "stopping" else usable.loc[~usable.censored_run]
        part = part.copy()
        part["bin"] = pd.cut(part[feature], edges, labels=False, include_lowest=True)
        for (source, group), part in part.groupby(["source", "bin"]):
            weights = np.ones(len(part)) if source == "Observed" else np.full(len(part), 1 / len(SEEDS))
            summary = cluster_mean(part, outcome, weights)
            curves.append(
                dict(
                    metric=metric,
                    source=source,
                    bin=int(group),
                    x=float(np.average(part[feature], weights=weights)),
                    **summary,
                )
            )
    return pd.DataFrame(curves), edges_out


def analyze_condition(context, variant, device):
    checkpoint = JOINT / context["group"] / variant / "joint_seed-1234.joblib"
    root = checkpoint.parent / "data" / context["dataset"]
    paths = [root / "simulation" / f"stochastic_maxfix-30_seed-{seed}.joblib" for seed in SEEDS]
    inputs = [*paths, *[p.with_name(f"adaptive_state_seed-{seed}.joblib") for p, seed in zip(paths, SEEDS)]]
    cache = OUT / "dynamics" / f"{context['dataset']}_{variant}.joblib"
    metadata = dict(
        method=METHOD,
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        temporal_sha256=hashlib.sha256(Path(__file__).with_name("temporal.py").read_bytes()).hexdigest(),
        dataset_sha256=SOURCES[str(DATASET_PATHS[context["dataset"]])],
        checkpoint_sha256=SOURCES[str(checkpoint)],
        source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
    )
    SOURCES.update(metadata["source_sha256"])
    if cache.exists():
        cached = joblib.load(cache)
        if cached["metadata"] == metadata:
            return cached
    started = time.monotonic()
    model, geometry, record = load_model(checkpoint, device)
    condition = record["config"]["model"]["joint_contrast"]["datasets"].index(context["dataset"])
    snapshot = condition_snapshot(model, record["config"], geometry, condition)
    frame = context["frame"]
    states, drifts = replay(frame, snapshot, np.zeros(len(frame), bool), context["split"]["train"])
    tables = [states.assign(source="Observed", seed=-1)]
    frames, censored = [], []
    for seed, path in zip(SEEDS, paths):
        generated = load(path)
        np.testing.assert_array_equal(generated.trial_uid, frame.trial_uid)
        np.testing.assert_array_equal(generated.node_values.to_list(), frame.node_values.to_list())
        simulation = load(path.with_name(f"adaptive_state_seed-{seed}.joblib"))
        truncated = simulation.truncated.copy()
        del simulation
        current, _ = replay(generated, snapshot, truncated, context["split"]["train"], collect_drifts=False)
        tables.append(current.assign(source="Simulated", seed=seed))
        frames.append(generated.loc[~truncated])
        censored.append(int(truncated.sum()))
    states = pd.concat(tables, ignore_index=True)
    curves, edges = competition_summary(states)
    simulated = pd.concat(frames, ignore_index=True)
    weights, kernel_audit = fit_weights(simulated, np.full(len(simulated), 1 / len(SEEDS)))
    output = dict(
        metadata=metadata,
        states=states,
        reward_drifts=drifts,
        reward_drift_summary=reward_drift_summary(drifts),
        competition=curves,
        bins=edges,
        temporal=weights,
        temporal_audit=kernel_audit,
        censored=censored,
    )
    cache.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(output, cache, compress=3)
    print(f"Forward analysis: {context['dataset']} {variant}, {time.monotonic()-started:.1f}s", flush=True)
    return output


def run(device="cuda"):
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    drifts, competition, temporal, diagnostics = [], [], [], []
    for context in contexts():
        table, audit = fit_weights(context["frame"])
        temporal.append(table.assign(source="Observed", model="observed", **tags(context)))
        diagnostics.append(dict(model="observed", temporal=audit, **tags(context)))
        for variant in VARIANTS:
            saved = analyze_condition(context, variant, device)
            meta = dict(model=variant, **tags(context))
            drifts.append(saved["reward_drift_summary"].assign(**meta))
            competition.append(saved["competition"].assign(**meta))
            temporal.append(saved["temporal"].assign(source="Simulated", **meta))
            diagnostics.append(
                dict(
                    temporal=saved["temporal_audit"], censored=saved["censored"], bins=saved["bins"], **meta
                )
            )
    for name, pieces in (("reward_drift", drifts), ("competition", competition), ("temporal", temporal)):
        pd.concat(pieces, ignore_index=True).to_csv(OUT / f"evidence_{name}.csv", index=False)
    for path, digest in SOURCES.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    settings = dict(
        method=METHOD,
        scope="All legal tasks, including TRAIN; descriptive analysis.",
        state="Forward E[E_t | past visits and survival to t]; no final T, choice or future visits in state.",
        reward_drift="Actual v_t=s_t-rho*s_(t-1) after first visits; mean over paths containing the node minus other paths. Six displayed rewards; equal weight to nodes supported at all six levels.",
        reward_drift_error="Node-standardized weighted mean; session-cluster influence t95 CI, task clusters for one session.",
        reward_drift_caution="Includes history subtraction, peripheral updates and both mean/entropy changes; a relative drift, not absolute positive drift or a causal reward effect.",
        temporal="Five recent visits, reward-3.5 on first visits; path-membership controls and older history nuisance terms.",
        temporal_error="Conditional multinomial logit, fixed ridge=1, session-cluster sandwich t95 CI; seeds nested in task.",
        temporal_caution="Retrospective descriptive associations; endogenous gaze and stopping prevent a causal memory-kernel interpretation.",
        competition="Six quantile bins from observed TRAIN prefixes, same edges for real/sim; interval-start state, t>0, ties excluded.",
        competition_error="Session-cluster influence t95 CI; repeated states and seeds retain original task/session IDs.",
        no_refit="Only descriptive regressions fitted; original DDM parameters and saved simulations unchanged.",
        sources=SOURCES,
        diagnostics=diagnostics,
        sources_verified_unchanged=True,
    )
    (OUT / "evidence_dynamics_sources.json").write_text(json.dumps(settings, indent=2) + "\n")
