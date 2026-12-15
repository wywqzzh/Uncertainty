#!/usr/bin/env python
"""Figure 4: observable behavior on matched TEST tasks and saved free simulations."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from analysis.behavior.observable import event_tables
from paper.figure1.analyze import trial_metrics
from paper.figures2_6.common import (
    DATA,
    GEOMETRY,
    JOINT,
    NON_DDM,
    PARENT,
    SEEDS,
    SOURCES,
    VARIANTS,
    clusters,
    contexts,
    interval,
    load,
    ratio,
    tags,
)
from paper.figures2_6.generation import count_distribution
from uncertainty.experiments.artifacts import DATA_DIR, fit_path, simulation_path

OUT = DATA / "figure4"
MODELS = (*VARIANTS, NON_DDM)
SOURCES_ORDER = ("real", *MODELS)


def bootstrap_pvalue(samples):
    """Two-sided inversion of percentile intervals, with conservative MC tails."""
    finite = np.asarray(samples)[np.isfinite(samples)]
    if not len(finite):
        return np.nan
    tail = min(np.count_nonzero(finite <= 0), np.count_nonzero(finite >= 0))
    return min(1.0, 2 * (tail + 1) / (len(finite) + 1))


def correct_residual_tests(rows):
    """One Holm family across both monkeys/models and all displayed reward cells."""
    rows = rows.copy()
    rows["included"] = rows.n.ge(20) & rows.p_value.notna()
    selected = rows.loc[rows.included, "p_value"]
    rows["p_holm"] = np.nan
    rows.loc[rows.included, "p_holm"] = multipletests(selected, method="holm")[1]
    rows["significant"] = rows.p_holm.lt(0.05)
    rows["family_size"] = len(selected)
    return rows


def observable_tables(frame, source, seed=-1, truncated=None):
    """Only rewards, visits, topology and choices enter these summaries."""
    states, _ = event_tables(frame, source)
    trials = trial_metrics(frame).rename(columns={"optimal": "top1"})
    if truncated is None:
        truncated = np.zeros(len(frame), dtype=bool)
    trials = trials.assign(source=source, seed=seed, truncated=truncated)
    weight = 1 / len(SEEDS) if source in VARIANTS else 1.0
    trials["weight"] = weight
    states["weight"] = weight
    states["seed"] = seed
    # Fig.2 uses direct children, rather than all descendants of a node.
    down, side_coverage = [], []
    for row in frame.itertuples(index=False):
        sequence = np.asarray(row.fixation_seq, dtype=int)
        visited = set()
        for step in range(len(sequence) + 1):
            if step == 0:
                down.append(np.nan)
                side_coverage.append(0)
                continue
            current = sequence[step - 1]
            visited.add(current)
            side_coverage.append(sum(GEOMETRY.side[n] == GEOMETRY.side[current] for n in visited))
            down.append(float(PARENT[sequence[step]] == current) if step < len(sequence) else np.nan)
    states["down"] = down
    states["side_coverage"] = side_coverage
    censored = set(trials.loc[trials.truncated, "trial_uid"])
    states["censored_terminal"] = states.trial_uid.isin(censored) & states.stop.eq(1)
    return states, trials


def coverage_curve(states, max_step=15, draws=2000):
    """Each source has its own risk set T >= k; no observed length is imposed."""
    output = []
    for source in SOURCES_ORDER:
        selected = states.loc[states.source.eq(source)]
        for step, part in selected.loc[selected.step.between(1, max_step)].groupby("step"):
            stats, _ = ratio(part, part.weight * part.unique_nodes, part.weight, draws=draws)
            stats.update(n=part.trial_uid.nunique(), events=len(part))
            output.append(dict(source=source, x=int(step), **stats))
    return output


def matched_curve(rows, outcome, group, levels, strata, draws=2000, *, differences=False, test_draws=0):
    """Match all source/group cells, using real-state target weights only.

    Seed repeats retain weight 1/3 and their original task/session identity.
    Unsupported strata are pruned before bootstrap allocation. A resample may
    lose further strata, jointly for every source and reward level.
    Differences subtract real minus model within each paired bootstrap draw.
    """
    part = rows.dropna(subset=[outcome, group, *strata]).copy()
    part = part.loc[part[group].isin(levels)].copy()
    cells = [(source, level) for source in SOURCES_ORDER for level in levels]
    output_cells = [(source, level) for source in MODELS for level in levels] if differences else cells
    codes, names = pd.factorize(pd.MultiIndex.from_frame(part[strata]), sort=True)
    cell_index = {cell: i for i, cell in enumerate(cells)}
    groups = np.array([cell_index[(s, g)] for s, g in zip(part.source, part[group])], dtype=int)
    counts = np.zeros((len(names), len(cells)))
    np.add.at(counts, (codes, groups), part.weight)
    common = (counts > 0).all(axis=1)
    real_events = float(part.loc[part.source.eq("real"), "weight"].sum())
    keep = common[codes]
    supported = part.loc[keep].copy()
    target = np.zeros(len(names))
    actual = part.source.eq("real").to_numpy()
    np.add.at(target, codes[actual], part.weight.to_numpy()[actual])
    weights = target * common
    if weights.sum():
        weights /= weights.sum()
    support = [
        dict(**dict(zip(strata, key)), target_weight=float(weights[i]), real_events=float(target[i]))
        for i, key in enumerate(names)
        if common[i]
    ]
    output = []
    retained = float(supported.loc[supported.source.eq("real"), "weight"].sum())
    if supported.empty:
        for source, level in output_cells:
            output.append(
                dict(
                    source=source,
                    x=level,
                    mean=np.nan,
                    lower=np.nan,
                    upper=np.nan,
                    n=0,
                    events=0.0,
                    strata=0,
                    real_coverage=0.0,
                    bootstrap_valid=0,
                )
            )
        return output, support

    group_codes = groups[keep]
    stratum_codes, stratum_names = pd.factorize(pd.MultiIndex.from_frame(supported[strata]), sort=True)
    cluster_codes, cluster_names = pd.factorize(clusters(supported), sort=True)
    shape = (len(cluster_names), len(stratum_names), len(cells))
    sums, counts = np.zeros(shape), np.zeros(shape)
    index = (cluster_codes, stratum_codes, group_codes)
    np.add.at(counts, index, supported.weight)
    np.add.at(sums, index, supported.weight * supported[outcome])
    actual = supported.source.eq("real").to_numpy()
    target = np.zeros(shape[:2])
    np.add.at(target, (cluster_codes[actual], stratum_codes[actual]), supported.weight.to_numpy()[actual])

    def estimate(s, n, real):
        w = real * (n > 0).all(-1)
        total = w.sum(-1, keepdims=True)
        w = np.divide(w, total, out=np.zeros_like(w), where=total > 0)
        means = np.divide(s, n, out=np.zeros_like(s), where=n > 0)
        return np.where(total > 0, (w[..., None] * means).sum(-2), np.nan)

    point = estimate(sums.sum(0), counts.sum(0), target.sum(0))
    total_draws = max(draws, test_draws)
    resamples = np.random.default_rng(1234).multinomial(
        len(cluster_names),
        np.full(len(cluster_names), 1 / len(cluster_names)),
        total_draws,
    )
    boot = np.empty((total_draws, len(cells)))
    for start in range(0, total_draws, 50):
        w = resamples[start : start + 50]
        boot[start : start + len(w)] = estimate(
            np.einsum("bs,skg->bkg", w, sums),
            np.einsum("bs,skg->bkg", w, counts),
            w @ target,
        )
    for source, level in output_cells:
        j = cell_index[(source, level)]
        cell = supported.loc[(supported.source == source) & (supported[group] == level)]
        mean, samples = point[j], boot[:, j]
        n = cell.trial_uid.nunique()
        details = {}
        if differences:
            real_index = cell_index[("real", level)]
            actual = supported.loc[supported.source.eq("real") & supported[group].eq(level)]
            mean = point[real_index] - point[j]
            samples = boot[:, real_index] - boot[:, j]
            details = dict(
                n_real=actual.trial_uid.nunique(),
                n_model=n,
                real_mean=float(point[real_index]),
                model_mean=float(point[j]),
            )
            n = min(details["n_real"], details["n_model"])
            if test_draws:
                details.update(
                    p_value=bootstrap_pvalue(samples[:test_draws]),
                    p_bootstrap_valid=int(np.isfinite(samples[:test_draws]).sum()),
                )
        low, high = interval(samples[:draws])
        output.append(
            dict(
                source=source,
                x=level,
                mean=float(mean),
                lower=low,
                upper=high,
                n=n,
                events=float(cell.weight.sum()),
                strata=len(stratum_names),
                real_coverage=retained / real_events,
                bootstrap_valid=int(np.isfinite(samples[:draws]).sum()),
                **details,
            )
        )
    return output, support


def conditional_curves(states, draws=2000, *, differences=False, test_draws=0, reward_only=False):
    curves, support = [], []
    searching = states.loc[states["continue"].eq(1) & states.step.between(1, 29)]
    for metric, outcome, depth in (
        ("root_down", "down", 1),
        ("middle_down", "down", 2),
        ("cross_side", "switch_side", 0),
    ):
        rows = searching if depth == 0 else searching.loc[searching.depth.eq(depth)]
        points, cells = matched_curve(
            rows,
            outcome,
            "last_value",
            list(range(1, 7)),
            ["step", "last_node", "last_new", "side_coverage"],
            draws,
            differences=differences,
            test_draws=test_draws,
        )
        curves += [dict(metric=metric, **point) for point in points]
        support += [dict(metric=metric, **cell) for cell in cells]
    if reward_only:
        return curves, support
    rows = states.loc[states.complete_paths.gt(0) & states.step.lt(30) & ~states.censored_terminal].copy()
    rows["reward_group"] = np.select(
        [rows.best_complete_reward <= 7, rows.best_complete_reward <= 10],
        [0, 1],
        2,
    )
    points, cells = matched_curve(
        rows,
        "stop",
        "reward_group",
        [0, 1, 2],
        ["step", "complete_paths", "last_node"],
        draws,
        differences=differences,
    )
    curves += [dict(metric="path_reward_stop", **point) for point in points]
    support += [dict(metric="path_reward_stop", **cell) for cell in cells]
    return curves, support


def reward_residual_dataset(part, draws, test_draws):
    meta = part[["monkey", "condition", "dataset"]].iloc[0].to_dict()
    rows, _ = conditional_curves(part, draws, differences=True, test_draws=test_draws, reward_only=True)
    return [dict(**row, **meta) for row in rows]


def run_reward_residuals(test_draws=100000):
    """Add paired reward-guidance residuals from the saved paper state table."""
    path = OUT / "freerun_state_metrics.csv"
    state_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    states = pd.read_csv(path, dtype={"session_id": str}, low_memory=False)
    settings = json.loads((OUT / "freerun_sources.json").read_text())
    original = pd.read_csv(OUT / "freerun_conditional.csv")
    estimates = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        pending = {
            pool.submit(reward_residual_dataset, part, settings["draws"], test_draws): dataset
            for dataset, part in states.groupby("dataset", sort=False)
        }
        for future in as_completed(pending):
            estimates.extend(future.result())
            print("Paired reward tests complete:", pending[future], flush=True)
    output = pd.DataFrame(estimates).sort_values(["monkey", "dataset", "metric", "source", "x"])
    for row in output.itertuples(index=False):
        saved = original.loc[
            original.dataset.eq(row.dataset) & original.metric.eq(row.metric) & original.x.eq(row.x)
        ].set_index("source")
        np.testing.assert_allclose(row.real_mean, saved.loc["real", "mean"], atol=1e-14, rtol=0)
        np.testing.assert_allclose(row.model_mean, saved.loc[row.source, "mean"], atol=1e-14, rtol=0)
    output = correct_residual_tests(output)
    output.to_csv(OUT / "freerun_reward_residuals.csv", index=False)
    (OUT / "freerun_reward_residuals_inference.json").write_text(
        json.dumps(
            dict(
                source=str(path),
                sha256=state_hash,
                draws=settings["draws"],
                test_draws=test_draws,
                seed=1234,
                estimate="Matched real probability minus matched model probability; stored in probability units.",
                interval="Pointwise 95% percentile interval of differences within paired cluster bootstrap draws.",
                pairing="Original task/session identity; three DDM seeds or one non-DDM seed nested in task; source histories need not match.",
                standardization="Same joint six-reward support and real-state target weights as main panel c.",
                test="H0: matched real-minus-model probability=0; two-sided inversion of paired percentile-bootstrap intervals.",
                p_value="min(1, 2*(1+min(count(delta_boot<=0),count(delta_boot>=0)))/(B_valid+1)); zero ties in both tails.",
                multiplicity="One Holm family over all displayed monkey x condition x metric x reward x model cells.",
                family_size=int(output.included.sum()),
                significant=int(output.significant.sum()),
                raw_p_below_005=int((output.included & output.p_value.lt(0.05)).sum()),
                resolution=2 / (test_draws + 1),
                display="Percentage points, min(real matched tasks, model matched tasks)>=20; stars only for Holm P<.05.",
                limitations="Approximate conditional bootstrap inference; fixed fitted parameters, few sessions, no equivalence or population claim.",
                method_reference="https://www.stat.umn.edu/geyer/f07/5601/examp/tests.html#percentile-intervals",
                scope="Complete free simulations; not a length-conditioned comparison against the Figure 2 baseline.",
            ),
            indent=2,
        )
        + "\n"
    )
    print(f"Paired reward residuals complete: {len(output)} points.", flush=True)


def quality_summary(trials, draws=2000):
    """Average repeats within task before comparing choice quality with real data."""
    output = []
    for source, part in trials.groupby("source", sort=False):
        task = part.groupby(["trial_uid", "session_id"], as_index=False)[["top1", "top2"]].mean()
        for metric in ("top1", "top2"):
            stats, _ = ratio(task, task[metric], draws=draws)
            output.append(dict(source=source, metric=metric, **stats))
    return output


def analyze_context(context, draws):
    meta = tags(context)
    full = context["frame"]
    frame = full.loc[full.trial_uid.isin(context["split"]["test"])].copy()
    assert len(frame) == len(context["split"]["test"])
    states, trials = observable_tables(frame, "real")
    state_parts, trial_parts = [states], [trials]
    counts, distances, audit = [], [], []
    real_length = frame.fixation_seq.map(len).to_numpy()
    for model in MODELS:
        lengths = []
        seeds = (1234,) if model == NON_DDM else SEEDS
        if model == NON_DDM:
            record = load(fit_path(DATA_DIR, context["dataset"]))
            assert record["split"] == context["split"]
        for seed in seeds:
            if model == NON_DDM:
                simulation = load(simulation_path(DATA_DIR, context["dataset"], seed=seed))
            else:
                root = JOINT / context["group"] / model / "data" / context["dataset"] / "simulation"
                simulation = load(root / f"stochastic_maxfix-30_seed-{seed}.joblib")
            np.testing.assert_array_equal(simulation.trial_uid, full.trial_uid)
            keep = simulation.trial_uid.isin(frame.trial_uid).to_numpy()
            generated = simulation.loc[keep].copy()
            np.testing.assert_array_equal(generated.trial_uid, frame.trial_uid)
            np.testing.assert_array_equal(np.stack(generated.node_values), np.stack(frame.node_values))
            if model == NON_DDM:
                # Baseline simulation checks the cap before its STOP draw.
                truncated = generated.fixation_seq.map(len).ge(30).to_numpy()
            else:
                saved = load(root / f"adaptive_state_seed-{seed}.joblib")
                truncated = np.asarray(saved.truncated)[keep]
                del saved
            states, trials = observable_tables(generated, model, seed, truncated)
            state_parts.append(states)
            trial_parts.append(trials)
            lengths.append(trials.length.to_numpy())
            audit.append(
                dict(
                    source=model,
                    seed=seed,
                    trials=len(trials),
                    fixations=int(trials.length.sum()),
                    truncated=int(truncated.sum()),
                    **meta,
                )
            )
        simulated = np.array(lengths).T
        bins, pr, ps, br, bs, w1, bw = count_distribution(frame, real_length, simulated)
        for source, mean, boot in (("real", pr, br), (model, ps, bs)):
            if source == "real" and model != "forgetting":
                continue
            low, high = np.quantile(boot, [0.025, 0.975], axis=0)
            counts += [
                dict(source=source, x=int(x), mean=p, lower=lo, upper=hi, n=len(frame), **meta)
                for x, p, lo, hi in zip(bins, mean, low, high)
            ]
        low, high = interval(bw)
        distances.append(dict(source=model, metric="wasserstein", mean=w1, lower=low, upper=high, **meta))
        for metric, values in (
            ("mean_count_difference", simulated.mean(1) - real_length),
            ("tail_ge12_difference", (simulated >= 12).mean(1) - (real_length >= 12)),
        ):
            stats, _ = ratio(frame, values, draws=draws)
            distances.append(dict(source=model, metric=metric, **stats, **meta))
    joined = pd.concat(state_parts, ignore_index=True)
    trials = pd.concat(trial_parts, ignore_index=True)
    audit.append(
        dict(
            source="real", seed=-1, trials=len(frame), fixations=int(real_length.sum()), truncated=0, **meta
        )
    )
    curves, support = conditional_curves(joined, draws)
    return dict(
        counts=counts,
        distances=distances,
        audit=audit,
        coverage=[dict(**row, **meta) for row in coverage_curve(joined, draws=draws)],
        conditional=[dict(**row, **meta) for row in curves],
        support=[dict(**row, **meta) for row in support],
        quality=[dict(**row, **meta) for row in quality_summary(trials, draws)],
        trial_metrics=trials.assign(**meta),
        state_metrics=joined.assign(**meta),
    )


def run(draws=2000):
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for context in contexts():
        print("Free-running behavior:", context["dataset"], flush=True)
        results.append(analyze_context(context, draws))
    for name in results[0]:
        parts = [result[name] for result in results]
        rows = (
            pd.concat(parts, ignore_index=True)
            if isinstance(parts[0], pd.DataFrame)
            else pd.DataFrame(
                [row for part in parts for row in part],
            )
        )
        rows.to_csv(OUT / f"freerun_{name}.csv", index=False)
    metadata = dict(
        sources=dict(SOURCES),
        models=list(MODELS),
        seeds=list(SEEDS),
        subset="test",
        simulation_seeds={**{v: list(SEEDS) for v in VARIANTS}, NON_DDM: [1234]},
        model_scope="DDM parameters shared across five conditions; non-DDM fitted separately per condition. Not an isolated diffusion ablation.",
        draws=draws,
        count_draws=2000,
        bootstrap_seed=1234,
        rule="Read-only saved free simulations; no refit, new simulation or model selection.",
        standardization="Joint common support; target weights from real states; no extrapolation.",
        uncertainty="Paired session bootstrap; task bootstrap for a single stored session; repeats nested in task.",
        coverage="Own T>=k risk set per source; not forced to the observed length; show n>=20.",
        stopping="Only full paths already visited, t<30; forced terminal at cap is not autonomous STOP.",
        quality="Highest and second-highest reward including ties; not prediction of the observed choice.",
    )
    (OUT / "freerun_sources.json").write_text(json.dumps(metadata, indent=2) + "\n")
    run_reward_residuals()
    print("Figure 4 source tables complete.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument(
        "--reward-residuals-only",
        action="store_true",
        help="Read saved paper states; add paired residuals without reloading fits or simulations.",
    )
    args = parser.parse_args()
    if args.reward_residuals_only:
        run_reward_residuals()
    else:
        run(args.bootstrap)
