#!/usr/bin/env python
"""Compare transition, non-DDM and joint DDM exploration on the same TEST tasks."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from paper.figure2.analyze import MOTIFS, adjust_tests, motif_presence
from paper.figure3.analyze import non_ddm_prediction
from paper.figure6.simulation import sample_fixations, sequence_statistics, task_uniforms
from paper.figure6.statistics import (
    MODELS,
    bootstrap_design,
    coverage_samples,
    motif_residuals,
    motif_samples,
    paired_gains,
    pattern_deviation,
    prediction_samples,
    reward_samples,
    search_residuals,
    summaries,
    switch_samples,
)
from paper.figures2_6.common import (
    DATA,
    GEOMETRY,
    JOINT,
    NON_DDM,
    PARENT,
    SOURCES,
    VARIANTS,
    contexts,
    interval,
    load,
    tags,
)
from uncertainty.experiments.artifacts import DATA_DIR, fit_path
from uncertainty.experiments.diffusion import condition_snapshot, load_model
from uncertainty.training.checkpoint import load_fitted_model

OUT = DATA / "figure6"
SCHEMA = "paper-length-matched-exploration-v1"
REWARD_METRICS = (("root_down", 1, "down"), ("middle_down", 2, "down"), ("cross_side", 0, "cross"))


def csv(path):
    SOURCES[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return pd.read_csv(path, dtype={"session_id": str})


def fixed_simulation(context, test, variant, repeats, seed, device, batch_size):
    if variant == NON_DDM:
        checkpoint = fit_path(DATA_DIR, context["dataset"])
    else:
        checkpoint = JOINT / context["group"] / variant / "joint_seed-1234.joblib"
    metadata = dict(
        schema=SCHEMA,
        dataset=context["dataset"],
        model=variant,
        checkpoint_sha256=SOURCES[str(checkpoint)],
        repeats=repeats,
        seed=seed,
        code_sha256=hashlib.sha256(Path(__file__).with_name("simulation.py").read_bytes()).hexdigest(),
        task_sha256=hashlib.sha256(
            joblib.hash(
                (
                    test.trial_uid.tolist(),
                    test.node_values.tolist(),
                    test.fixation_seq.map(len).tolist(),
                    test.fixation_seq.map(lambda s: s[0] if len(s) else 0).tolist(),
                )
            ).encode()
        ).hexdigest(),
    )
    path = OUT / "simulation" / f"{context['dataset']}_{variant}.joblib"
    if path.exists():
        saved = joblib.load(path)
        if saved["metadata"] == metadata:
            return saved["fixation_seq"]
    if variant == NON_DDM:
        snapshot, geometry, record = load_fitted_model(checkpoint, device)
    else:
        model, geometry, record = load_model(checkpoint, device)
        condition = record["config"]["model"]["joint_contrast"]["datasets"].index(context["dataset"])
        snapshot = condition_snapshot(model, record["config"], geometry, condition)
    sequence = sample_fixations(
        snapshot, test, context["dataset"], repeats=repeats, seed=seed, batch_size=batch_size
    )
    lengths = test.fixation_seq.map(len).to_numpy()
    active = np.arange(sequence.shape[-1])[None, None] < lengths[:, None, None]
    assert np.all((sequence >= 1) & (sequence <= 14) | ~active)
    assert np.all(sequence[np.broadcast_to(~active, sequence.shape)] == 0)
    for i in np.flatnonzero(lengths > 0):
        np.testing.assert_array_equal(sequence[i, :, 0], test.fixation_seq.iloc[i][0])
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        dict(
            metadata=metadata,
            trial_uid=test.trial_uid.to_numpy(),
            node_values=np.asarray(test.node_values.tolist()),
            lengths=lengths,
            fixation_seq=sequence,
            protocol="Given real first node and T; STOP/choice disabled; not the full agent conditional on T.",
            axis_order="trial, repeat, visit",
            padding=0,
        ),
        path,
        compress=3,
    )
    return sequence


def prediction_rows(test, probabilities):
    """Teacher-forced targets 2..T; neither the given start nor padding is scored."""
    losses, hits, events = np.zeros(len(test)), np.zeros(len(test)), np.zeros(len(test), dtype=int)
    for i, sequence in enumerate(test.fixation_seq):
        target = np.asarray(sequence[1:], dtype=int) - 1
        p = probabilities[i, 1 : len(sequence)]
        events[i] = len(target)
        losses[i] = -np.log(p[np.arange(len(target)), target]).sum()
        hits[i] = (p.argmax(-1) == target).sum()
    return losses, hits, events


def reward_predictions(states, test, probabilities):
    """Probabilities of direct-child/cross-side actions at the same real states."""
    index = pd.Series(np.arange(len(test)), index=test.trial_uid)
    trial = states.trial_uid.map(index).to_numpy()
    step = states.step.to_numpy(int)
    node = states.node.to_numpy(int)
    p = probabilities[trial, step]
    child = PARENT[1:][None] == node[:, None]
    other_side = GEOMETRY.side[1:][None] != GEOMETRY.side[node, None]
    return dict(down=(p * child).sum(1), cross=(p * other_side).sum(1))


def curve_rows(values, x, n, metric, sources, **details):
    output = []
    for k, point in enumerate(x):
        for j, source in enumerate(sources):
            low, high = interval(values[1:, k, j])
            output.append(
                dict(
                    metric=metric,
                    x=point,
                    source=source,
                    mean=values[0, k, j],
                    lower=low,
                    upper=high,
                    n=int(n[k]),
                    **details,
                )
            )
    return output


def analyze_context(context, device, draws, seed, batch_size):
    started = time.monotonic()
    meta = tags(context)
    test = (
        context["frame"]
        .loc[context["frame"].trial_uid.isin(context["split"]["test"])]
        .reset_index(drop=True)
    )
    base = DATA / "figure2/transition" / context["dataset"]
    record = load(base / "model.joblib")
    assert record["schema"] == "first-order-fixation-transition-v1"
    assert record["split"] == context["split"]
    assert set(record["fit_trial_uids"]) == set(context["split"]["train"])
    simulation = load(base / "simulation.joblib")
    assert simulation["seed"] == seed
    np.testing.assert_array_equal(simulation["trial_uid"], test.trial_uid)
    np.testing.assert_array_equal(simulation["lengths"], test.fixation_seq.map(len))
    np.testing.assert_array_equal(simulation["node_values"], test.node_values.tolist())
    baseline = csv(base / "test_predictions.csv").set_index("trial_uid").reindex(test.trial_uid)
    states = csv(base / "states.csv")
    samples = {"transition": simulation["fixation_seq"]}
    losses, hits, predictions = {}, {}, {}
    losses["transition"] = baseline.nll.fillna(0).to_numpy()
    hits["transition"] = baseline.hits.fillna(0).to_numpy()
    lengths = test.fixation_seq.map(len).to_numpy()
    events = np.maximum(lengths - 1, 0)
    np.testing.assert_array_equal(baseline.events.fillna(0), events)
    baseline_record, baseline_prediction = non_ddm_prediction(context, test)
    for variant in (*VARIANTS, NON_DDM):
        if variant == NON_DDM:
            prediction = baseline_prediction
            saved = baseline_record["test"]
        else:
            prediction = load(
                JOINT / context["group"] / variant / "data" / context["dataset"] / "test_prediction.joblib"
            )
            saved = context["records"][variant]["test"]["conditions"][context["dataset"]]
        probabilities = prediction.fixation_probabilities
        losses[variant], hits[variant], count = prediction_rows(test, probabilities)
        np.testing.assert_array_equal(count, events)
        nonempty = np.flatnonzero(lengths > 0)
        first = np.array([test.fixation_seq.iloc[i][0] - 1 for i in nonempty])
        first_loss = -np.log(probabilities[nonempty, 0, first]).sum()
        np.testing.assert_allclose(
            losses[variant].sum() + first_loss, saved["fixation_nll_mean"] * lengths.sum(), rtol=1e-10
        )
        predictions[variant] = reward_predictions(states, test, probabilities)
        for outcome in ("down", "cross"):
            states[variant + "_" + outcome] = predictions[variant][outcome]
        samples[variant] = fixed_simulation(
            context, test, variant, simulation["repeats"], seed, device, batch_size
        )
        for i in np.flatnonzero(lengths >= 2):
            u = task_uniforms(
                context["dataset"], test.trial_uid.iloc[i], lengths[i], simulation["repeats"], seed
            )
            cdf = probabilities[i, 1].cumsum()
            cdf[-1] = 1.0
            expected = (u[:, :1] >= cdf).sum(-1) + 1
            np.testing.assert_array_equal(samples[variant][i, :, 1], expected)
    code, weight = bootstrap_design(test, draws, seed)
    nll, top1 = prediction_samples(
        np.stack([losses[m] for m in MODELS], -1),
        np.stack([hits[m] for m in MODELS], -1),
        events,
        code,
        weight,
    )
    summary = summaries(nll, "fixation_nll", int((events > 0).sum()), events=int(events.sum()))
    summary += summaries(top1, "fixation_top1", int((events > 0).sum()), events=int(events.sum()))
    gain = paired_gains(nll, "fixation_nll", int((events > 0).sum()))
    trials, curves, sequence_records = [], [], []
    cover, motifs = {}, {}
    for model in MODELS:
        real_coverage, cover[model], real_motifs, motifs[model] = sequence_statistics(
            test, samples[model], motif_presence
        )
        trials.append(
            test[["trial_uid", "session_id"]].assign(
                model=model, length=lengths, events=events, nll=losses[model], hits=hits[model]
            )
        )
        sequence_records.append(dict(model=model, coverage=cover[model], motifs=motifs[model]))
    canonical_coverage = csv(base / "trajectory_trials.csv")
    i, step = np.where(np.isfinite(real_coverage))
    np.testing.assert_array_equal(canonical_coverage.trial_uid, test.trial_uid.to_numpy()[i])
    np.testing.assert_array_equal(canonical_coverage.step, step + 1)
    np.testing.assert_allclose(canonical_coverage.unique_real, real_coverage[i, step])
    np.testing.assert_allclose(canonical_coverage.unique_model, cover["transition"][i, step])
    canonical_motifs = csv(base / "motif_trials.csv")
    eligible = lengths >= 3
    expected_motifs = canonical_motifs.loc[canonical_motifs.length.ge(3)].pivot(
        index="trial_uid", columns="metric", values="model"
    )
    np.testing.assert_allclose(
        expected_motifs.reindex(test.trial_uid[eligible])[list(MOTIFS)], motifs["transition"][eligible]
    )
    coverage_error, coverage_curves, steps, support = coverage_samples(
        real_coverage, np.stack([cover[m] for m in MODELS], -1), code, weight
    )
    summary += summaries(
        coverage_error, "coverage_mae", int(test.fixation_seq.map(len).ge(2).sum()), points=len(steps)
    )
    gain += paired_gains(coverage_error, "coverage_mae", int(test.fixation_seq.map(len).ge(2).sum()))
    curves += curve_rows(coverage_curves, steps, support, "coverage", ("real", *MODELS))
    motif_error, motif_curves, motif_n = motif_samples(
        real_motifs, np.stack([motifs[m] for m in MODELS], -1), code, weight
    )
    summary += summaries(motif_error, "motif_rmse", motif_n, points=len(MOTIFS))
    gain += paired_gains(motif_error, "motif_rmse", motif_n)
    curves += curve_rows(motif_curves, MOTIFS, np.full(6, motif_n), "motif", ("real", *MODELS))
    behavior = curve_rows(
        pattern_deviation(motif_curves), MOTIFS, np.full(6, motif_n), "pattern_deviation", MODELS
    )
    row_index = pd.Series(np.arange(len(test)), index=test.trial_uid)
    state_codes = code[states.trial_uid.map(row_index).to_numpy()]
    switches, levels, counts, events = switch_samples(states, state_codes, weight)
    switch_rows = curve_rows(switches, levels, counts, "switch_by_coverage", ("real", *MODELS))
    for row in switch_rows:
        row["events"] = events[levels.index(row["x"])]
    behavior += switch_rows
    support_rows = []
    for metric, depth, outcome in REWARD_METRICS:
        select = np.ones(len(states), bool) if depth == 0 else states.depth.eq(depth).to_numpy()
        rows = states.loc[select].copy()
        rows["outcome"] = rows[outcome]
        rows["transition"] = rows["p_" + outcome]
        for variant in (*VARIANTS, NON_DDM):
            rows[variant] = predictions[variant][outcome][select]
        error, points, counts, detail = reward_samples(rows, state_codes[select], weight)
        summary += summaries(error, metric, **detail)
        gain += paired_gains(error, metric, **detail)
        curves += curve_rows(
            points,
            range(1, 7),
            counts,
            metric,
            ("real", *MODELS),
            **{k: v for k, v in detail.items() if k != "n"},
        )
        support_rows.append(dict(metric=metric, **detail))
    output = dict(
        summary=pd.DataFrame(summary),
        gains=pd.DataFrame(gain),
        curves=pd.DataFrame(curves),
        behavior=pd.DataFrame(behavior),
        search=search_residuals(real_coverage, cover, states),
        trials=pd.concat(trials, ignore_index=True),
        support=pd.DataFrame(support_rows),
        task_sequences=dict(
            trial_uid=test.trial_uid.to_numpy(),
            session_id=test.session_id.astype(str).tolist(),
            lengths=test.fixation_seq.map(len).to_numpy(),
            real_coverage=real_coverage,
            real_motifs=real_motifs,
            models=sequence_records,
        ),
        test_trials=len(test),
        repeats=simulation["repeats"],
        non_ddm_parameters=baseline_record["parameter_count"],
    )
    destination = OUT / "comparison" / context["dataset"]
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("summary", "gains", "curves", "trials", "support", "behavior", "search"):
        output[name].assign(**meta).to_csv(destination / f"{name}.csv", index=False)
    states.assign(**meta).to_csv(destination / "reward_states.csv", index=False)
    joblib.dump(output["task_sequences"], destination / "sequence_statistics.joblib", compress=3)
    print(
        f"{context['dataset']}: {len(test)} TEST tasks, {simulation['repeats']} repeats, {time.monotonic()-started:.1f}s",
        flush=True,
    )
    return output


def pattern_comparison():
    """Read existing per-task motif statistics; no model replay or sampling."""
    sources = {}

    def source(path):
        sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    metadata = pd.read_csv(source(OUT / "comparison_summary.csv"))[
        ["dataset", "monkey", "condition"]
    ].drop_duplicates()
    pieces = []
    for meta in metadata.to_dict("records"):
        saved = joblib.load(source(OUT / "comparison" / meta["dataset"] / "sequence_statistics.joblib"))
        predicted = {row["model"]: row["motifs"] for row in saved["models"]}
        pieces.append(motif_residuals(saved["real_motifs"], predicted).assign(**meta))
    measured = pd.concat(pieces, ignore_index=True)
    reference = measured.loc[measured.source.eq("transition")].copy()
    canonical = pd.read_csv(source(DATA / "figure2/transition/motif_tests.csv"))
    canonical = canonical.set_index(["dataset", "metric"]).reindex(
        pd.MultiIndex.from_frame(reference[["dataset", "metric"]])
    )
    for name in ("mean", "sd", "se", "lower", "upper", "statistic", "p_value", "n", "df"):
        np.testing.assert_allclose(reference[name], canonical[name], rtol=1e-10, atol=1e-12)
    for name in ("p_holm", "significant", "family_size"):
        reference[name] = canonical[name].to_numpy()
    reference["family"] = "figure2d_transition"
    trained = adjust_tests(measured.loc[~measured.source.eq("transition")]).assign(
        family="trained_patterns"
    )
    measured = pd.concat([reference, trained]).sort_index()
    measured.to_csv(OUT / "comparison_patterns.csv", index=False)
    for dataset, part in measured.groupby("dataset"):
        part.to_csv(OUT / "comparison" / dataset / "patterns.csv", index=False)
    for path, digest in sources.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
    manifest = dict(
        definition="Real binary motif presence minus within-task mean model presence; T>=3.",
        generation="Existing fixed-first-node/T samples; 128 repeats per task; DDM STOP/choice disabled.",
        intervals="Paired trial residual, two-sided one-sample t; 95% unadjusted CI, df=N-1.",
        correction="Transition retains original Figure2d 60-test Holm family; retained non-DDM and DDM share one Holm family across monkeys, conditions and motifs.",
        stars="One star for Holm P<0.05; residual against zero, not between-model significance.",
        scope="Exploratory TEST reuse; fixed parameter/sample uncertainty, no refitting.",
        sources=sources,
        sources_verified_unchanged=True,
        figure2d_verified=True,
        comparisons=len(measured),
    )
    (OUT / "pattern_comparison_sources.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Pattern comparison: {len(measured)} paired trial tests; Figure2d verified.", flush=True)


def run(device="cuda", draws=2000, seed=1234, batch_size=32):
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    combined = {
        name: [] for name in ("summary", "gains", "curves", "trials", "support", "behavior", "search")
    }
    counts, parameters, baseline_parameters = [], [], {}
    for context in contexts():
        output = analyze_context(context, device, draws, seed, batch_size)
        for name in combined:
            combined[name].append(output[name].assign(**tags(context)))
        counts.append(dict(**tags(context), trials=output["test_trials"], repeats=output["repeats"]))
        monkey = context["monkey"]
        baseline_parameters[monkey] = baseline_parameters.get(monkey, 0) + output["non_ddm_parameters"]
        if context["condition"] == "reference":
            parameters.append(
                dict(
                    monkey=context["monkey"],
                    model="transition",
                    parameters=5 * 14 * 12,
                    scope="Five independent 14-row simplexes, each with 13 allowed destinations; nominal degrees of freedom.",
                )
            )
            for variant in VARIANTS:
                parameters.append(
                    dict(
                        monkey=context["monkey"],
                        model=variant,
                        parameters=context["records"][variant]["parameter_count"],
                        scope="Full five-condition joint agent, including STOP and path choice.",
                    )
                )
    for name, pieces in combined.items():
        pd.concat(pieces, ignore_index=True).to_csv(OUT / f"comparison_{name}.csv", index=False)
    canonical = csv(DATA / "figure2/transition/search_tests.csv")
    measured = pd.read_csv(OUT / "comparison_search.csv")
    baseline = measured.loc[measured.source.eq("transition")].set_index(["dataset", "metric", "x"])
    canonical = canonical.set_index(["dataset", "metric", "x"]).reindex(baseline.index)
    divisor = np.where(
        baseline.index.get_level_values("metric") == "unique", baseline.index.get_level_values("x"), 1.0
    )
    for name in ("mean", "se", "lower", "upper"):
        np.testing.assert_allclose(baseline[name], canonical[name] / divisor, rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(baseline.n, canonical.n)
    reference = measured.loc[measured.source.eq("transition")].copy()
    for name in ("p_holm", "significant", "family_size"):
        reference[name] = canonical[name].to_numpy()
    reference["family"] = "figure2b_transition"
    trained = adjust_tests(measured.loc[~measured.source.eq("transition")]).assign(
        family="trained_supplement"
    )
    measured = pd.concat([reference, trained]).sort_index()
    measured.to_csv(OUT / "comparison_search.csv", index=False)
    for dataset, part in measured.groupby("dataset"):
        part.to_csv(OUT / "comparison" / dataset / "search.csv", index=False)
    for monkey, total in baseline_parameters.items():
        parameters.append(
            dict(
                monkey=monkey,
                model=NON_DDM,
                parameters=total,
                scope="Sum of five separately fitted full agents, including STOP/choice; 1339 parameters per condition.",
            )
        )
    pd.DataFrame(parameters).to_csv(OUT / "comparison_parameters.csv", index=False)
    for path, digest in SOURCES.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
    manifest = dict(
        schema=SCHEMA,
        models=list(MODELS),
        tasks=sum(row["trials"] for row in counts),
        counts=counts,
        subset="Original TEST; already viewed during development, exploratory internal comparison.",
        prediction="Same real targets 2..T, NLL/event and Top1; no first-node or padding scores.",
        generation="Actual first node and T for all four policies. STOP/choice disabled. Not the full agent conditional on T. Existing transition/DDM samples preserved; only non-DDM fixed-length samples added.",
        randomness="Seed1234 per-task hashed uniforms; 128 repeats, same uniforms as saved transition samples; independent of task ordering and batch size.",
        coverage="MAE of population coverage curves, steps2..15, at least20 TEST tasks; same fixed risk set at each step across models.",
        motifs="RMSE of six motif probabilities among the same T>=3 tasks; repeats averaged within task.",
        reward="RMSE across six displayed reward levels on identical real histories; exact step/node/revisit/side-coverage common support, weights only from real data.",
        current_figure="Behavioral probabilities only; previous scalar fit scores are no longer displayed.",
        behavior="Cross-side probability versus current-side distinct-node coverage at identical real states; root reward versus direct-child probability; absolute model-minus-monkey occurrence deviations for each of six patterns at matched first node and T, with paired bootstrap before absolute value.",
        intervals=f"{draws} paired session-cluster bootstrap draws; trial fallback for one stored session; common support reestimated within draws. No parameter-refit uncertainty.",
        search_supplement="3x4: transition, non-DDM, retained DDM. Same real first/T and 128 repeats. Coverage=(observed-expected distinct)/t; switching=observed minus same-real-state probability. Figure2b paired-trial t / CR1 intervals. Original170-test transition Holm family; one joint test family across the retained fitted agents. Stars test residual=0, not between-model differences.",
        complexity="Parameter counts only; no full-agent AIC/BIC ranking against fixation-only transition model.",
        conclusion_scope="Exploration-policy comparison, not an isolated test of diffusion necessity. Non-DDM is fitted separately per condition; DDM parameters are jointly shared across five conditions.",
        sources=SOURCES,
        sources_verified_unchanged=True,
    )
    (OUT / "comparison_sources.json").write_text(json.dumps(manifest, indent=2) + "\n")
    pattern_comparison()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--patterns-only",
        action="store_true",
        help="Use saved per-task motif statistics only; no fit or simulation.",
    )
    args = parser.parse_args()
    if args.patterns_only:
        pattern_comparison()
    else:
        run(args.device, args.draws, batch_size=args.batch_size)
