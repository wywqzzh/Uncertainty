#!/usr/bin/env python
"""Build Fig. 1 source tables from the ten processed behavioral datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from uncertainty.data.datasets import DATASET_PATHS
from uncertainty.data.splits import select_trials
from uncertainty.paths import ROOT
from uncertainty.task import make_geometry

DATA_DIR = ROOT / "data/paper/figure1"
CONDITIONS = ("reference", "c1", "c0.25", "c0.125", "c0.0625")
GROUPS = {
    "Xixi": ("xixi_bhv", "Xixi_mask_bhv", "Xixi5_dedup"),
    "Yaya": ("yaya_mvb", "Yaya_mask_mvb", "Yaya20_dedup"),
}
METRICS = ("optimal", "top2", "length")


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trial_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute quality from all eight rewards, including every optimal tie."""
    paths = make_geometry(1.0).paths
    values = np.asarray(frame.node_values.tolist(), dtype=int)
    chosen = np.asarray(frame.chosen_path.tolist(), dtype=int)
    legal = (chosen[:, None, :] == paths[None]).all(-1).any(-1)
    if not legal.all():
        raise ValueError("A selected trial has an illegal chosen path.")
    if frame.trial_uid.duplicated().any():
        raise ValueError("trial_uid must be unique within a dataset.")
    rewards = values[:, paths - 1].sum(-1)
    chosen_reward = np.take_along_axis(values, chosen - 1, axis=1).sum(1)
    ordered = np.sort(rewards, axis=1)
    best, second = ordered[:, -1], ordered[:, -2]
    return pd.DataFrame(
        {
            "trial_uid": frame.trial_uid.to_numpy(),
            "session_id": frame.session_id.astype(str).to_numpy(),
            "optimal": (chosen_reward == best).astype(int),
            "top2": (chosen_reward >= second).astype(int),
            "length": frame.fixation_seq.map(len).to_numpy(),
            "best_reward": best,
            "second_reward": second,
            "chosen_reward": chosen_reward,
            "optimal_path_count": (rewards == best[:, None]).sum(1),
            "top2_path_count": (rewards >= second[:, None]).sum(1),
            "reward_gap": best - second,
            "regret": best - chosen_reward,
        }
    )


def check_existing(rows: pd.DataFrame, group: str, dataset: str) -> dict:
    """Independently reconcile the new calculation with the saved real rows."""
    path = (
        ROOT
        / "exploration/bayesian_dynamic_decision_race_joint"
        / group
        / "forgetting/data"
        / dataset
        / "observable/trials.csv"
    )
    old = pd.read_csv(path)
    old = old.loc[old.source.eq("real")].set_index("trial_uid").sort_index()
    new = rows.set_index("trial_uid").sort_index()
    np.testing.assert_array_equal(new.index, old.index)
    for column in ("length", "optimal", "regret"):
        np.testing.assert_array_equal(new[column], old[column])
    return {
        "path": str(path.relative_to(ROOT)),
        "sha256": file_hash(path),
        "matched_trials": len(new),
        "matched_metrics": ["length", "optimal", "regret"],
    }


def load_trials(seed: int) -> tuple[pd.DataFrame, pd.DataFrame, dict, list[dict]]:
    tables, filters, sources = [], [], []
    example = None
    for monkey, (group, prefix, reference) in GROUPS.items():
        for condition in CONDITIONS:
            dataset = reference if condition == "reference" else f"{prefix}-{condition}_dedup"
            path = DATASET_PATHS[dataset]
            frame = joblib.load(path)
            selected = select_trials(frame, dataset, yaya_reveal_radius=2.4)
            rows = trial_metrics(selected).assign(monkey=monkey, condition=condition, dataset=dataset)
            comparison = check_existing(rows, group, dataset)
            tables.append(rows)
            filters.append(
                {
                    "monkey": monkey,
                    "condition": condition,
                    "dataset": dataset,
                    "input_trials": len(frame),
                    "legal_trials": int(frame.choice_valid.sum()),
                    "included_trials": len(selected),
                    "node_visits": int(rows.length.sum()),
                    "sessions": selected.session_id.nunique(),
                    "radius_filter": 2.4 if monkey == "Yaya" and condition != "reference" else None,
                }
            )
            sources.append(
                {
                    "path": str(path.relative_to(ROOT)),
                    "sha256": file_hash(path),
                    "existing_result_check": comparison,
                }
            )
            if monkey == "Xixi" and condition == "c1":
                lengths = selected.fixation_seq.map(len).to_numpy()
                deviation = abs(lengths - np.median(lengths))
                nearest = np.flatnonzero(deviation == deviation.min())
                row = selected.iloc[np.random.default_rng(seed).choice(nearest)]
                example = {
                    "dataset": dataset,
                    "trial_uid": int(row.trial_uid),
                    "node_values": [int(v) for v in row.node_values],
                    "fixation_seq": [int(v) for v in row.fixation_seq],
                    "chosen_path": [int(v) for v in row.chosen_path],
                    "selection": "seeded random trial nearest the median visit count; no fit criterion",
                }
    return pd.concat(tables, ignore_index=True), pd.DataFrame(filters), example, sources


def session_table(trials: pd.DataFrame) -> pd.DataFrame:
    return (
        trials.groupby(["monkey", "condition", "dataset", "session_id"], sort=False)
        .agg(
            n=("trial_uid", "size"),
            optimal_sum=("optimal", "sum"),
            top2_sum=("top2", "sum"),
            length_sum=("length", "sum"),
            optimal=("optimal", "mean"),
            top2=("top2", "mean"),
            length=("length", "mean"),
        )
        .reset_index()
    )


def bootstrap_conditions(rows: pd.DataFrame, samples: int, rng: np.random.Generator):
    """Trial-weighted means, with shared session draws across mask conditions.

    The reference dataset is passed separately. For a single stored session,
    trial resampling is an explicitly labelled fallback, not session uncertainty.
    """
    sessions = sorted(rows.session_id.unique())
    conditions = [c for c in CONDITIONS if c in set(rows.condition)]
    boot, estimates = {}, []
    if len(sessions) > 1:
        weights = rng.multinomial(len(sessions), np.full(len(sessions), 1 / len(sessions)), size=samples)
        unit = "session"
    else:
        unit = "trial (single stored session)"
    for condition in conditions:
        part = rows.loc[rows.condition.eq(condition)]
        if unit == "session":
            grouped = part.groupby("session_id")[list(METRICS)].sum().reindex(sessions, fill_value=0)
            counts = part.groupby("session_id").size().reindex(sessions, fill_value=0).to_numpy()
            denominator = weights @ counts
            numerator = weights @ grouped.to_numpy()
            draws = np.divide(
                numerator,
                denominator[:, None],
                out=np.full_like(numerator, np.nan, dtype=float),
                where=denominator[:, None] > 0,
            )
        else:
            values = part[list(METRICS)].to_numpy()
            indices = rng.integers(len(part), size=(samples, len(part)))
            draws = values[indices].mean(axis=1)
        for column, metric in enumerate(METRICS):
            distribution = draws[:, column]
            lower, upper = np.nanquantile(distribution, [0.025, 0.975])
            boot[(condition, metric)] = distribution
            estimates.append(
                {
                    "condition": condition,
                    "metric": metric,
                    "mean": part[metric].mean(),
                    "lower": lower,
                    "upper": upper,
                    "n": len(part),
                    "sessions": part.session_id.nunique(),
                    "bootstrap_unit": unit,
                    "valid_draws": int(np.isfinite(distribution).sum()),
                }
            )
    return pd.DataFrame(estimates), boot


def summarize(trials: pd.DataFrame, samples: int, seed: int):
    summaries, effects = [], []
    rng = np.random.default_rng(seed)
    for monkey in GROUPS:
        rows = trials.loc[trials.monkey.eq(monkey)]
        mask = rows.loc[rows.condition.ne("reference")]
        summary, boot = bootstrap_conditions(mask, samples, rng)
        summaries.append(summary.assign(monkey=monkey))
        for condition in CONDITIONS[2:]:
            for metric in METRICS:
                delta = boot[(condition, metric)] - boot[("c1", metric)]
                means = summary.loc[summary.metric.eq(metric)].set_index("condition")["mean"]
                lower, upper = np.nanquantile(delta, [0.025, 0.975])
                effects.append(
                    {
                        "monkey": monkey,
                        "condition": condition,
                        "reference": "c1",
                        "metric": metric,
                        "difference": means[condition] - means["c1"],
                        "lower": lower,
                        "upper": upper,
                        "bootstrap_unit": "paired session",
                    }
                )
        summary, _ = bootstrap_conditions(rows.loc[rows.condition.eq("reference")], samples, rng)
        summaries.append(summary.assign(monkey=monkey))
    return pd.concat(summaries, ignore_index=True), pd.DataFrame(effects)


def psychometric_table(trials: pd.DataFrame, samples: int, seed: int) -> pd.DataFrame:
    """Optimal choice versus exact best–second-best reward gap, by contrast.

    Actual integer gaps are retained; no pooling of large gaps and no sigmoid
    assumption. Shared session resamples preserve pairing between contrasts.
    """
    output = []
    rng = np.random.default_rng(seed)
    for monkey in GROUPS:
        rows = trials.loc[trials.monkey.eq(monkey) & trials.condition.ne("reference")]
        sessions = sorted(rows.session_id.unique())
        weights = rng.multinomial(len(sessions), np.full(len(sessions), 1 / len(sessions)), samples)
        for condition in CONDITIONS[1:]:
            selected = rows.loc[rows.condition.eq(condition)]
            for gap, part in selected.groupby("reward_gap"):
                aggregate = (
                    part.groupby("session_id").optimal.agg(["sum", "count"]).reindex(sessions, fill_value=0)
                )
                counts = weights @ aggregate["count"].to_numpy()
                draws = np.divide(
                    weights @ aggregate["sum"].to_numpy(),
                    counts,
                    out=np.full(samples, np.nan),
                    where=counts > 0,
                )
                lower, upper = np.nanquantile(draws, [0.025, 0.975])
                output.append(
                    dict(
                        monkey=monkey,
                        condition=condition,
                        reward_gap=int(gap),
                        mean=part.optimal.mean(),
                        lower=lower,
                        upper=upper,
                        n=len(part),
                        sessions=part.session_id.nunique(),
                        optimal_count=int(part.optimal.sum()),
                        chance=part.optimal_path_count.mean() / 8,
                        displayed=len(part) >= 20,
                        valid_draws=int(np.isfinite(draws).sum()),
                    )
                )
    return pd.DataFrame(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(argv)
    trials, filters, example, sources = load_trials(args.seed)
    sessions = session_table(trials)
    summary, effects = summarize(trials, args.bootstrap_samples, args.seed)
    psychometric = psychometric_table(trials, args.bootstrap_samples, args.seed)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    for name, table in (
        ("trials", trials),
        ("sessions", sessions),
        ("summary", summary),
        ("contrast_effects", effects),
        ("inclusion", filters),
        ("optimal_by_reward_gap", psychometric),
    ):
        table.to_csv(output / f"{name}.csv", index=False)
    (output / "example.json").write_text(json.dumps(example, indent=2) + "\n")
    common = {}
    for monkey in GROUPS:
        part = trials.loc[trials.monkey.eq(monkey) & trials.condition.ne("reference")]
        common[monkey] = sorted(
            set.intersection(*(set(g.session_id) for _, g in part.groupby("condition")))
        )
    metadata = {
        "schema": "paper-figure1-v4",
        "scope": "all legal real trials; no fitted predictions",
        "seed": args.seed,
        "bootstrap_samples": args.bootstrap_samples,
        "interval": "pointwise percentile 95%; paired session draws across mask conditions",
        "single_session_fallback": "Xixi reference: trial bootstrap; not between-session uncertainty",
        "mean_weighting": "trial weighted, not equal-weighted session means",
        "reference": "No-mask visual condition; stored id reference; not merged with masked c1",
        "fixation_count": "processed deduplicated node visits; no duration interpretation",
        "optimal": "chosen reward equals maximum over all eight legal paths; ties count as optimal",
        "top2": "chosen reward >= second-largest reward among eight paths; includes top1 and ties at the second-place cutoff",
        "psychometric": "P(choose left subtree) vs signed best-left-minus-best-right reward; reference plus four contrasts; logistic curves and empirical bins n>=20",
        "mask_common_sessions": common,
        "sources": sources,
        "code_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "analysis_sha256": file_hash(Path(__file__)),
        "checks": {
            "all_existing_real_rows_equal": True,
            "trial_count": len(trials),
            "visit_count": int(trials.length.sum()),
            "duplicate_dataset_trial": int(trials.duplicated(["dataset", "trial_uid"]).sum()),
        },
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    from paper.figure1.side_choice import analyze as analyze_side

    analyze_side(args.bootstrap_samples, args.seed, output)
    print(filters.to_string(index=False))
    print(f"Saved {len(trials):,} trials and {int(trials.length.sum()):,} node visits to {output}")


if __name__ == "__main__":
    main()
