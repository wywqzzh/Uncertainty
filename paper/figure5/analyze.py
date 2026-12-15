#!/usr/bin/env python
"""Figure 5: read-only joint F8-8 evidence reconstruction and cached summaries."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analysis.evidence.evidence import bridge_distance, posterior_paths, simulation_paths
from paper.figure3.analyze import select_example
from paper.figures2_6.common import DATA, JOINT, SOURCES, VARIANTS, contexts, load, tags
from uncertainty.data.datasets import load_dataset, make_tensors
from uncertainty.experiments.diffusion import condition_snapshot, load_model

OUT = DATA / "figure5"


def path_curves(paths, boundary, grid):
    """Eight stopped bridge means, integrating endpoint and hit-time draws.

    Unlike interpolating a posterior mean hit time, each draw is first evaluated
    on the original decision-interval grid and frozen at its own stopping time.
    """
    end = paths["lengths"][:, None] + paths["duration"]
    absolute = np.minimum(np.broadcast_to(grid, (*end.shape, len(grid))), end[..., None])
    interval = np.clip(np.floor(absolute).astype(int), 0, paths["lengths"][:, None, None])
    start = np.take_along_axis(paths["distance"], interval[..., None], axis=2)
    finish = np.take_along_axis(paths["distance"], interval[..., None] + 1, axis=2)
    duration = np.where(interval == paths["lengths"][:, None, None], paths["duration"][..., None], 1.0)
    distance = bridge_distance(start, finish, duration[..., None], (absolute - interval)[..., None])
    values = (1 - distance / boundary).mean(1)
    values[paths["truncated"]] = np.nan
    return values


def representative_lengths(lengths):
    """Exact T nearest the observed 25th, 50th and 75th percentiles."""
    return np.unique(np.quantile(lengths, [0.25, 0.5, 0.75], method="nearest")).astype(int)


def validate_cache(saved, digest, frame):
    assert saved["metadata"]["checkpoint_sha256"] == digest
    assert saved["metadata"]["draws"] == 64
    assert saved["trials"] == len(frame)
    for source, part in saved["trial_speed"].groupby("source"):
        np.testing.assert_array_equal(part.trial_uid, frame.trial_uid)
        expected = (part[["chosen_drift", "other_drift"]].to_numpy() * part.weight.to_numpy()[:, None]).sum(
            0
        ) / part.weight.sum()
        table = saved["speed"].loc[saved["speed"].source.eq(source)].set_index("signal")
        np.testing.assert_allclose(expected, table.loc[["Chosen", "Unchosen"], "mean"], atol=1e-12)
    for _, part in saved["table"].groupby(["source", "signal"]):
        assert part.tasks.nunique() == 1
        assert part.expected_tasks.nunique() == 1


def example_curves(context, variant, index, posterior_draws):
    """Reconstruct one behavior-selected task; never generate new simulations."""
    dataset = context["dataset"]
    checkpoint = JOINT / context["group"] / variant / "joint_seed-1234.joblib"
    model, geometry, record = load_model(checkpoint)
    condition = record["config"]["model"]["joint_contrast"]["datasets"].index(dataset)
    snapshot = condition_snapshot(model, record["config"], geometry, condition)
    boundary = float(snapshot.boundary.detach())
    row = context["frame"].iloc[index]
    prepared = load_dataset(dataset, record["config"], split={"analysis": [int(row.trial_uid)]})
    batch = make_tensors(prepared, record["config"], "cpu")["analysis"]
    inferred = posterior_paths(snapshot, batch, draws=posterior_draws, seed=2026)
    root = checkpoint.parent / "data" / dataset
    generated = load(root / "simulation/stochastic_maxfix-30_seed-1234.joblib")
    np.testing.assert_array_equal(generated.trial_uid, context["frame"].trial_uid)
    simulation = load(root / "simulation/adaptive_state_seed-1234.joblib")
    paths = simulation_paths(simulation, boundary)
    simulated = {key: value[index : index + 1] for key, value in paths.items()}
    output, metadata = [], []
    for source, paths in (("Inferred", inferred), ("Simulated", simulated)):
        length = int(paths["lengths"][0])
        end = length + float(paths["duration"].max())
        grid = np.unique(np.r_[np.arange(0, end, 0.025), end, end + 0.25])
        values = path_curves(paths, boundary, grid)[0]
        choice = int(paths["choices"][0])
        truncated = bool(paths["truncated"][0])
        sequence = row.fixation_seq if source == "Inferred" else simulation.fixations[index, :length]
        if source == "Simulated":
            np.testing.assert_array_equal(sequence, generated.fixation_seq.iloc[index])
        for p in range(8):
            output.append(
                pd.DataFrame(
                    dict(
                        time=grid,
                        evidence=values[:, p],
                        path=p + 1,
                        chosen=p == choice,
                        source=source,
                        model=variant,
                        **tags(context),
                    )
                )
            )
        metadata.append(
            dict(
                source=source,
                model=variant,
                trial_uid=int(row.trial_uid),
                length=length,
                choice=choice + 1,
                boundary=boundary,
                end=float(end),
                truncated=truncated,
                fixation_seq=np.asarray(sequence).astype(int).tolist(),
                posterior_draws=posterior_draws if source == "Inferred" else 1,
                **tags(context),
            )
        )
        if not truncated:
            assert np.isfinite(values).all()
            np.testing.assert_allclose(values[-1, choice], 1.0, atol=1e-10)
            assert values.max() <= 1 + 1e-8
    return output, metadata


def run(posterior_draws=64):
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    population, speeds, trial_speeds, lengths, examples, audit = [], [], [], [], [], []
    example_info, counts, length_selection = [], [], []
    for context in contexts():
        meta, frame = tags(context), context["frame"]
        index = None
        if context["condition"] == "c0.0625":
            index, selection = select_example(frame)
            audit.append(selection.assign(**meta))
            chosen_lengths = representative_lengths(frame.fixation_seq.map(len))
            length_selection.extend(dict(length=int(t), **meta) for t in chosen_lengths)
        for variant in VARIANTS:
            checkpoint = JOINT / context["group"] / variant / "joint_seed-1234.joblib"
            digest = SOURCES[str(checkpoint)]
            root = checkpoint.parent / "data" / context["dataset"]
            saved = load(root / "stopped_evidence.joblib")
            validate_cache(saved, digest, frame)
            population.append(saved["table"].assign(model=variant, **meta))
            speeds.append(saved["speed"].assign(model=variant, **meta))
            trial_speeds.append(saved["trial_speed"].assign(model=variant, **meta))
            counts.append(
                dict(
                    model=variant,
                    trials=len(frame),
                    truncated_simulations=saved["truncated_simulations"],
                    half_sample_max_difference=saved["half_sample_max_difference"],
                    **meta,
                )
            )
            if index is None:
                continue
            exact = load(root / "exact_length_stopped.joblib")
            assert exact["metadata"]["checkpoint"] == digest
            assert exact["metadata"]["draws"] == 64
            # This cache is positional. Confirm the original UID order as well as T.
            original = load(root / "evidence_trajectories.joblib")
            assert original["checkpoint_sha256"] == digest
            np.testing.assert_array_equal(original["trial_uid"], frame.trial_uid)
            np.testing.assert_array_equal(
                exact["trial_values"]["observed_lengths"], frame.fixation_seq.map(len)
            )
            table = exact["table"].rename(columns={"variant": "model"}).copy()
            table["source"] = table.source.replace({"Observed": "Inferred"})
            table["selected_length"] = table.length.isin(chosen_lengths)
            lengths.append(table.assign(**meta))
            curves, info = example_curves(context, variant, index, posterior_draws)
            examples.extend(curves)
            example_info.extend(info)
        print("Evidence summaries ready:", context["dataset"], flush=True)
    outputs = dict(
        population=population,
        drift=speeds,
        trial_drift=trial_speeds,
        length_curves=lengths,
        examples=examples,
        example_selection=audit,
    )
    for name, parts in outputs.items():
        pd.concat(parts, ignore_index=True).to_csv(OUT / f"evidence_{name}.csv", index=False)
    pd.DataFrame(length_selection).to_csv(OUT / "evidence_length_selection.csv", index=False)
    (OUT / "evidence_examples.json").write_text(json.dumps(example_info, indent=2) + "\n")
    # All source objects, including checkpoints, simulations and old caches, are read-only.
    for path, digest in SOURCES.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
    settings = dict(
        scope="All legally completed tasks, including TRAIN; descriptive latent analysis, not held-out validation.",
        models=list(VARIANTS),
        trials=sum(c["trials"] for c in counts if c["model"] == "forgetting"),
        conditions="No mask is a separate fifth condition, not c=1.",
        inferred="Retrospective posterior conditional on observed fixations, T and choice; not neural recordings.",
        simulation="Existing three-seed free simulations; task identity retained. Examples use seed 1234.",
        trajectories="Absorbing Brownian bridge conditional means; integrate over posterior hit times before averaging.",
        alignment="Onset, E/B, fixed completed cohort; each trajectory held at its own endpoint after STOP; no time warping.",
        time="Decision intervals; not seconds. Each fixation opportunity has interval length one.",
        population_error="Pointwise task-cluster SEM, seeds nested within tasks; not trial spread or full diffusion noise.",
        drift="Per-trial integral(v)/tau, including fractional terminal interval, then posterior average; raw drift units.",
        drift_error="Existing 1000 task-cluster percentile bootstrap 95% CI; fixed fitted parameters.",
        length_selection="Exact T nearest observed quartiles .25/.5/.75 in c0.0625; same T across memory variants/sources.",
        length_error="Pointwise 10-90% quantiles of trial conditional means; simulated runs pooled, n counts distinct tasks.",
        example_rule="Nonempty c0.0625 trial closest to observed median T; UID breaks ties; identical task across models.",
        posterior_draws=posterior_draws,
        posterior_seed=2026,
        counts=counts,
        limitations="Terminal arrival at B is a stopping/posterior condition, not independent evidence for DDM. Chosen grouping is retrospective. No enforced contrast ordering, no causal contrast claim.",
        sources=SOURCES,
        sources_verified_unchanged=True,
    )
    (OUT / "evidence_sources.json").write_text(json.dumps(settings, indent=2) + "\n")
    print("Figure 5 analysis complete:", OUT, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--posterior-draws",
        type=int,
        default=64,
        help="Posterior bridge draws for the two example tasks only.",
    )
    parser.add_argument(
        "--device", default="cuda", choices=("cpu", "cuda"), help="Device for forward-only filtering."
    )
    parser.add_argument(
        "--dynamics-only", action="store_true", help="Reuse existing example/population tables."
    )
    parser.add_argument(
        "--population-only", action="store_true", help="Recompute active-trial population curves only."
    )
    args = parser.parse_args()
    from paper.figure5.active_evidence import run as run_population

    if args.population_only:
        run_population()
        sys.exit(0)
    if not args.dynamics_only:
        run(args.posterior_draws)
    from paper.figure5.dynamics import run as run_dynamics

    run_dynamics(args.device)
    from paper.figure5.competition import run as run_competition

    run_competition()
    run_population()
