#!/usr/bin/env python
"""Build source data for paper Figures 2–6 without refitting or new simulations."""
import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import json
import joblib
import pandas as pd
from scripts.paper.figures2_6.common import (
    DATA,
    SOURCES,
    VARIANTS,
    contexts,
    folder,
    write,
    standardized,
    save_provenance,
)
from scripts.paper.figures2_6 import behavior, prediction, generation, mechanism


def run(overwrite=False, dataset=None):
    work = DATA / "figures2_6_cache"
    work.mkdir(parents=True, exist_ok=True)
    combined = []
    for context in contexts():
        if dataset and context["dataset"] != dataset:
            continue
        cache = work / f"{context['dataset']}.joblib"
        if cache.exists() and not overwrite:
            result = joblib.load(cache)
            SOURCES.update(result["sources"])
            combined.append(result)
            print("reuse", context["dataset"], flush=True)
            continue
        b = {
            k: []
            for k in (
                "depth",
                "transitions",
                "reward",
                "reward_effects",
                "hazard",
                "completion",
                "difficulty",
                "attention",
                "revisit",
            )
        }
        p = {k: [] for k in ("metrics", "trial_metrics", "fixation_steps", "calibration", "differences")}
        g = {
            k: []
            for k in (
                "audit",
                "counts",
                "distances",
                "quantiles",
                "quality",
                "effects",
                "differences",
                "revisit_states",
                "revisit_all_states",
            )
        }
        m = {k: [] for k in ("observation", "parameters", "speed", "trial_speed", "trajectories")}
        examples = {}
        bp = {}
        bg = {}
        print("behavior", context["dataset"], flush=True)
        states, trials, visits = behavior.tables(context["frame"])
        behavior.real_analysis(context, states, trials, visits, b, examples)
        print("predictions", context["dataset"], flush=True)
        prediction.analyze(context, p, bp)
        print("simulations", context["dataset"], flush=True)
        generation.analyze(context, states, trials, g, bg)
        print("mechanisms", context["dataset"], flush=True)
        mechanism.analyze(context, m)
        result = dict(b=b, p=p, g=g, m=m, examples=examples, sources=dict(SOURCES))
        joblib.dump(result, cache, compress=3)
        combined.append(result)

    def collect(section, key):
        rows = [item for r in combined for item in r[section][key]]
        return (
            pd.concat(rows, ignore_index=True)
            if rows and isinstance(rows[0], pd.DataFrame)
            else pd.DataFrame(rows)
        )

    for name in ("depth", "transitions", "reward", "reward_effects"):
        write(collect("b", name), 2, name)
    for name in ("hazard", "completion", "difficulty", "attention"):
        write(collect("b", name), 3, name)
    for name in combined[0]["p"]:
        write(collect("p", name), 4, name)
    for name in combined[0]["g"]:
        write(collect("g", name), 5, name)
    for name in combined[0]["m"]:
        write(collect("m", name), 6, name)
    write(collect("b", "revisit"), 6, "revisit")
    rows = collect("g", "revisit_all_states")
    curves = []
    for monkey, part in rows.groupby("monkey"):
        part = part.copy()
        part["cell"] = part.source + ":" + part.lag_group.astype(str)
        cells = [f"{m}:{g}" for m in ("real", *VARIANTS) for g in range(3)]
        result, _ = standardized(
            part, "next_new", "cell", cells, ["condition", "step", "depth", "last_value"]
        )
        for row in result:
            model, x = row.pop("x").split(":")
            curves.append(dict(**row, model=model, x=int(x), monkey=monkey))
    write(curves, 6, "revisit_comparison")
    write(
        pd.concat([collect("p", "differences"), collect("g", "differences")], ignore_index=True),
        6,
        "differences",
    )
    examples = {k: v for r in combined for k, v in r["examples"].items()}
    (folder(2) / "examples.json").write_text(json.dumps(examples, indent=2) + "\n")
    save_provenance()
    if dataset is None:
        from scripts.paper.figure2.analyze import run as analyze_exploration
        analyze_exploration()
    print("Source tables complete.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true", help="Rebuild paper-only analysis caches.")
    parser.add_argument("--dataset", help="Analyze one dataset for a smoke check.")
    args = parser.parse_args()
    run(args.overwrite, args.dataset)
