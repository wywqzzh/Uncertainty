"""Interpret existing parameters and cached inferred/sampled evidence."""

import numpy as np
import pandas as pd
from scripts.paper.figures2_6.common import JOINT, VARIANTS, CONDITIONS, load, tags, ratio
from uncertainty.task import make_geometry
from scripts.descriptive.bayesian_dynamic_decision.plot import observation_accuracy


def analyze(context, outputs):
    meta = tags(context)
    dataset = context["dataset"]
    for model in VARIANTS:
        record = context["records"][model]
        params = record["parameters"]
        gamma = params["gamma"][CONDITIONS.index(context["condition"])]
        maximum = make_geometry(**record["config"]["task"]).distances.max()
        for distance, q in zip(
            np.linspace(0, maximum, 101),
            observation_accuracy(
                np.linspace(0, maximum, 101), maximum, params["q_near"], params["a_far"], gamma
            ),
        ):
            outputs["observation"].append(dict(model=model, distance=distance, q=q, gamma=gamma, **meta))
        if context["condition"] == "reference":
            outputs["parameters"].append(
                dict(
                    model=model,
                    monkey=context["monkey"],
                    **params,
                    parameter_count=record["parameter_count"],
                    best_epoch=record["best_epoch"]
                )
            )
        root = JOINT / context["group"] / model / "data" / dataset
        saved = load(root / "stopped_evidence.joblib")
        speed = saved["trial_speed"].merge(
            context["frame"][["trial_uid", "session_id"]], on="trial_uid", validate="many_to_one"
        )
        for source, part in speed.groupby("source"):
            part = part.loc[part.weight > 0]
            for signal in ("chosen_drift", "other_drift"):
                stat, _ = ratio(part, part[signal])
                outputs["speed"].append(dict(model=model, source=source, signal=signal, **stat, **meta))
        outputs["trial_speed"].append(speed.assign(model=model, **meta))
        if context["condition"] != "c0.0625":
            continue
        # An example is selected from behavior only, before looking at trajectories.
        frame = context["frame"]
        lengths = frame.fixation_seq.map(len).to_numpy()
        near = np.flatnonzero(
            abs(lengths - np.median(lengths)) == abs(lengths - np.median(lengths)).min()
        )
        index = int(np.random.default_rng(1234).choice(near))
        uid = int(frame.iloc[index].trial_uid)
        saved = load(root / "evidence_trajectories.joblib")
        np.testing.assert_array_equal(saved["trial_uid"], frame.trial_uid)
        inferred = saved["trajectories"]
        sim = load(root / "simulation/adaptive_state_seed-1234.joblib")
        for source, evidence, time, choice in [
            (
                "Inferred",
                inferred["evidence"][index],
                inferred["times"][index],
                inferred["choices"][index],
            ),
            (
                "Simulated",
                np.vstack((np.zeros(8), sim.evidence[index])),
                np.r_[0.0, sim.decision_times[index]],
                sim.choices[index],
            ),
        ]:
            for t, values in zip(time, evidence):
                if not np.isfinite(t):
                    continue
                outputs["trajectories"].append(
                    dict(
                        model=model,
                        source=source,
                        trial_uid=uid,
                        time=t,
                        chosen=values[choice] / params["boundary"],
                        other=np.delete(values, choice).mean() / params["boundary"],
                        truncated=bool(sim.truncated[index]) if source == "Simulated" else False,
                        **meta
                    )
                )
