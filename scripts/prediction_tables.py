"""Explicit final evaluation for Figures 2d and 3a–c, separate from plotting."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from scripts.figure3.paired_comparison import compare, holm
from scripts.figure3.panel_c import condition_rows
from scripts.shared.accuracy import intervals
from scripts.shared.samples import CONDITIONS
from scripts.shared.stop_auc import auc_rows
from uncertainty.data.datasets import (
    SUBJECTS,
    DATASETS,
    contrast_group,
    frozen_split,
    group_datasets,
    prepare_conditions,
)
from uncertainty.data.splits import trial_digest
from uncertainty.evaluation.prediction import replay
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.records import load_job
from uncertainty.models.history import stop_features as design
from uncertainty.models.history import stop_log_probabilities as log_probabilities
from uncertainty.paths import FITS, group_dir
from uncertainty.training.history import CHOICE_ROOT as HISTORY
from uncertainty.training.history import batch, load_condition
from uncertainty.training.integrity import state_digest


def prediction(net, name, i, data, trials):
    model, fit = net
    pred = replay(model, data, i, fit["replay_seeds"][name], 1)
    return dict(
        trial_ids=trials.trial_ids,
        lengths=data.lengths.numpy(),
        choice=data.choices.numpy(),
        fixation_log_probabilities=pred["fixation_log_probabilities"].cpu().numpy(),
        choice_log_probabilities=pred["choice_log_probabilities"].cpu().numpy(),
        stop_log_probabilities=pred["stop_log_probabilities"].cpu().numpy(),
    )


def predictions(job):
    nets = [load_job(j, root=FITS) for j in (job, next(jobs(17, job.monkey, job.group)))]
    main, hybrid = [fit for _, fit in nets]
    hist = joblib.load(group_dir(HISTORY, job.monkey, job.group) / "fit.joblib")
    if state_digest(hist["state_dict"]) != hist["state_sha256"]:
        raise ValueError("History choice weights changed")
    for key in ("split", "input_sha256", "monkey", "group"):
        if not main[key] == hybrid[key] == hist[key]:
            raise ValueError(f"Unpaired fits: {key}")
    order = main["config"]["model"]["joint_contrast"]["datasets"]
    if order != hybrid["config"]["model"]["joint_contrast"]["datasets"]:
        raise ValueError("Different model condition order")
    stops = {}
    for name in order:
        stops[name] = load_condition(name)
        for key in ("split", "input_sha256"):
            if stops[name][key] != main[key][name]:
                raise ValueError(f"Unpaired history STOP: {name}")
        split = frozen_split(name)
        for key, ids in main["split"][name].items():
            np.testing.assert_array_equal(ids, split[key])
        if set(split["test"]).intersection(split["train"] + split["validation"]):
            raise ValueError(f"Overlapping split for {name}")
        main["split"][name]["test"] = split["test"]
    datasets, tensors = prepare_conditions(main, ("test",), "cpu")
    names = group_datasets(SUBJECTS[job.monkey])
    for i, name in enumerate(order):
        part = datasets[name]
        val = part["subsets"]["test"]
        tr = val["trials"]
        np.testing.assert_array_equal(np.sort(tr.trial_ids), np.sort(main["split"][name]["test"]))
        hc, labels = batch(part, "test")
        choice = dict(
            trial_ids=tr.trial_ids,
            choice=labels,
            choice_log_probabilities=hc.log_probabilities(**hist["state_dict"]),
        )
        x = design(tr.fixations, tr.lengths, part["geometry"])
        stop = dict(
            trial_ids=tr.trial_ids,
            lengths=tr.lengths,
            stop_log_probabilities=log_probabilities(x, **stops[name]["state_dict"]),
        )
        meta = dict(
            monkey=job.monkey.capitalize(),
            condition=CONDITIONS[names.index(name)],
            dataset=name,
            split="test",
            trials=tr.trial_count,
            belief_epoch=main["best_epoch"],
            input_sha256=trial_digest(tr),
        )
        belief, other = [prediction(net, name, i, tensors[name]["test"], tr) for net in nets]
        yield meta, main["state_sha256"], hybrid["best_epoch"], val, belief, other, choice, stop


def tables(cases, *, frozen=None):
    d, a, b, ab, c = [], [], [], [], []
    for meta, state, epoch, val, main, other, choice, stop in cases:
        ab.extend({**meta, **r} for r in compare(val, main, choice, stop))
        labels = choice["choice"][:, None]
        hits = np.column_stack(
            [
                (
                    np.argsort(-pred["choice_log_probabilities"], axis=1, kind="stable")[:, :2]
                    == labels
                ).cumsum(1)
                for pred in (main, choice)
            ]
        )
        unit, (lo, hi) = intervals(hits, np.ones_like(hits), val["sessions"])
        for j, column in enumerate(hits.T):
            top = 1 + j % 2
            a.append(
                dict(
                    **meta,
                    model=("full", "history")[j // 2],
                    top=top,
                    correct=column.sum(),
                    rate=column.mean(),
                    low=lo[j],
                    high=hi[j],
                    unit=unit,
                    chance=top / 8,
                )
            )
        for model, pred in (("full", main), ("history", stop)):
            for row in auc_rows(val, pred):
                b.append(dict(**meta, model=model, **row))
                if model == "full":
                    d.append(
                        {
                            **meta,
                            **row,
                            "state_sha256": state,
                            "metric": "belief_search_stop_" + row["metric"],
                        }
                    )
        for row in condition_rows(val, main, other):
            c.append(dict(**meta, hybrid_epoch=epoch, **row))
            if row["stage"] != "stop":
                d.append(
                    dict(
                        **meta,
                        state_sha256=state,
                        metric=f"belief_search_{row['stage']}_{row['metric']}",
                        events=row["events"],
                        correct=round(row["events"] * row["belief"]),
                        rate=row["belief"],
                        chance=row["chance"],
                        unit=row["unit"],
                        low=row["belief_low"],
                        high=row["belief_high"],
                    )
                )
    result = {
        "figure2/d_test": pd.DataFrame(d),
        "figure3/a_choice_accuracy": pd.DataFrame(a),
        "figure3/b_stop_auc": pd.DataFrame(b),
    }
    result["figure3/ab_paired_comparison"] = pd.DataFrame(ab)
    result["figure3/c_belief_vs_hybrid"] = pd.DataFrame(c)
    for key, frame in result.items():
        if frozen is not None:
            # 按猴子和条件替换。数据集名称本身可能已改变。
            old = pd.read_csv(
                frozen / f"{key}.csv", dtype={"condition": str}, float_precision="round_trip"
            )
            slots = ["monkey", "condition"]
            mask = old.set_index(slots).index.isin(frame.set_index(slots).index)
            if mask.sum() != len(frame) or not old.split.eq("test").all():
                raise ValueError(f"Missing or inconsistent frozen results: {key}")
            frame = pd.concat([frame[old.columns], old.loc[~mask]], ignore_index=True)
        if set(frame.dataset) != set(DATASETS) or frame.groupby("dataset").size().nunique() != 1:
            raise ValueError(f"Incomplete data: {key}")
        if "p" in frame:
            # 两个检验族分别对完整的 40 和 60 个原始 p 值校正。
            if len(frame) != (40 if key.endswith("ab_paired_comparison") else 60):
                raise ValueError(f"Incomplete family of comparisons: {key}")
            frame["p_holm"] = holm(frame.p.to_numpy())
            frame["significant"] = frame.p_holm < 0.05
        result[key] = frame
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-test", action="store_true", required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory only")
    parser.add_argument(
        "--dataset", choices=DATASETS, help="Only evaluate one independently fitted dataset"
    )
    parser.add_argument("--frozen", type=Path, help="Existing paper tables for other conditions")
    args = parser.parse_args()
    if bool(args.dataset) != bool(args.frozen):
        parser.error("--dataset and --frozen must be passed together")
    tasks = list(jobs(15))
    if args.dataset:
        tasks = [j for j in tasks if contrast_group(j.monkey, j.group) == [args.dataset]]
        if len(tasks) != 1:
            parser.error("An independently fitted dataset is required")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    for key, frame in tables(
        (case for job in tasks for case in predictions(job)), frozen=args.frozen
    ).items():
        target = args.output / (key + ".csv")
        target.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(target, index=False, float_format="%.12g" if key == "figure2/d_test" else None)
