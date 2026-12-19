"""Paired validation and autonomous fixation counts for the path-only STOP control."""

import joblib
import numpy as np
import pandas as pd
import torch

from analysis.value_stop.compare import OUT as VALUE_OUT
from analysis.value_stop.compare import bootstrap, pairs, per_trial
from analysis.value_stop.diagnose import closed_loop
from uncertainty.evaluation.metrics import matched_transitions
from uncertainty.evaluation.metrics import score_stop as metrics
from uncertainty.evaluation.prediction import evaluate
from uncertainty.evaluation.verification import verify_predictions
from uncertainty.paths import validation_path
from uncertainty.training.checkpoint import load_weights
from uncertainty.training.integrity import check_paired_identity, check_selected

from .fit import ROOT, initialize_best_path

OUT = ROOT / "comparison"
NEW = "best_path_stop"
REFS = ("original", "value_stop")


def read_fit(reference):
    monkey, group = reference["monkey"], reference["group"]
    folder = ROOT / "fits" / f"{monkey}_{group}"
    fit = joblib.load(folder / "fit.joblib")
    model, fresh = initialize_best_path(monkey, group, "expected", 1234)
    check_paired_identity(fit, fresh)
    check_selected(fit, model, paired=True)
    for key in ("input_sha256", "split", "parameter_count", "init_seed", "epochs"):
        assert fit[key] == reference[key], (monkey, group, key)
    assert fit["config"]["training"] == reference["config"]["training"]
    for key, x in reference["initial_state_dict"].items():
        np.testing.assert_array_equal(x, fit["initial_state_dict"][key])
    load_weights(model, fit)
    for key, value in model.settings().items():
        np.testing.assert_allclose(value, fit["parameters"][key], atol=1e-10, rtol=1e-10)
    return folder, fit, model.eval()


@torch.no_grad()
def compare():
    torch.set_num_threads(2)
    paired = {key: [] for key in REFS}
    rows, weights, simulations = [], [], []
    for folders, refs, _, data, tensors in pairs():
        folder, fit, model = read_fit(refs[1])
        _, _, replay = evaluate(model, data, tensors, fit, final=True)
        for k, (name, d) in enumerate(data.items()):
            val = d["subsets"]["validation"]
            tr = val["trials"]
            batch = tensors[name]["validation"]
            label = fit["config"]["model"]["joint_contrast"]["contrasts"][k]
            info = dict(
                monkey=fit["monkey"].capitalize(),
                condition="No mask" if label == "reference" else label,
                dataset=name,
            )
            stats = {}
            for tag, base, record in zip((*REFS, NEW), (*folders, folder), (*refs, fit)):
                pred = joblib.load(validation_path(base, name))
                result = record["final_by_condition"][name]
                verify_predictions(pred, tr, batch.choices.numpy(), result)
                if tag == NEW:
                    for field, x in replay[name].items():
                        np.testing.assert_allclose(x, pred[field], atol=1e-9, rtol=1e-9)
                stats[tag] = per_trial(tr, pred)
                stop = metrics(pred["stop_log_probabilities"], tr.lengths)
                gaze = matched_transitions(tr, pred["fixation_log_probabilities"])
                rows.append(
                    dict(
                        **info,
                        model=tag,
                        trials=tr.trial_count,
                        epoch=record["best_epoch"],
                        **result,
                        roc_auc=stop["auc"],
                        id_auc=stop["same_step_auc"],
                        **{"transition_" + j: gaze[j] for j in ("top1", "top2", "nll")},
                    )
                )
            for key in REFS:
                delta = pd.DataFrame(stats[NEW] - stats[key], columns=["gaze", "stop", "choice"])
                sessions = (
                    val["sessions"] if len(np.unique(val["sessions"])) > 1 else np.arange(len(delta))
                )
                paired[key].append(
                    delta.assign(
                        session=sessions,
                        masked=label != "reference",
                        T=tr.lengths,
                        n=1,
                        monkey=info["monkey"],
                        dataset=name,
                    )
                )
            p = fit["parameters"]
            weights.append(
                dict(
                    **info,
                    bias=p["stop_bias"][k],
                    eta_P=p["path_confirmation_weight"][k],
                    eta_best=p["best_path_entropy_weight"][k],
                    eta_V=p["value_weight"][k],
                    beta=p["count_weight"][k],
                    retention=p["retention"],
                    gamma=p["gamma"][k],
                )
            )
            _, sim = closed_loop(model, name, k, refs[0], batch, tr)
            sim["model"] = NEW
            simulations.append(dict(**info, **sim))
            print(name, tr.trial_count, "validation trials verified", flush=True)
    table = pd.DataFrame(rows)
    assert len(table) == 30 and table.trials.sum() == 7540 * 3
    sim = pd.concat(
        [pd.read_csv(VALUE_OUT / "closed_loop.csv"), pd.DataFrame(simulations)], ignore_index=True
    )
    assert sim.groupby("dataset").seed.nunique().eq(1).all()
    table = table.merge(sim, on=["monkey", "condition", "dataset", "model"], how="left", validate="1:1")
    assert (table.draws == 128 * table.trials).all()
    cols = [
        "fixation_top1",
        "fixation_top2",
        "transition_top1",
        "choice_top1",
        "choice_top2",
        "stop_top1",
        "terminal_stop_top1",
        "continue_top1",
        "roc_auc",
        "id_auc",
        "fixation_nll",
        "stopping_time_nll",
        "choice_nll",
        "score",
        "observed_mean",
        "simulated_mean",
        "tv",
    ]
    summary = pd.concat(
        [
            part.groupby("model")[cols].mean().assign(subject=m)
            for m, part in [("All", table), *table.groupby("monkey")]
        ]
    ).reset_index()
    intervals = pd.concat(
        [bootstrap(pd.concat(batches)).assign(reference=tag) for tag, batches in paired.items()]
    )
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "validation.csv", index=False)
    pd.DataFrame(weights).to_csv(OUT / "weights.csv", index=False)
    intervals.to_csv(OUT / "paired_nll_intervals.csv", index_label="metric")
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.round(5).to_string(index=False))
    print(intervals)


if __name__ == "__main__":
    compare()
