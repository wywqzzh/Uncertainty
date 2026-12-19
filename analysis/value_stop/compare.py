"""Paired validation of the main model and the exploratory best-value extension."""

import joblib
import numpy as np
import pandas as pd
import torch

from uncertainty.data.datasets import validation_inputs
from uncertainty.evaluation.metrics import matched_transitions
from uncertainty.evaluation.metrics import score_stop as metrics
from uncertainty.evaluation.prediction import evaluate
from uncertainty.evaluation.verification import verify_predictions
from uncertainty.paths import FITS, validation_path
from uncertainty.training.checkpoint import load_weights
from uncertainty.training.integrity import state_digest

from .fit import ROOT, SCHEMA, ValueStop

OUT = ROOT / "comparison"
KEYS = ["monkey", "condition", "dataset", "trials"]
MODELS = ["original", "value_stop"]


def pairs():
    for subject in ("xixi", "yaya"):
        for group in ("no_mask", "c1", "low"):
            tag = f"{subject}_{group}"
            folders = [FITS / "belief_search" / tag, ROOT / "fits" / tag]
            old, new = [joblib.load(p / "fit.joblib") for p in folders]
            assert new["schema_version"] == SCHEMA and new["epochs"] == 1000
            assert new["parameter_count"] == old["parameter_count"] + len(old["split"])
            for k in ("monkey", "group", "split", "input_sha256", "init_seed", "epochs"):
                assert old[k] == new[k], (tag, k)
            assert old["config"]["training"] == new["config"]["training"]
            for k, v in old["initial_state_dict"].items():
                np.testing.assert_array_equal(v, new["initial_state_dict"][k])
            for rec in (old, new):
                assert state_digest(rec["state_dict"]) == rec["state_sha256"]
            model = ValueStop(new["config"])
            load_weights(model, new)
            data, tensors = validation_inputs(new, "cpu")
            yield folders, (old, new), model.eval(), data, tensors


def per_trial(trials, pred):
    """Sufficient statistics for paired resampling with a varying gaze denominator."""
    lengths = trials.lengths
    ii = np.arange(len(lengths))
    i, t = np.nonzero(np.arange(trials.max_fixations)[None, :] < lengths[:, None])
    fx = pred["fixation_log_probabilities"][i, t]
    gaze = np.bincount(i, -fx[np.arange(len(i)), trials.fixations[i, t] - 1], minlength=len(ii))
    z = pred["stop_log_probabilities"]
    stop = np.bincount(i, -z[i, t, 0], minlength=len(ii)) - z[ii, lengths, 1]
    choice = -pred["choice_log_probabilities"][ii, pred["choice"]]
    return np.column_stack([gaze, stop, choice])


def bootstrap(groups, seed=1234, reps=5000):
    # Resample sessions together across conditions for each subject.
    rng = np.random.default_rng(seed)
    deltas = []
    for _, g in groups.groupby(["monkey", "masked"]):
        units = g.session.unique()
        draws = rng.multinomial(len(units), np.full(len(units), 1 / len(units)), size=reps)
        for name, v in g.groupby("dataset"):
            sums = (
                v.groupby("session")[["n", "T", "gaze", "stop", "choice"]]
                .sum()
                .reindex(units, fill_value=0)
            )
            n, t, gaze, stop, choice = (draws @ sums.to_numpy()).T
            with np.errstate(invalid="ignore", divide="ignore"):
                deltas.append(np.column_stack((gaze / t, stop / n, choice / n)))
    ds = np.mean(deltas, axis=0)
    ds = np.column_stack([ds, ds.sum(axis=1)])
    return pd.DataFrame(
        np.nanquantile(ds, [0.025, 0.975], axis=0).T,
        index=["fixation_nll", "stopping_time_nll", "choice_nll", "score"],
        columns=["lower", "upper"],
    )


@torch.no_grad()
def compare():
    torch.set_num_threads(2)
    rows, paired = [], []
    for folders, records, model, data, tensors in pairs():
        new = records[1]
        _, _, replay = evaluate(model, data, tensors, new, final=True)
        for k, (name, d) in enumerate(data.items()):
            val = d["subsets"]["validation"]
            tr = val["trials"]
            label = new["config"]["model"]["joint_contrast"]["contrasts"][k]
            info = dict(
                monkey=new["monkey"].capitalize(),
                condition="No mask" if label == "reference" else label,
                dataset=name,
                trials=tr.trial_count,
            )
            stats = []
            for kind, folder, record in zip(MODELS, folders, records):
                pred = joblib.load(validation_path(folder, name))
                row = record["final_by_condition"][name]
                verify_predictions(pred, tr, tensors[name]["validation"].choices.numpy(), row)
                if kind == "value_stop":
                    for field, x in replay[name].items():
                        np.testing.assert_allclose(x, pred[field], atol=1e-9, rtol=1e-9)
                stats.append(per_trial(tr, pred))
                stop = metrics(pred["stop_log_probabilities"], tr.lengths)
                transitions = matched_transitions(tr, pred["fixation_log_probabilities"])
                rows.append(
                    dict(
                        **info,
                        model=kind,
                        epoch=record["best_epoch"],
                        **row,
                        roc_auc=stop["auc"],
                        id_auc=stop["same_step_auc"],
                        **{"transition_" + j: transitions[j] for j in ("top1", "top2", "nll")},
                    )
                )
            g = pd.DataFrame(stats[1] - stats[0], columns=["gaze", "stop", "choice"])
            sessions = val["sessions"]
            if len(np.unique(sessions)) == 1:
                sessions = np.arange(len(g))
            paired.append(
                g.assign(
                    session=sessions,
                    masked=label != "reference",
                    T=tr.lengths,
                    n=1,
                    monkey=info["monkey"],
                    dataset=name,
                )
            )
            np.testing.assert_allclose(
                g.gaze.sum() / tr.lengths.sum() + (g.stop + g.choice).mean(),
                rows[-1]["score"] - rows[-2]["score"],
                atol=1e-10,
            )
            print(name, info["trials"], "trials validated", flush=True)
    df = pd.DataFrame(rows)
    assert df.trials.sum() == 2 * 7540 and len(df) == 20
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "validation.csv", index=False)
    wide = df.set_index(KEYS + ["model"]).drop(columns="epoch")
    delta = wide.xs("value_stop", level="model") - wide.xs("original", level="model")
    delta.to_csv(OUT / "changes.csv")
    summary = []
    for monkey in ["Xixi", "Yaya", "All"]:
        sub = df if monkey == "All" else df[df.monkey == monkey]
        table = sub.groupby("model")[delta.columns].mean().T
        table["change"] = table.value_stop - table.original
        summary.append(table.assign(monkey=monkey))
    summary = pd.concat(summary).rename_axis("metric")
    summary.to_csv(OUT / "summary.csv")
    print(summary[summary.monkey == "All"].round(6).to_string())
    print(delta[["score", "terminal_stop_top1", "stopping_time_nll"]].round(5).to_string())
    ci = bootstrap(pd.concat(paired))
    print(ci)
    ci.to_csv(OUT / "paired_nll_intervals.csv")


if __name__ == "__main__":
    compare()
