"""Reaggregate saved held-out predictions; fit only empirical TRAIN nulls."""

import numpy as np
import pandas as pd
from scripts.paper.figures2_6.common import ROOT, JOINT, VARIANTS, GEOMETRY, load, tags, ratio, interval


def metric_table(frame, saved):
    np.testing.assert_array_equal(frame.trial_uid, saved["trial_ids"])
    output = frame[["trial_uid", "session_id"]].reset_index(drop=True).copy()
    mapping = {
        "fixation_nll": "trial_fixation_nll",
        "stop_nll": "trial_stop_nll",
        "choice_nll": "trial_choice_nll",
        "length": "trial_fixation_count",
        "fixation_hits": "trial_fixation_hits1",
        "continue_hits": "trial_continue_hits1",
        "terminal_hits": "trial_terminal_stop_hits1",
        "choice_hits": "trial_choice_hits1",
    }
    for dest, source in mapping.items():
        output[dest] = saved[source]
    return output


def summarize_prediction(rows):
    definitions = {
        "fixation_nll": (rows.fixation_nll, rows.length),
        "stop_nll": (rows.stop_nll, None),
        "choice_nll": (rows.choice_nll, None),
        "fixation_top1": (rows.fixation_hits, rows.length),
        "terminal_recall": (rows.terminal_hits, None),
        "continue_specificity": (rows.continue_hits, rows.length),
        "choice_top1": (rows.choice_hits, None),
    }
    result, boots = {}, {}
    for metric, (num, den) in definitions.items():
        result[metric], boots[metric] = ratio(rows, num, den)
    boot = boots["fixation_nll"] + boots["stop_nll"] + boots["choice_nll"]
    lower, upper = interval(boot)
    result["score"] = dict(
        mean=sum(result[x]["mean"] for x in ("fixation_nll", "stop_nll", "choice_nll")),
        lower=lower,
        upper=upper,
        n=len(rows),
        denominator=len(rows),
        clusters=rows.session_id.nunique(),
    )
    boots["score"] = boot
    return result, boots


def analyze(context, outputs, bootstrap):
    meta = tags(context)
    dataset = context["dataset"]
    frame = context["frame"]
    test = frame.loc[frame.trial_uid.isin(context["split"]["test"])]
    train = frame.loc[frame.trial_uid.isin(context["split"]["train"])]
    models = {v: context["records"][v]["test"]["conditions"][dataset] for v in VARIANTS}
    path = ROOT / "data/bayesian_dynamic_decision" / dataset / f"{dataset}_seed-1234.joblib"
    baseline = load(path)
    assert set(baseline["split"]["test"]) == set(context["split"]["test"])
    models["non_ddm_per_condition"] = baseline["test"]
    for model, saved in models.items():
        rows = metric_table(test, saved)
        result, boots = summarize_prediction(rows)
        for metric, stats in result.items():
            np.testing.assert_allclose(
                stats["mean"],
                saved[
                    {
                        "score": "selection_score",
                        "terminal_recall": "terminal_stop_top1",
                        "continue_specificity": "continue_top1",
                        "stop_nll": "stopping_time_nll_mean",
                        "fixation_nll": "fixation_nll_mean",
                        "choice_nll": "choice_nll_mean",
                    }.get(metric, metric)
                ],
                rtol=1e-9,
            )
            outputs["metrics"].append(dict(model=model, metric=metric, **stats, **meta))
        bootstrap[(dataset, model)] = boots
        outputs["trial_metrics"].append(rows.assign(model=model, **meta))
    # Empirical transition predictor estimated using TRAIN only; unseen row uniform.
    transitions = np.zeros((15, 14))
    choice_counts = np.zeros(8)
    for row in train.itertuples(index=False):
        seq = np.array(row.fixation_seq, int)
        np.add.at(transitions, (np.r_[0, seq[:-1]], seq - 1), 1) if len(seq) else None
        choice_counts[np.flatnonzero((GEOMETRY.paths == row.chosen_path).all(1))[0]] += 1
    sums = transitions.sum(1, keepdims=True)
    transition_prob = np.divide(transitions, sums, out=np.full_like(transitions, 1 / 14), where=sums > 0)
    choice = int(choice_counts.argmax())
    choices = np.array([np.flatnonzero((GEOMETRY.paths == p).all(1))[0] for p in test.chosen_path])
    stat, _ = ratio(test, (choices == choice).astype(int))
    outputs["metrics"].append(dict(model="train_frequency", metric="choice_top1", **stat, **meta))
    baseline_hits = []
    test_ids = test.trial_uid.to_numpy()
    for i, row in enumerate(test.itertuples(index=False)):
        for t, node in enumerate(row.fixation_seq):
            prev = 0 if t == 0 else row.fixation_seq[t - 1]
            baseline_hits.append(
                dict(
                    trial_uid=row.trial_uid,
                    session_id=str(row.session_id),
                    step=t + 1,
                    hit=int(transition_prob[prev].argmax() == node - 1),
                )
            )
    baseline_hits = pd.DataFrame(baseline_hits)
    for t, part in baseline_hits.loc[baseline_hits.step <= 10].groupby("step"):
        stat, _ = ratio(part, part.hit)
        outputs["fixation_steps"].append(dict(x=t, model="train_transition", **stat, **meta))
    for model in VARIANTS:
        prediction = load(JOINT / context["group"] / model / "data" / dataset / "test_prediction.joblib")
        observed_lengths = test.fixation_seq.map(len).to_numpy()
        for t in range(min(10, prediction.fixation_probabilities.shape[1])):
            keep = observed_lengths > t
            targets = np.array([seq[t] - 1 for seq in test.fixation_seq[keep]])
            correct = prediction.fixation_probabilities[keep, t].argmax(-1) == targets
            stat, _ = ratio(test.loc[keep], correct)
            outputs["fixation_steps"].append(dict(x=t + 1, model=model, **stat, **meta))
        states = []
        for i, (length, uid, session) in enumerate(zip(observed_lengths, test_ids, test.session_id)):
            for t in range(length + 1):
                states.append(
                    dict(
                        trial_uid=uid,
                        session_id=session,
                        probability=prediction.stop_probabilities[i, t, 1],
                        observed=int(t == length),
                    )
                )
        states = pd.DataFrame(states)
        stat, _ = ratio(states, (states.probability - states.observed) ** 2)
        outputs["metrics"].append(dict(model=model, metric="stop_brier", **stat, **meta))
        # Approximately equal-count bins, explicit probability and observed risk.
        for j, indices in enumerate(np.array_split(np.argsort(states.probability.to_numpy()), 10)):
            part = states.iloc[indices]
            stat, _ = ratio(part, part.observed)
            outputs["calibration"].append(
                dict(model=model, x=part.probability.mean(), bin=j, **stat, **meta)
            )
    for metric in (
        "score",
        "terminal_recall",
        "choice_top1",
        "fixation_top1",
        "fixation_nll",
        "stop_nll",
        "choice_nll",
    ):
        a = bootstrap[(dataset, "no_forgetting")][metric]
        b = bootstrap[(dataset, "forgetting")][metric]
        lower, upper = interval(b - a)
        stats = pd.DataFrame(outputs["metrics"])
        values = stats.loc[(stats.dataset == dataset) & (stats.metric == metric)].set_index("model")[
            "mean"
        ]
        outputs["differences"].append(
            dict(
                metric=metric,
                mean=values["forgetting"] - values["no_forgetting"],
                lower=lower,
                upper=upper,
                **meta,
            )
        )
