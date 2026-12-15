#!/usr/bin/env python
"""Compare the non-DDM baseline and the retained joint F8-8 fit on the same TEST tasks."""

import argparse
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import torch

from analysis.prediction.baseline import observation_accuracy, parameters
from paper.figures2_6.common import (
    DATA,
    GEOMETRY,
    JOINT,
    NON_DDM,
    SOURCES,
    VARIANTS,
    contexts,
    load,
    ratio,
    tags,
)
from paper.figures2_6.prediction import metric_table, summarize_prediction
from uncertainty.data.tensors import TrialTensors
from uncertainty.evaluation.metrics import evaluate_prediction
from uncertainty.evaluation.prediction import predict
from uncertainty.experiments.artifacts import DATA_DIR, fit_path
from uncertainty.models.transition import TransitionModel
from uncertainty.task import make_geometry, prepare_trials
from uncertainty.training.checkpoint import load_fitted_model

OUT = DATA / "figure3"
MODELS = (*VARIANTS, NON_DDM)
SAVED_METRICS = {
    "fixation_nll": "fixation_nll_mean",
    "stop_nll": "stopping_time_nll_mean",
    "choice_nll": "choice_nll_mean",
    "fixation_top1": "fixation_top1",
    "terminal_recall": "terminal_stop_top1",
    "continue_specificity": "continue_top1",
    "choice_top1": "choice_top1",
    "score": "selection_score",
    "stop_top1": "stop_top1",
}


def summarize(rows):
    """Keep event denominators for fixation/continue and one terminal per trial."""
    metrics, bootstrap = summarize_prediction(rows)
    metrics["stop_top1"], bootstrap["stop_top1"] = ratio(
        rows,
        rows.continue_hits + rows.terminal_hits,
        rows.length + 1,
    )
    return metrics, bootstrap


def fixation_steps(frame, probabilities, max_step=10):
    """Score target t only for trials with T >= t; padding never contributes."""
    lengths = frame.fixation_seq.map(len).to_numpy()
    output = []
    for t in range(min(max_step, probabilities.shape[1])):
        keep = lengths > t
        if not keep.any():
            break
        targets = np.array([sequence[t] - 1 for sequence in frame.loc[keep, "fixation_seq"]])
        correct = probabilities[keep, t].argmax(-1) == targets
        stats, _ = ratio(frame.loc[keep], correct)
        output.append(dict(step=t + 1, **stats))
    return output


def fixation_comparison(frame, probabilities, transition):
    """Compare both predictors on the same real transitions, excluding first visits."""
    sequences = frame.fixation_seq.to_numpy()
    lengths = frame.fixation_seq.map(len).to_numpy()
    steps = np.arange(probabilities.shape[1])
    trial, step = np.where((steps[None] < lengths[:, None]) & (steps[None] > 0))
    previous = np.array([sequences[i][t - 1] for i, t in zip(trial, step)], dtype=int)
    target = np.array([sequences[i][t] for i, t in zip(trial, step)], dtype=int)
    model_prediction = probabilities[trial, step].argmax(-1) + 1
    baseline_prediction = transition.predict(previous).argmax(-1) + 1
    model_hit = (model_prediction == target).astype(int)
    baseline_hit = (baseline_prediction == target).astype(int)
    rows = frame.iloc[trial][["trial_uid", "session_id"]].reset_index(drop=True).copy()
    return rows.assign(
        step=step + 1,
        previous_fixation=previous,
        target=target,
        model_prediction=model_prediction,
        baseline_prediction=baseline_prediction,
        model_hit=model_hit,
        baseline_hit=baseline_hit,
        difference=model_hit - baseline_hit,
    )


def gain_steps(events, max_step=10):
    """Bootstrap paired hit differences, rather than subtracting separate intervals."""
    output = []
    for step, part in events.loc[events.step <= max_step].groupby("step", sort=True):
        stats, _ = ratio(part, part.difference)
        output.append(
            dict(
                step=int(step),
                model_accuracy=part.model_hit.mean(),
                baseline_accuracy=part.baseline_hit.mean(),
                **stats,
            )
        )
    return output


def select_example(frame):
    """Closest nonempty trial to median length; ties use the smallest UID."""
    lengths = frame.fixation_seq.map(len).to_numpy()
    eligible = np.flatnonzero(lengths > 0)
    median = np.median(lengths[eligible])
    index = min(eligible, key=lambda i: (abs(lengths[i] - median), frame.trial_uid.iloc[i]))
    audit = frame[["trial_uid", "session_id"]].reset_index(drop=True).copy()
    audit["length"] = lengths
    audit["eligible"] = lengths > 0
    audit["median_length"] = median
    audit["distance_to_median"] = abs(lengths - median)
    audit["selected"] = np.arange(len(frame)) == index
    return index, audit


def non_ddm_prediction(context, test):
    """Replay fixed baseline parameters, verifying the original TEST metrics."""
    path = fit_path(DATA_DIR, context["dataset"])
    record = load(path)
    assert record["split"] == context["split"]
    model, geometry, _ = load_fitted_model(path)
    trials = prepare_trials(test.assign(trial_id=test.trial_uid).to_dict("records"), geometry)
    tensors = TrialTensors.from_trials(trials, geometry, model.belief.value_levels)
    prediction = predict(model, tensors, 128)
    checked = evaluate_prediction(prediction, trials, geometry, test.session_id.to_numpy())
    for key in (
        *SAVED_METRICS.values(),
        "trial_fixation_nll",
        "trial_stop_nll",
        "trial_choice_nll",
        "trial_fixation_hits1",
        "trial_continue_hits1",
        "trial_terminal_stop_hits1",
        "trial_choice_hits1",
    ):
        np.testing.assert_allclose(checked[key], record["test"][key], rtol=1e-9, atol=1e-10)
    return record, prediction


def run():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    metrics, trials, fits, steps, observation = [], [], [], [], []
    gains, comparisons = [], []
    selections, examples = [], {}
    for context in contexts():
        meta = tags(context)
        frame = context["frame"]
        test = frame.loc[frame.trial_uid.isin(context["split"]["test"])]
        transition_root = DATA / "figure2/transition" / context["dataset"]
        baseline = load(transition_root / "model.joblib")
        assert baseline["schema"] == "first-order-fixation-transition-v1"
        assert baseline["split"] == context["split"]
        assert set(baseline["fit_trial_uids"]) == set(context["split"]["train"])
        transition = TransitionModel(baseline["probabilities"])
        baseline_path = transition_root / "test_predictions.csv"
        SOURCES[str(baseline_path)] = hashlib.sha256(baseline_path.read_bytes()).hexdigest()
        baseline_scores = pd.read_csv(baseline_path).set_index("trial_uid").sort_index()
        if context["condition"] == "c0.0625":
            example_index, selection = select_example(test)
            selections.append(selection.assign(**meta))
            row = test.iloc[example_index]
            examples[context["monkey"]] = dict(
                **meta,
                trial_uid=int(row.trial_uid),
                session_id=str(row.session_id),
                length=len(row.fixation_seq),
                fixation_seq=np.asarray(row.fixation_seq),
                chosen_path=np.asarray(row.chosen_path),
                choice=int(np.flatnonzero((GEOMETRY.paths == row.chosen_path).all(1))[0]),
                models={},
            )
        baseline_record, baseline_prediction = non_ddm_prediction(context, test)
        estimates, bootstrap = {}, {}
        for variant in MODELS:
            if variant == NON_DDM:
                record = baseline_record
                params = parameters(record)
                gamma = params["gamma"]
                saved = record["test"]
                prediction = baseline_prediction
            else:
                record = context["records"][variant]
                params = record["parameters"]
                conditions = record["config"]["model"]["joint_contrast"]["datasets"]
                gamma = params["gamma"][conditions.index(context["dataset"])]
                saved = record["test"]["conditions"][context["dataset"]]
                prediction = load(
                    JOINT
                    / context["group"]
                    / variant
                    / "data"
                    / context["dataset"]
                    / "test_prediction.joblib"
                )
            maximum = make_geometry(**record["config"]["task"]).distances.max()
            distance = np.linspace(0, maximum, 201)
            q = observation_accuracy(distance, maximum, params["q_near"], params["a_far"], gamma)
            observation.append(
                pd.DataFrame(
                    dict(
                        distance=distance,
                        q=q,
                        maximum_distance=maximum,
                        gamma=gamma,
                        q_near=params["q_near"],
                        a_far=params["a_far"],
                        model=variant,
                        **meta,
                    )
                )
            )
            rows = metric_table(test, saved)
            np.testing.assert_array_equal(rows.length, test.fixation_seq.map(len))
            estimates[variant], bootstrap[variant] = summarize(rows)
            for metric, stats in estimates[variant].items():
                np.testing.assert_allclose(stats["mean"], saved[SAVED_METRICS[metric]], rtol=1e-9)
                metrics.append(dict(model=variant, metric=metric, **stats, **meta))
            trials.append(rows.assign(model=variant, **meta))
            comparison = fixation_comparison(test, prediction.fixation_probabilities, transition)
            baseline_check = (
                comparison.groupby("trial_uid")
                .agg(
                    events=("step", "size"),
                    hits=("baseline_hit", "sum"),
                )
                .sort_index()
            )
            pd.testing.assert_frame_equal(baseline_check, baseline_scores[["events", "hits"]])
            comparisons.append(comparison.assign(model=variant, **meta))
            for point in gain_steps(comparison):
                np.testing.assert_allclose(
                    point["mean"], point["model_accuracy"] - point["baseline_accuracy"], atol=1e-15
                )
                gains.append(dict(model=variant, **point, **meta))
            if context["condition"] == "c0.0625":
                length = examples[context["monkey"]]["length"]
                examples[context["monkey"]]["models"][variant] = dict(
                    fixation=prediction.fixation_probabilities[example_index, :length].copy(),
                    stop=prediction.stop_probabilities[example_index, : length + 1, 1].copy(),
                    choice=prediction.choice_probabilities[example_index].copy(),
                )
            points = fixation_steps(test, prediction.fixation_probabilities)
            for point in points:
                t = point["step"] - 1
                np.testing.assert_allclose(point["mean"], saved["fixation_step_top1"][t])
                assert point["n"] == saved["fixation_step_count"][t]
                steps.append(dict(model=variant, **point, **meta))
            if context["condition"] == "reference" and variant in VARIANTS:
                fits.append(
                    dict(
                        monkey=context["monkey"],
                        model=variant,
                        parameters=record["parameter_count"],
                        best_epoch=record["best_epoch"],
                        **record["parameters"],
                    )
                )
        print(context["dataset"], "TEST trials:", len(test), flush=True)

    pd.DataFrame(metrics).to_csv(OUT / "prediction_metrics.csv", index=False)
    pd.concat(trials, ignore_index=True).to_csv(OUT / "prediction_trials.csv", index=False)
    pd.DataFrame(fits).to_csv(OUT / "joint_fits.csv", index=False)
    pd.DataFrame(steps).to_csv(OUT / "fixation_steps.csv", index=False)
    pd.DataFrame(gains).to_csv(OUT / "fixation_gain.csv", index=False)
    pd.concat(comparisons, ignore_index=True).to_csv(OUT / "fixation_gain_events.csv", index=False)
    pd.concat(observation, ignore_index=True).to_csv(OUT / "observation.csv", index=False)
    pd.concat(selections, ignore_index=True).to_csv(OUT / "example_selection.csv", index=False)
    joblib.dump(examples, OUT / "prediction_examples.joblib", compress=3)
    manifest = dict(
        sources=SOURCES,
        models=list(MODELS),
        subset="existing TEST",
        non_ddm="Original 1339-parameter per-condition fits; CPU replay checked against saved TEST metrics. No refit or new simulation.",
        bootstrap_seed=1234,
        bootstrap_draws=2000,
        bootstrap_unit="Recorded session; trial for a dataset with one stored session. Paired across models.",
        classification_threshold=0.5,
        fixation_display=dict(
            max_step=10, min_trials=20, time_unit="predicted fixation number, not seconds"
        ),
        fixation_gain=dict(
            baseline="Existing TRAIN-only first-order transition model from Figure 2; no refit.",
            steps="2 through 10; same real previous nodes and next-fixation targets as panel a.",
            difference="Agent hit minus transition hit, paired within trial and step; stored as fractions, plotted in percentage points.",
            checks="Identical TRAIN/VALIDATION/TEST split and TRAIN UIDs; baseline per-trial event/hit counts match saved Figure 2 TEST predictions.",
            intervals="Paired session-cluster bootstrap; trial fallback for one stored session; fixed fitted parameters.",
        ),
        observation_curve="Fitted kernel diagonal: q(d)=1/6+(q_near-1/6)*[a_far+(1-a_far)*(1-d/d_max)^gamma]; distance in task units.",
        examples="One TEST trial per monkey at c0.0625. Closest nonempty length to its median; ties use smallest trial_uid. Same trial for all models; predictions not used for selection. Deferred example plot uses the retained DDM and non-DDM models.",
        score="fixation NLL/event + stopping-time NLL/trial + choice NLL/trial",
        rules="Read-only saved predictions. No fitting, simulation, threshold search or model selection.",
    )
    (OUT / "prediction_sources.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
