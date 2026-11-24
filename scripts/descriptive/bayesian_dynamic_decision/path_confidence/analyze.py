"""Validate probabilities and simulate paired validation trials, without TEST."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import joblib
import numpy as np
import pandas as pd
import torch

from scripts.descriptive.bayesian_dynamic_decision.common import (
    DATASET_PATHS,
    evaluate_prediction,
    predict,
    save_result,
    select_trials,
)
from scripts.descriptive.bayesian_dynamic_decision.plot import plot_stop_probabilities
from scripts.descriptive.bayesian_dynamic_decision.unified_path.simulation_analysis import (
    distribution_metrics,
    parameter_hash,
    simulate_frame,
)
from scripts.descriptive.bayesian_dynamic_decision.unified_path.plot import (
    METRICS,
    plt,
    save,
    style,
    plot_predictions,
    plot_counts,
    plot_observation_summary,
    plot_accuracy_summary,
    plot_count_summary,
)
from scripts.descriptive.bayesian_dynamic_decision.unified_path.analyze import plot_history
from scripts.descriptive.bayesian_dynamic_decision.path_confidence.common import (
    condition_snapshot,
    load_fitted_model,
    prepare_conditions,
)
from scripts.descriptive.bayesian_dynamic_decision.path_confidence.audit import (
    decision as numpy_decision,
)


def component_plot(table, contrasts, output):
    columns = ["bias", "confidence", "policy_node", "path_max", "stop_score"]
    figure, axes = plt.subplots(2, len(contrasts), figsize=(3.4 * len(contrasts), 7),
                                layout="constrained", squeeze=False)
    for column, ((dataset, rows), contrast) in enumerate(
        zip(table.groupby("dataset", sort=False), contrasts)
    ):
        for name in columns:
            if name in rows and rows[name].notna().any():
                axes[0, column].plot(rows.time, rows[name], label=name.replace("_", " "))
        axes[0, column].axhline(0, color="gray", lw=0.7)
        axes[0, column].set(title=contrast, ylabel="STOP logit contribution")
        axes[1, column].plot(rows.time, rows.observed_stop, "o-", ms=3, label="Observed")
        axes[1, column].plot(rows.time, rows.predicted_stop, "o--", ms=3, label="Predicted")
        axes[1, column].set(ylabel="Conditional STOP probability", ylim=(0, 1))
    for axis in axes.flat:
        axis.set_xlabel("Completed fixations")
    for axis in axes[:, 0]:
        axis.legend(frameon=False, fontsize=8, loc="best")
    style(axes)
    save(figure, output / "4.1_stop_components.png")


def plot_optimal_choices(table, output):
    """Actual best-reward choices, with simulation variation across seeds."""
    grouped = table.groupby("dataset", sort=False)
    real = grouped.real_optimal.first().to_numpy()
    simulated = grouped.simulated_optimal.mean().to_numpy()
    lower = grouped.simulated_optimal.min().to_numpy()
    upper = grouped.simulated_optimal.max().to_numpy()
    labels = ["No mask" if c == "reference" else f"c={c}"
              for c in grouped.contrast.first()]
    x = np.arange(len(labels))
    figure, axis = plt.subplots(figsize=(max(6.8, 1.7 * len(labels)), 4), layout="constrained")
    axis.bar(x - .18, real * 100, .36, color="#0072b2", label="Real")
    axis.bar(x + .18, simulated * 100, .36, color="#d55e00", label="Simulation",
             yerr=np.stack((simulated - lower, upper - simulated)) * 100, capsize=3)
    axis.set(xticks=x, xticklabels=labels, ylim=(0, 100), ylabel="Optimal path choice (%)")
    axis.legend(frameon=False)
    style([axis])
    save(figure, output / "3.2_optimal_path_choices.png")


def analyze(args):
    torch.set_num_threads(1)
    model, geometry, record = load_fitted_model(args.checkpoint, args.device)
    assert record["evaluation_stage"] == "validation_only"
    original_hash = parameter_hash(model)
    output = args.checkpoint.parent / "validation"
    figures = output / "figs"
    summary = figures / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    prepared, tensors = prepare_conditions(record, ("validation",), args.device)
    contrasts = record["config"]["model"]["joint_contrast"]["contrasts"]
    plot_history(record, summary)
    plot_observation_summary(model, record, geometry, summary)
    audits, metrics, simulations, diagnostics, optimal_choices = [], [], [], [], []
    counts = {}
    for condition, (dataset, data) in enumerate(prepared.items()):
        view = condition_snapshot(model, record["config"], geometry, condition)
        trials = data["subsets"]["validation"]["trials"]
        prediction = predict(view, tensors[dataset]["validation"], 128)
        evaluated = evaluate_prediction(
            prediction, trials, geometry, data["subsets"]["validation"]["sessions"]
        )
        for key in ("selection_score", *METRICS):
            np.testing.assert_allclose(
                evaluated[key], record["validation"]["conditions"][dataset][key], atol=3e-12, rtol=0
            )
        active = np.arange(prediction.beliefs.shape[1])[None] <= trials.lengths[:, None]
        previous = np.concatenate(
            (np.zeros((len(trials.lengths), 1), dtype=int), trials.fixations), axis=1
        )[active]
        flat_belief = prediction.beliefs[active]
        with torch.no_grad():
            states = torch.tensor(flat_belief, device=args.device)
            base = view.fixation_head(view.state_features(states, previous))
            values = view.decision_values(states, base)
        errors = []
        for index in np.linspace(0, len(states) - 1, 4).astype(int):
            expected = numpy_decision(view, flat_belief[index], base[index].cpu().numpy())
            actual = (
                values["fixation_logits"][index].softmax(-1).cpu().numpy(),
                values["choice_probability"][index].cpu().numpy(),
                values["stop_score"][index].sigmoid().cpu().numpy(),
            )
            errors.extend(float(np.abs(a - b).max()) for a, b in zip(expected, actual))
        assert max(errors) < 3e-11, errors
        audits.append(dict(dataset=dataset, max_probability_error=max(errors)))
        save_result(output / dataset / "prediction.joblib", prediction)
        metrics.append(
            dict(
                dataset=dataset,
                contrast=contrasts[condition],
                **{key: value for key, value in evaluated.items() if np.isscalar(value)},
            )
        )
        plot_predictions(evaluated, dataset, figures / dataset, subset="Validation")
        plot_stop_probabilities(prediction, trials, figures / dataset)
        terms = dict(values["components"], stop_score=values["stop_score"])
        series = {}
        for key, value in terms.items():
            series[key] = np.zeros(active.shape)
            series[key][active] = value.detach().cpu().numpy()
        for time in range(min(21, int(trials.lengths.max()) + 1)):
            selected = trials.lengths >= time
            if selected.any():
                diagnostics.append(
                    dict(
                        dataset=dataset,
                        time=time,
                        trials=int(selected.sum()),
                        observed_stop=float((trials.lengths[selected] == time).mean()),
                        predicted_stop=float(prediction.stop_probabilities[selected, time, 1].mean()),
                        bias=float(model.stop_bias),
                        **{key: float(value[selected, time].mean()) for key, value in series.items()},
                    )
                )
        frame = select_trials(
            joblib.load(DATASET_PATHS[dataset]), dataset, record["config"]["data"]["yaya_reveal_radius"]
        )
        frame = frame[frame.trial_uid.isin(record["split"][dataset]["validation"])].copy()
        np.testing.assert_array_equal(frame.trial_uid, trials.trial_ids)
        real = frame.fixation_seq.map(len).to_numpy()
        path_index = {tuple(path): index for index, path in enumerate(geometry.paths)}
        rewards = np.stack(frame.node_values)[:, geometry.paths - 1].sum(-1)
        optimal = rewards == rewards.max(-1, keepdims=True)
        actual_choice = np.array([path_index[tuple(path)] for path in frame.chosen_path])
        real_optimal = optimal[np.arange(len(frame)), actual_choice].mean()
        replay_optimal = (prediction.choice_probabilities * optimal).sum(-1).mean()
        repeated = {}
        for seed in (1234, 1235, 1236):
            folder = output / "simulation" / dataset
            generated_path = folder / f"stochastic_seed-{seed}.joblib"
            state_path = folder / f"state_seed-{seed}.joblib"
            saved = joblib.load(state_path) if state_path.exists() else None
            if (
                saved is not None
                and saved["parameters_sha256"] == original_hash
                and saved.get("device") == args.device
            ):
                generated, state = joblib.load(generated_path), saved["state"]
            else:
                generated, state = simulate_frame(
                    frame, view, geometry, seed=seed, batch_size=256, max_fixations=30
                )
                save_result(generated_path, generated)
                save_result(
                    state_path,
                    dict(
                        state=state,
                        parameters_sha256=original_hash,
                        subset="validation",
                        seed=seed,
                        batch_size=256,
                        max_fixations=30,
                        device=args.device,
                    ),
                )
            np.testing.assert_array_equal(generated.trial_uid, frame.trial_uid)
            chosen = np.array([path_index[tuple(path)] for path in generated.chosen_path])
            optimal_choices.append(dict(dataset=dataset, contrast=contrasts[condition], seed=seed,
                trials=len(frame), real_optimal=float(real_optimal),
                replay_optimal_probability=float(replay_optimal),
                simulated_optimal=float(optimal[np.arange(len(frame)), chosen].mean())))
            simulations.append(
                dict(
                    dataset=dataset,
                    contrast=contrasts[condition],
                    seed=seed,
                    **distribution_metrics(real, state.lengths, state.truncated),
                )
            )
            repeated[seed] = state.lengths
        counts[dataset] = plot_counts(real, repeated, figures / dataset)
        counts[dataset].to_csv(output / dataset / "fixation_count_distribution.csv", index=False)
        print(
            json.dumps(dict(group=args.group, model=model.mechanism, dataset=dataset, stage="analyzed")),
            flush=True,
        )
    table = pd.DataFrame(metrics)
    table.to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(simulations).to_csv(output / "simulation_counts.csv", index=False)
    optimal_choices = pd.DataFrame(optimal_choices)
    optimal_choices.to_csv(output / "choice_optimality.csv", index=False)
    plot_optimal_choices(optimal_choices, summary)
    diagnostics = pd.DataFrame(diagnostics)
    diagnostics.to_csv(output / "stop_by_time.csv", index=False)
    (output / "numerical_audit.json").write_text(json.dumps(audits, indent=2) + "\n")
    plot_accuracy_summary(table, summary, subset="validation")
    plot_count_summary(counts, contrasts, summary)
    component_plot(diagnostics, contrasts, summary)
    assert parameter_hash(model) == original_hash
    status = dict(
        stage="complete",
        test_evaluated=False,
        epochs=record["epochs"],
        best_epoch=record["best_epoch"],
        parameters=record["parameter_count"],
        validation=record["validation"]["mean"],
        simulation_seeds=[1234, 1235, 1236],
        max_fixations=30,
        figures=len(list(figures.rglob("*.png"))),
        device=args.device,
    )
    (output / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    print(json.dumps(status), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    analyze(parser.parse_args())
