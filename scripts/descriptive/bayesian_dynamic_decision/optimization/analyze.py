#!/usr/bin/env python
"""Compare held-out predictions and closed-loop behavior; freeze before test."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import wasserstein_distance

from uncertainty.bayesian_dynamic_decision.checkpoint import load_fitted_model
from uncertainty.bayesian_dynamic_decision.simulation import simulate_batch
from uncertainty.bayesian_dynamic_decision.planning import ObservationValueModel
from uncertainty.bayesian_dynamic_decision.utility import PathUtilityModel
from scripts.descriptive.bayesian_dynamic_decision.common import load_dataset, make_tensors, evaluate_model, predict
from scripts.descriptive.bayesian_dynamic_decision.fit_joint import predictive_score
from scripts.descriptive.bayesian_dynamic_decision.optimization.fit import DATASET, OUTPUT, VARIANTS, CANDIDATES, result_path

COLORS = {"baseline": "#777777", "memory": "#0072B2", "leaky": "#D55E00", "adaptive": "#009E73"}
LABELS = {"baseline": "Corrected baseline", "memory": "Fixation memory", "leaky": "Memory + leak",
          "adaptive": "Adaptive retention"}
COLORS.update(lookahead1="#777777", lookahead2="#009E73", lookahead2_mlp="#CC79A7")
LABELS.update(lookahead1="1-step", lookahead2="2-step", lookahead2_mlp="2-step + MLP")
COLORS["leaky_mask"] = "#56B4E9"
LABELS["leaky_mask"] = "Action mask"
COLORS["path_utility"] = "#6A3D9A"
LABELS["path_utility"] = "Satisficing"
STYLES = {"leaky": "-", "leaky_mask": "--", "lookahead1": ":", "lookahead2": "-.",
          "lookahead2_mlp": (0, (5, 1)), "path_utility": (0, (3, 1, 1, 1))}
COLORS.update(leaky_prior="#0072B2", lookahead2_prior="#8C3B6A", path_utility_prior="#3B2060")
LABELS.update(leaky_prior="Memory + prior", lookahead2_prior="Planning + prior", path_utility_prior="Satisficing + prior")
STYLES.update(leaky_prior="--", lookahead2_prior="--", path_utility_prior="--")
COLORS["path_attention"] = "#B59A00"
LABELS["path_attention"] = "Path attention"
STYLES["path_attention"] = ":"
COLORS.update(posterior="#CC79A7", recurrent="#009E73", recurrent_plan="#6A3D9A")
LABELS.update(posterior="Posterior shape", recurrent="Sequence memory", recurrent_plan="Path-guided memory")
STYLES.update(posterior="-.", recurrent="-", recurrent_plan="--")
COLORS.update(recurrent_residual="#E69F00", recurrent_separate="#332288")
LABELS.update(recurrent_residual="Residual memory", recurrent_separate="Separate stop memory")
STYLES.update(recurrent_residual=":", recurrent_separate="-.")


def histogram(counts):
    # The overflow bin retains real lengths beyond the simulation cap.
    return np.bincount(np.minimum(counts, 31), minlength=32) / len(counts)


def distribution_metrics(real, simulated, truncated):
    p, q = histogram(real), histogram(simulated)
    return dict(tv=float(abs(p-q).sum()/2), mean=float(np.mean(simulated)),
                tail=float(np.mean(simulated > 10)), truncated=float(np.mean(truncated)),
                wasserstein=float(wasserstein_distance(real, simulated)),
                q90=float(np.quantile(simulated, .9)))


def save_simulated_frame(prepared, generated, output):
    frame = joblib.load(prepared["path"])
    ids = np.concatenate([part["trials"].trial_ids for part in prepared["subsets"].values()])
    frame = frame.set_index("trial_uid", drop=False).loc[ids].copy()
    paths = prepared["geometry"].paths
    frame["fixation_seq"] = [tuple(row[:n]) for row, n in zip(generated["fixations"], generated["lengths"])]
    frame["chosen_path"] = [tuple(paths[i]) for i in generated["choices"]]
    values = np.stack(frame.node_values)
    rewards = values[:, paths - 1].sum(-1)
    chosen_reward = rewards[np.arange(len(frame)), generated["choices"]]
    best = rewards.argmax(-1)
    frame["chosen_path_value"] = chosen_reward
    frame["optimal_path_value"] = rewards.max(-1)
    frame["optimal_path"] = [tuple(paths[i]) for i in best]
    frame["is_optimal"] = chosen_reward == rewards.max(-1)
    frame["choice_valid"] = True
    if "trial_error" in frame:
        frame["trial_error"] = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(frame.reset_index(drop=True), output)
    pd.DataFrame({"trial_uid": ids, "truncated": generated["truncated"]}).to_csv(
        output.with_suffix(".status.csv"), index=False)


def diagnostic(model, tensors, prepared, subset, output):
    prediction = predict(model, tensors, 128)
    lengths = tensors.lengths.cpu().numpy()
    bins = [(0, 3), (4, 6), (7, 10), (11, 100)]
    rows = []
    for lower, upper in bins:
        selected = (lengths >= lower) & (lengths <= upper)
        terminal = prediction.stop_probabilities[np.arange(len(lengths)), lengths, 1]
        rows.append(dict(group=f"{lower}-{upper}" if upper < 100 else "11+", n=int(selected.sum()),
                         terminal_accuracy=float(np.mean(terminal[selected] >= .5)),
                         terminal_probability=float(np.mean(terminal[selected]))))
    pd.DataFrame(rows).to_csv(output / "terminal_by_length.csv", index=False)
    if isinstance(model, PathUtilityModel):
        utility_diagnostic(model, prediction, tensors, output)
        return rows
    if isinstance(model, ObservationValueModel):
        planning_diagnostic(model, prediction, tensors, output)
        return rows
    with torch.no_grad():
        beliefs = torch.as_tensor(prediction.beliefs, device=tensors.lengths.device)
        evidence_all = model.evidence_sequence(beliefs, tensors.fixations, tensors.lengths).cpu().numpy()
        acceptance_all = model.acceptability(beliefs).cpu().numpy()
    times = np.broadcast_to(np.arange(beliefs.shape[1]), evidence_all.shape[:2])
    active = times <= lengths[:, None]
    state_table = pd.DataFrame({
        "time": times[active], "hazard": prediction.stop_probabilities[..., 1][active],
        "stopped": (times == lengths[:, None])[active].astype(float),
        "common_evidence": evidence_all.mean(-1)[active],
        "best_acceptability": acceptance_all.max(-1)[active],
    })
    correlations = state_table.corr()
    correlations.to_csv(output / "state_correlations.csv")
    variables = state_table.drop(columns="time")
    residuals = variables - variables.groupby(state_table.time).transform("mean")
    residuals.corr().to_csv(output / "within_time_correlations.csv")
    state_table["bin"] = np.minimum((state_table.hazard * 10).astype(int), 9)
    calibration = state_table.groupby("bin").agg(
        predicted=("hazard", "mean"), observed=("stopped", "mean"), count=("stopped", "size"))
    by_time = state_table.groupby("time").agg(
        predicted=("hazard", "mean"), observed=("stopped", "mean"), count=("stopped", "size"))
    calibration.to_csv(output / "hazard_calibration.csv")
    by_time.to_csv(output / "hazard_by_time.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].plot(calibration.predicted, calibration.observed, "o-")
    axes[0].set(xlabel="Predicted stop probability", ylabel="Observed stop frequency",
                title="Hazard calibration", xlim=(0, 1), ylim=(0, 1))
    visible = by_time.loc[by_time["count"] >= 20]
    axes[1].plot(visible.index, visible.predicted, "o-", label="Predicted")
    axes[1].plot(visible.index, visible.observed, "o-", label="Observed")
    axes[1].set(xlabel="Completed fixations", ylabel="Hazard among surviving trials",
                title="Stopping hazard", ylim=(0, 1))
    axes[1].legend()
    fig.savefig(output / "hazard_calibration.png", dpi=180)
    plt.close(fig)
    # Quantile exemplars selected by length, never by model correctness.
    order = np.argsort(lengths, kind="stable")
    indices = order[(np.array([.05, .5, .95]) * (len(order)-1)).astype(int)]
    batch = tensors.select(torch.as_tensor(indices, device=tensors.lengths.device))
    with torch.no_grad():
        _, stops, _, beliefs = model(batch.value_indices, batch.fixations, batch.lengths)
        evidence = model.evidence_sequence(beliefs, batch.fixations, batch.lengths).cpu().numpy()
        acceptance = model.acceptability(beliefs).cpu().numpy()
    fig, axes = plt.subplots(2, 3, figsize=(13, 6), layout="constrained")
    for col, index in enumerate(indices):
        n = lengths[index]
        axes[0, col].plot(np.arange(n+1), evidence[col, :n+1])
        if not getattr(model, "independent_stop", False):
            axes[0, col].axhline(1, color="black", ls="--", lw=1)
        axes[0, col].set(title=f"Trial {int(prepared['subsets'][subset]['trials'].trial_ids[index])}; T={n}",
                         ylabel="Path evidence")
        axes[1, col].plot(np.arange(n+1), acceptance[col, :n+1])
        axes[1, col].set(xlabel="Completed fixations", ylabel="Path acceptability", ylim=(-1.05, 1.05))
    axes[0, 0].legend(axes[0, 0].lines[:8], [f"P{p+1}" for p in range(8)],
                      ncol=4, fontsize=7, loc="lower right")
    fig.savefig(output / "evidence_examples.png", dpi=180)
    plt.close(fig)
    return rows


def planning_diagnostic(model, prediction, tensors, output):
    """Inspect the actual cost-benefit stopping signal, not latent MLP evidence."""
    lengths = tensors.lengths.cpu().numpy()
    order = np.argsort(lengths, kind="stable")
    indices = order[(np.array([.05, .5, .95]) * (len(order)-1)).astype(int)]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6), layout="constrained")
    records = []
    with torch.no_grad():
        parameters = dict(cost=float(torch.nn.functional.softplus(model.raw_cost)),
                          distance_cost=float(torch.nn.functional.softplus(model.raw_distance_cost)),
                          stop_temperature=float(model.log_stop_temperature.exp()),
                          fixation_temperature=float(model.log_fixation_temperature.exp()),
                          choice_temperature=float(model.log_choice_temperature.exp()),
                          q_near=float(model.belief.q_near), a_far=float(model.belief.a_far),
                          gamma=float(model.belief.gamma),
                          path_bias=(model.path_bias-model.path_bias.mean()).cpu().tolist())
        (output / "model_parameters.json").write_text(json.dumps(parameters, indent=2))
        for col, index in enumerate(indices):
            n = lengths[index]
            beliefs = torch.as_tensor(prediction.beliefs[index, :n+1], device=tensors.lengths.device)
            previous = torch.cat((tensors.fixations.new_zeros(1), tensors.fixations[index, :n]))
            paths, looks = model.action_values(beliefs, previous)
            stop_value = paths.max(-1).values.cpu().numpy()
            look_value = looks.max(-1).values.cpu().numpy()
            x = np.arange(n+1)
            axes[0, col].plot(x, stop_value, label="Choose now")
            axes[0, col].plot(x, look_value, label="Observe next")
            axes[0, col].set(title=f"Trial index {index}; T={n}", ylabel="Expected net reward")
            axes[0, col].legend()
            hazard = prediction.stop_probabilities[index, :n+1, 1]
            axes[1, col].plot(x, hazard)
            axes[1, col].axhline(.5, color="gray", ls="--")
            axes[1, col].set(xlabel="Completed fixations", ylabel="Stop probability", ylim=(0, 1))
            records.extend(dict(trial_index=int(index), time=int(t), choose=float(s), look=float(l), hazard=float(h))
                           for t, s, l, h in zip(x, stop_value, look_value, hazard))
    pd.DataFrame(records).to_csv(output / "cost_benefit_examples.csv", index=False)
    fig.savefig(output / "cost_benefit_examples.png", dpi=180)
    plt.close(fig)


def utility_diagnostic(model, prediction, tensors, output):
    lengths = tensors.lengths.cpu().numpy()
    order = np.argsort(lengths, kind="stable")
    indices = order[(np.array([.05, .5, .95]) * (len(order)-1)).astype(int)]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6), layout="constrained")
    with torch.no_grad():
        parameters = dict(risk=float(torch.nn.functional.softplus(model.raw_risk)),
                          aspiration=float(model.aspiration),
                          stop_temperature=float(model.log_stop_temperature.exp()),
                          choice_temperature=float(model.log_choice_temperature.exp()),
                          q_near=float(model.belief.q_near), a_far=float(model.belief.a_far),
                          gamma=float(model.belief.gamma),
                          path_bias=(model.path_bias-model.path_bias.mean()).cpu().tolist())
        if model.attention:
            parameters["attention_weights"] = torch.nn.functional.softplus(model.raw_attention).cpu().tolist()
        (output / "model_parameters.json").write_text(json.dumps(parameters, indent=2))
        for col, index in enumerate(indices):
            n = lengths[index]
            beliefs = torch.as_tensor(prediction.beliefs[index, :n+1], device=tensors.lengths.device)
            previous = torch.cat((tensors.fixations.new_zeros(1), tensors.fixations[index, :n]))
            counts = torch.nn.functional.one_hot(previous, 15)[..., 1:].cumsum(0).to(beliefs.dtype)
            utilities = model.utilities(beliefs, previous, counts).cpu().numpy()
            x = np.arange(n+1)
            axes[0, col].plot(x, utilities)
            axes[0, col].axhline(parameters["aspiration"], color="black", ls="--", label="Aspiration")
            axes[0, col].set(title=f"Trial index {index}; T={n}", ylabel="Path decision value")
            axes[0, col].legend()
            axes[1, col].plot(x, prediction.stop_probabilities[index, :n+1, 1])
            axes[1, col].axhline(.5, color="gray", ls="--")
            axes[1, col].set(xlabel="Completed fixations", ylabel="Stop probability", ylim=(0, 1))
    fig.savefig(output / "path_utility_examples.png", dpi=180)
    plt.close(fig)


def analyze(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    paths = {v: result_path(args.output_dir, v, args.dataset, args.seed) for v in args.variants}
    hashes = {v: hashlib.sha256(path.read_bytes()).hexdigest() for v, path in paths.items()}
    frozen_path = args.output_dir / f"selection_{args.dataset}_seed-{args.seed}.json"
    if args.subset == "test":
        frozen = json.loads(frozen_path.read_text())
        if frozen["checkpoint_hashes"] != hashes:
            raise ValueError("Freeze these exact checkpoints on validation before evaluating test.")
    target = args.output_dir / "analysis" / args.dataset / f"seed-{args.seed}" / args.subset
    target.mkdir(parents=True, exist_ok=True)
    rows, distributions, terminal_rows, all_metrics = [], {}, [], {}
    for variant, path in paths.items():
        model, geometry, result = load_fitted_model(path, args.device)
        prepared = load_dataset(args.dataset, result["config"], subsets_to_load=(args.subset,))
        tensors = make_tensors(prepared, result["config"], args.device)[args.subset]
        metrics = evaluate_model(model, tensors, prepared["subsets"][args.subset], geometry, 128)
        all_metrics[variant] = metrics
        real = tensors.lengths.cpu().numpy()
        variant_dir = target / variant
        variant_dir.mkdir(exist_ok=True)
        if model.belief.learn_prior:
            initial = model.belief.prior.detach().cpu().numpy()
            learned = model.belief.prior_logits.softmax(-1).detach().cpu().numpy()
            pd.DataFrame(learned, index=[1, 2, 3], columns=range(1, 7)).to_csv(variant_dir / "learned_prior.csv")
            fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), layout="constrained")
            for depth, ax in enumerate(axes):
                ax.bar(np.arange(1, 7)-.18, initial[depth], width=.36, color="gray", alpha=.4, label="Train initialization")
                ax.bar(np.arange(1, 7)+.18, learned[depth], width=.36, color=COLORS[variant], label="Fitted")
                ax.set(title=f"Depth {depth+1}", xlabel="Reward category", ylabel="Prior probability", ylim=(0, 1))
            axes[0].legend(fontsize=8)
            fig.savefig(variant_dir / "learned_prior.png", dpi=180)
            plt.close(fig)
        repetitions, simulated_counts = [], []
        for repetition in range(args.repeats):
            generated = simulate_batch(model, tensors.value_indices, max_fixations=30,
                                       seed=20260930 + repetition)
            repetitions.append(distribution_metrics(real, generated["lengths"], generated["truncated"]))
            simulated_counts.append(generated["lengths"])
            if repetition == 0:
                save_simulated_frame(prepared, generated, variant_dir / f"{args.dataset}.joblib")
        deterministic = simulate_batch(model, tensors.value_indices, max_fixations=30, policy="deterministic")
        save_simulated_frame(prepared, deterministic, variant_dir / "deterministic" / f"{args.dataset}.joblib")
        simulated = np.stack(simulated_counts)
        np.savez_compressed(variant_dir / "fixation_counts.npz", real=real, simulated=simulated)
        distributions[variant] = np.stack([histogram(c) for c in simulated])
        behavior = pd.DataFrame(repetitions)
        behavior.to_csv(variant_dir / "simulation_repeats.csv", index=False)
        pooled_tv = float(abs(histogram(real)-distributions[variant].mean(0)).sum()/2)
        row = dict(variant=variant, best_epoch=result["best_epoch"], parameters=result["parameter_count"],
                   score=predictive_score(metrics, result["train_mean_length"]),
                   real_mean=float(real.mean()), sim_mean=float(behavior["mean"].mean()),
                   sim_mean_sd=float(behavior["mean"].std()), tv=pooled_tv,
                   tv_repeat_mean=float(behavior.tv.mean()), tv_repeat_sd=float(behavior.tv.std()),
                   real_tail=float(np.mean(real > 10)), sim_tail=float(behavior["tail"].mean()),
                   truncated=float(behavior.truncated.mean()),
                   trial_count_correlation=float(np.corrcoef(real, simulated.mean(0))[0, 1]),
                   short_real_mean=float(real[real <= 3].mean()),
                   short_sim_mean=float(simulated[:, real <= 3].mean()))
        for key in ("fixation_top1", "terminal_stop_top1", "choice_top1", "stop_top1", "continue_top1"):
            row[key] = metrics[key]
        rows.append(row)
        terminal_rows.extend(dict(variant=variant, **r) for r in diagnostic(model, tensors, prepared, args.subset, variant_dir))
        print(json.dumps(row), flush=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(target / "comparison.csv", index=False)
    joblib.dump(all_metrics, target / "prediction_metrics.joblib")
    pd.DataFrame(terminal_rows).to_csv(target / "terminal_by_length.csv", index=False)
    if args.freeze:
        if args.subset != "validation":
            raise ValueError("Selection uses validation only.")
        base_tv = summary.set_index("variant").loc[args.reference, "tv"]
        eligible = summary.loc[summary.tv <= base_tv + .02].sort_values(["score", "variant"])
        frozen_path.write_text(json.dumps(dict(selected=eligible.iloc[0].variant, subset="validation",
                                               checkpoint_hashes=hashes, rows=rows), indent=2))
    plot(summary, distributions, histogram(real), terminal_rows, target)


def plot(summary, distributions, real_histogram, terminal_rows, target):
    horizontal = len(summary) > 6
    shape, size = ((2, 2), (12, 10)) if horizontal else ((1, 4), (14, 3.8))
    fig, axes = plt.subplots(*shape, figsize=size, layout="constrained")
    for ax, key, title in zip(axes.flat,
        ("fixation_top1", "terminal_stop_top1", "choice_top1", "stop_top1"),
        ("Exploration accuracy", "Terminal stop accuracy", "Choice accuracy", "Overall stop accuracy")):
        for i, row in enumerate(summary.itertuples()):
            value = getattr(row, key)*100
            if horizontal:
                ax.barh(i, value, color=COLORS[row.variant])
                ax.text(value+1, i, f"{value:.1f}", va="center", fontsize=9)
            else:
                ax.bar(i, value, color=COLORS[row.variant])
                ax.text(i, value+1, f"{value:.1f}", ha="center", fontsize=9)
        labels = [LABELS[v] for v in summary.variant]
        if horizontal:
            ax.set(yticks=range(len(summary)), yticklabels=labels, xlim=(0, 100), title=title, xlabel="Accuracy (%)")
            ax.invert_yaxis()
        else:
            ax.set(xticks=range(len(summary)), xticklabels=labels, ylim=(0, 100), title=title, ylabel="Accuracy (%)")
            ax.tick_params(axis="x", labelrotation=25)
    fig.savefig(target / "1_accuracy.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    x = np.arange(32)
    axes[0].bar(x, real_histogram, color="black", alpha=.18, label="Observed")
    axes[1].plot(x, np.cumsum(real_histogram), color="black", label="Observed")
    for variant, hist in distributions.items():
        mean, low, high = hist.mean(0), *np.quantile(hist, [.1, .9], axis=0)
        style = STYLES.get(variant, "-")
        axes[0].plot(x, mean, color=COLORS[variant], ls=style, label=LABELS[variant])
        axes[0].fill_between(x, low, high, color=COLORS[variant], alpha=.15)
        axes[1].plot(x, np.cumsum(mean), color=COLORS[variant], ls=style, label=LABELS[variant])
    for ax, title, ylabel in zip(axes, ("Fixation count", "Cumulative distribution"), ("Probability", "Cumulative probability")):
        ax.set(xlabel="Fixation count (31 = overflow)", ylabel=ylabel, title=title, xlim=(-.5, 31.5))
        ax.legend(fontsize=8)
    fig.savefig(target / "2_fixation_count.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    frame = pd.DataFrame(terminal_rows)
    for variant in summary.variant:
        part = frame.loc[frame.variant == variant]
        ax.plot(part.group, part.terminal_accuracy*100, "o-", color=COLORS[variant], label=LABELS[variant])
    ax.set(xlabel="Observed fixation count", ylabel="Terminal stop accuracy (%)", ylim=(0, 100))
    ax.legend()
    fig.savefig(target / "3_terminal_by_length.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--variants", nargs="+", choices=CANDIDATES, default=VARIANTS)
    parser.add_argument("--reference", choices=CANDIDATES, default="baseline")
    parser.add_argument("--subset", choices=("validation", "test"), default="validation")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--freeze", action="store_true")
    analyze(parser.parse_args())


if __name__ == "__main__":
    main()
