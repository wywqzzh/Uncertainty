"""Matched terminal-belief examples: two correct and two incorrect trials per monkey."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter

from analysis.comparison.four_models.accuracy import MODELS, plt
from uncertainty.data.datasets import load_dataset, path_targets
from uncertainty.data.tensors import TrialTensors
from uncertainty.evaluation.prediction import predict
from uncertainty.paths import ROOT
from uncertainty.training.checkpoint import load_fitted_model

MONKEY, PREDICTED, BEST = "#0072B2", "#8E44AD", "#D55E00"


def load_contexts(only_posterior=False, low_contrast=False):
    contexts = {}
    for monkey in ("xixi", "yaya"):
        reference = {}
        for model, _, _, _ in MODELS:
            if only_posterior and model != "posterior":
                continue
            for partition in ("no_mask", "mask"):
                folder = (
                    ROOT
                    / "exploration/bayesian_dynamic_decision_posterior_two_confirmation"
                    / monkey
                    / partition
                    if model == "posterior"
                    else ROOT
                    / "exploration/bayesian_dynamic_decision_choice_confirmation_standard"
                    / monkey
                    / partition
                    / model
                )
                record = joblib.load(folder / "fit.joblib")
                for dataset in record["config"]["model"]["joint_contrast"]["datasets"]:
                    if low_contrast and not any(f'-c{c}_' in dataset for c in ('0.125', '0.0625')):
                        continue
                    data = load_dataset(
                        dataset,
                        record["config"],
                        split={"validation": record["split"][dataset]["validation"]},
                    )
                    trials = data["subsets"]["validation"]["trials"]
                    signature = (
                        trials.trial_ids,
                        trials.node_values,
                        trials.fixations,
                        trials.lengths,
                        trials.chosen_paths,
                    )
                    if dataset in reference:
                        for a, b in zip(signature, reference[dataset]):
                            np.testing.assert_array_equal(a, b)
                    else:
                        reference[dataset] = signature
                    prediction = joblib.load(folder / "validation" / dataset / "prediction.joblib")
                    targets = path_targets(trials, data["geometry"])
                    hits = prediction.choice_probabilities.argmax(-1) == targets
                    np.testing.assert_allclose(
                        hits.mean(), record["validation"]["conditions"][dataset]["choice_top1"], atol=1e-12
                    )
                    contexts[monkey, model, dataset] = dict(
                        trials=trials,
                        geometry=data["geometry"],
                        prediction=prediction,
                        hits=hits,
                        targets=targets,
                        checkpoint=str(folder / "fit.joblib"),
                        best_epoch=record["best_epoch"],
                    )
    return contexts


def select_examples(contexts, seed):
    rng = np.random.default_rng(seed)
    selected, support = [], []
    for monkey in ("xixi", "yaya"):
        candidates = {True: [], False: []}
        for m, kind, dataset in sorted(contexts):
            if m != monkey or kind != "posterior":
                continue
            base = contexts[m, kind, dataset]
            trials = base["trials"]
            hits = np.stack([contexts[monkey, model, dataset]["hits"] for model, *_ in MODELS])
            eligible = (trials.lengths >= 3) & (trials.lengths <= 12)
            for correct in (True, False):
                mask = eligible & (hits.all(0) if correct else (~hits).all(0))
                support.append(
                    dict(monkey=monkey, dataset=dataset, correct=correct, eligible_trials=int(mask.sum()))
                )
                candidates[correct].extend((dataset, int(i)) for i in np.flatnonzero(mask))
        for correct in (True, False):
            used_conditions = set()
            pool = candidates[correct]
            picks = 0
            for position in rng.permutation(len(pool)):
                dataset, index = pool[position]
                if dataset in used_conditions:
                    continue
                used_conditions.add(dataset)
                picks += 1
                selected.append(
                    dict(monkey=monkey, dataset=dataset, index=index, correct=correct, example=picks)
                )
                if picks == 2:
                    break
            if picks != 2:
                raise ValueError("Not enough distinct conditions for matched examples.")
    return selected, support


def path_distributions(belief, paths):
    # Independent NumPy convolution of the cached 14 x 6 terminal belief.
    result = np.stack(
        [np.convolve(np.convolve(belief[a - 1], belief[b - 1]), belief[c - 1]) for a, b, c in paths]
    )
    np.testing.assert_allclose(result.sum(-1), 1, atol=2e-12)
    np.testing.assert_allclose(
        result @ np.arange(3, 19), (belief @ np.arange(1, 7))[paths - 1].sum(-1), atol=2e-12
    )
    return result


def posterior_special_examples(contexts, lower_actual_reward=False):
    """Find erroneous probability winners with lower mean and higher path entropy."""
    candidates = []
    for (monkey, _, dataset), context in contexts.items():
        trials, prediction = context['trials'], context['prediction']
        for i in np.flatnonzero(~context['hits']):
            pmf = path_distributions(prediction.beliefs[i, trials.lengths[i]], context['geometry'].paths)
            means = pmf @ np.arange(3, 19)
            entropy = -(pmf * np.log(np.maximum(pmf, 1e-300))).sum(-1) / np.log(16)
            prob = prediction.choice_probabilities[i]
            winner, chosen = int(prob.argmax()), int(context['targets'][i])
            rewards = trials.node_values[i][context['geometry'].paths - 1].sum(-1)
            for alternative in np.flatnonzero(
                (means > means[winner] + 1e-9)
                & (entropy < entropy[winner] - 1e-9)
                & (prob < prob[winner] - 1e-9)
            ):
                if lower_actual_reward and (
                    alternative != chosen or rewards[winner] >= rewards[alternative]
                ):
                    continue
                candidates.append(
                    dict(
                        monkey=monkey,
                        dataset=dataset,
                        index=int(i),
                        trial_uid=int(trials.trial_ids[i]),
                        length=int(trials.lengths[i]),
                        predicted_path=winner + 1,
                        alternative_path=int(alternative) + 1,
                        monkey_path=chosen + 1,
                        alternative_is_monkey=bool(alternative == chosen),
                        predicted_reward=float(rewards[winner]),
                        alternative_reward=float(rewards[alternative]),
                        predicted_probability=float(prob[winner]),
                        alternative_probability=float(prob[alternative]),
                        predicted_mean=float(means[winner]),
                        alternative_mean=float(means[alternative]),
                        predicted_entropy=float(entropy[winner]),
                        alternative_entropy=float(entropy[alternative]),
                        contrast_score=float(
                            (means[alternative] - means[winner])
                            * (entropy[winner] - entropy[alternative])
                            * (prob[winner] - prob[alternative])
                            * ((rewards[alternative] - rewards[winner]) if lower_actual_reward else 1)
                        ),
                    )
                )
    selected = []
    for monkey in ('xixi', 'yaya'):
        pool = sorted(
            [r for r in candidates if r['monkey'] == monkey],
            key=lambda r: (r['alternative_is_monkey'], r['contrast_score']),
            reverse=True,
        )
        used_trials, used_conditions = set(), set()
        for distinct in (False,) if lower_actual_reward else (True, False):
            for row in pool:
                key = (row['dataset'], row['trial_uid'])
                if key in used_trials or (distinct and row['dataset'] in used_conditions):
                    continue
                selected.append(dict(row, correct=False, example=len(used_trials) + 1, special=True))
                used_trials.add(key)
                used_conditions.add(row['dataset'])
                if len(used_trials) == 2:
                    break
            if len(used_trials) == 2:
                break
        if len(used_trials) != 2:
            raise ValueError(f'Fewer than two qualifying posterior errors for {monkey}')
    return selected, candidates


def draw_tree(ax, geometry, belief, values, fixations, chosen, predicted, optimal):
    xy = geometry.coordinates / np.linalg.norm(geometry.coordinates[1])
    xy = xy * np.array([1.25, 1.65])
    ax.set(xlim=(-4.1, 4.1), ylim=(-3.25, 2.9), aspect="equal")
    ax.axis("off")
    edges = {(a, b) for path in geometry.paths for a, b in zip([0, *path[:-1]], path)}
    for a, b in edges:
        ax.plot(xy[[a, b], 0], xy[[a, b], 1], color="#D1D5D8", lw=2.5, zorder=0)
    for path_id, color, style in ((chosen, MONKEY, "-"), (predicted, PREDICTED, "--")):
        if path_id == predicted and predicted == chosen and color == PREDICTED:
            continue
        nodes = [0, *geometry.paths[path_id]]
        ax.plot(xy[nodes, 0], xy[nodes, 1], color=color, lw=2.5, ls=style, zorder=1)
    ax.scatter(*xy[0], s=25, color=".3", zorder=2)
    for node in range(1, 15):
        x, y = xy[node]
        edge = MONKEY if node == geometry.paths[chosen, -1] else ".35"
        ax.scatter(x, y, s=570, facecolor="white", edgecolor=edge, linewidth=2.2, zorder=3)
        ax.text(x, y, str(node), ha="center", va="center", fontsize=12, weight="bold", zorder=4)
        ax.text(
            x,
            y - 0.23,
            f"r={int(values[node - 1])}",
            ha="center",
            fontsize=9,
            color=".3",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.3),
        )
        visits = np.flatnonzero(fixations == node) + 1
        if len(visits):
            ax.text(
                x + 0.23,
                y + 0.19,
                ",".join(map(str, visits)),
                fontsize=7,
                color=".35",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.2),
            )
        mini = ax.inset_axes([x - 0.36, y - 0.66, 0.72, 0.30], transform=ax.transData)
        mini.bar(np.arange(1, 7), belief[node - 1], color="#6E8FA3", width=0.82)
        mini.set(xlim=(0.4, 6.6), ylim=(0, 1), xticks=range(1, 7), yticks=[0, 1])
        mini.tick_params(labelsize=6, pad=1, length=1.5)
        mini.spines[["top", "right"]].set_visible(False)
        mini.spines[["left", "bottom"]].set_linewidth(0.5)
    for p in optimal:
        x, y = xy[geometry.paths[p, -1]]
        ax.scatter(x + 0.27, y, marker="*", color=BEST, s=110, zorder=5)
    x, y = xy[geometry.paths[predicted, -1]]
    ax.scatter(x - 0.27, y, marker="D", facecolor="none", edgecolor=PREDICTED, s=55, zorder=5)
    handles = [
        Line2D([], [], color=MONKEY, lw=2, label="Monkey choice"),
        Line2D([], [], color=PREDICTED, ls="--", marker="D", mfc="none", label="Model Top1"),
        Line2D([], [], color=BEST, ls="none", marker="*", ms=9, label="Objective best"),
    ]
    ax.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.075), ncol=3, fontsize=9, frameon=False
    )


def draw_example(context, selection, model, label, output):
    trials, geometry, prediction = context["trials"], context["geometry"], context["prediction"]
    i = selection["index"]
    length = int(trials.lengths[i])
    fixations = trials.fixations[i, :length]
    if prediction.beliefs is None:
        fitted, _, record = load_fitted_model(context["checkpoint"])
        condition = record["config"]["model"]["joint_contrast"]["datasets"].index(selection["dataset"])
        tensors = TrialTensors.from_trials(
            trials, geometry, record["config"]["model"]["belief"]["value_levels"]
        )
        replay = predict(fitted, tensors.select(slice(i, i + 1)), 1, condition=condition)
        np.testing.assert_allclose(
            replay.choice_probabilities[0], prediction.choice_probabilities[i], atol=1e-12
        )
        np.testing.assert_allclose(
            replay.stop_probabilities[0, : length + 1],
            prediction.stop_probabilities[i, : length + 1],
            atol=1e-12,
        )
        belief = replay.beliefs[0, length]
    else:
        belief = prediction.beliefs[i, length]
    np.testing.assert_allclose(belief.sum(-1), 1, atol=2e-12)
    pmf = path_distributions(belief, geometry.paths)
    probabilities = prediction.choice_probabilities[i]
    np.testing.assert_allclose(probabilities.sum(), 1, atol=2e-12)
    chosen, predicted = int(context["targets"][i]), int(probabilities.argmax())
    assert (chosen == predicted) == selection["correct"]
    actual_rewards = trials.node_values[i][geometry.paths - 1].sum(-1)
    optimal = np.flatnonzero(actual_rewards == actual_rewards.max())
    means = pmf @ np.arange(3, 19)
    entropies = -(pmf * np.log(np.maximum(pmf, 1e-300))).sum(-1) / np.log(16)
    contrast = (
        selection["dataset"].split("-c")[1].split("_")[0] if "-c" in selection["dataset"] else "No mask"
    )
    status = "Correct" if selection["correct"] else "Incorrect"
    uid = int(trials.trial_ids[i])
    fig = plt.figure(figsize=(23, 10.5))
    grid = fig.add_gridspec(
        1, 3, width_ratios=[1.45, 1.12, 0.42], left=0.025, right=0.975, bottom=0.17, top=0.78, wspace=0.30
    )
    tree, heat, bars = [fig.add_subplot(grid[0, k]) for k in range(3)]
    draw_tree(tree, geometry, belief, trials.node_values[i], fixations, chosen, predicted, optimal)
    tree.set_title("Node beliefs at the observed stopping state", fontsize=14, pad=43)
    im = heat.imshow(pmf, cmap="Blues", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    for p in range(8):
        for r in range(16):
            heat.text(
                r,
                p,
                f"{100 * pmf[p, r]:.0f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if pmf[p, r] > 0.55 else ".22",
            )
        heat.add_patch(Rectangle((int(actual_rewards[p]) - 3.5, p - 0.5), 1, 1, fill=False, ec=".25", lw=1))
    heat.add_patch(Rectangle((-0.5, chosen - 0.5), 16, 1, fill=False, ec=MONKEY, lw=2))
    if predicted != chosen:
        heat.add_patch(Rectangle((-0.5, predicted - 0.5), 16, 1, fill=False, ec=PREDICTED, lw=2, ls="--"))
    heat.set(
        xticks=range(16),
        xticklabels=range(3, 19),
        yticks=range(8),
        yticklabels=[
            f"P{p+1}: "
            + "–".join(map(str, path))
            + f"\nR={actual_rewards[p]:.0f}  μ={means[p]:.2f}  H={entropies[p]:.2f}"
            for p, path in enumerate(geometry.paths)
        ],
        xlabel="Path total reward",
        title="Path belief  P(R = r)",
    )
    heat.tick_params(axis="y", length=0, labelsize=10)
    heat.tick_params(axis="x", labelsize=9)
    for p, tick in enumerate(heat.get_yticklabels()):
        if p == chosen:
            tick.set_color(MONKEY)
            tick.set_weight("bold")
        elif p == predicted:
            tick.set_color(PREDICTED)
            tick.set_weight("bold")
    heat.set_xticks(np.arange(-0.5, 16, 1), minor=True)
    heat.set_yticks(np.arange(-0.5, 8, 1), minor=True)
    heat.grid(which="minor", color="white", lw=0.5)
    heat.tick_params(which="minor", length=0)
    colors = [MONKEY if p == chosen else PREDICTED if p == predicted else "#AFB7BD" for p in range(8)]
    bars.barh(range(8), probabilities, color=colors, height=0.58)
    bars.set(ylim=(7.5, -0.5), xlim=(0, 1.18), yticks=[], xlabel="Choice probability", title="Model choice")
    bars.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    bars.xaxis.set_major_formatter(PercentFormatter(1))
    bars.grid(axis="x", color=".93", zorder=0)
    bars.set_axisbelow(True)
    for p, value in enumerate(probabilities):
        bars.text(
            value + 0.02,
            p,
            f"{value:.1%}",
            va="center",
            fontsize=10,
            color=colors[p] if p in (chosen, predicted) else ".25",
        )
        if p in optimal:
            bars.plot(1.10, p, marker="*", ms=10, color=BEST)
    bars.spines[["top", "right", "left"]].set_visible(False)
    cax = fig.add_axes([heat.get_position().x0, 0.09, heat.get_position().width, 0.016])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.ax.xaxis.set_major_formatter(PercentFormatter(1))
    cb.set_label("Belief probability · cells: % · black box: actual reward", fontsize=10)
    fig.text(
        0.025,
        0.955,
        f"{selection['monkey'].capitalize()}  |  {label}  |  {contrast if contrast == 'No mask' else 'c=' + contrast}  |  Trial {uid}  |  {status} prediction",
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.025,
        0.907,
        f"Monkey: P{chosen+1} (reward {actual_rewards[chosen]:.0f})   |   Model: P{predicted+1}   |   Objective best: "
        + ", ".join(f"P{p+1}" for p in optimal)
        + f"   |   P(monkey choice)={probabilities[chosen]:.1%}   |   P(STOP)={prediction.stop_probabilities[i,length,1]:.1%}",
        fontsize=13,
    )
    fig.text(0.025, 0.86, f"Observed fixations ({length}): " + " → ".join(map(str, fixations)), fontsize=16)
    if selection.get('special'):
        alt = selection['alternative_path'] - 1
        fig.text(
            0.025,
            0.027,
            f"P{predicted+1} (model): R={actual_rewards[predicted]:.0f}, μ={means[predicted]:.2f}, H={entropies[predicted]:.3f}, q={probabilities[predicted]:.1%}"
            f"   vs   P{alt+1}: R={actual_rewards[alt]:.0f}, μ={means[alt]:.2f}, H={entropies[alt]:.3f}, q={probabilities[alt]:.1%}"
            "   |   H: path entropy / log(16); lower = more certain",
            fontsize=11,
            color=PREDICTED,
        )
    fig.text(
        0.025,
        0.055,
        "Node mini-bars: rewards 1–6, probability 0–1. Small node labels: visit order; r: actual reward.\n"
        "Model-inferred terminal beliefs after the actual fixation history; not directly measured monkey beliefs.",
        fontsize=10,
        color=".35",
    )
    destination = output / selection["monkey"] / model
    destination.mkdir(parents=True, exist_ok=True)
    filename = f"{status.lower()}_{selection['example']}_{contrast}_trial-{uid}.png"
    fig.savefig(destination / filename, dpi=170)
    plt.close(fig)
    return dict(
        monkey=selection["monkey"],
        model=model,
        dataset=selection["dataset"],
        trial_uid=uid,
        correct=selection["correct"],
        length=length,
        fixations=fixations.tolist(),
        monkey_path=chosen + 1,
        predicted_path=predicted + 1,
        best_paths=(optimal + 1).tolist(),
        monkey_choice_probability=float(probabilities[chosen]),
        choice_probabilities=probabilities.tolist(),
        node_beliefs=belief.tolist(),
        path_beliefs=pmf.tolist(),
        checkpoint=context["checkpoint"],
        best_epoch=context["best_epoch"],
        image=str(destination / filename),
    )


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "exploration/bayesian_dynamic_decision_four_model_comparison/trial_examples",
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        '--posterior-special',
        action='store_true',
        help='Replace posterior error examples with mean/entropy probability reversals.',
    )
    parser.add_argument(
        '--lower-actual-reward',
        action='store_true',
        help='Also require model winner to have lower actual reward than monkey choice; rank without condition diversity.',
    )
    parser.add_argument('--low-contrast', action='store_true', help='Only use c0.125 and c0.0625 examples.')
    args = parser.parse_args()
    if args.lower_actual_reward and not args.posterior_special:
        parser.error('--lower-actual-reward requires --posterior-special')
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    contexts = load_contexts(only_posterior=args.posterior_special, low_contrast=args.low_contrast)
    if args.posterior_special:
        selected, candidates = posterior_special_examples(contexts, args.lower_actual_reward)
        old = json.loads((args.output / 'examples.json').read_text())
        removed = [r for r in old['results'] if r['model'] == 'posterior' and not r['correct']]
        retained = [r for r in old['results'] if r not in removed]
        new = [
            draw_example(
                contexts[s['monkey'], 'posterior', s['dataset']],
                s,
                'posterior',
                'Posterior probability',
                args.output,
            )
            for s in selected
        ]
        for r in removed:
            if r['image'] not in {n['image'] for n in new}:
                Path(r['image']).unlink()
        old['results'] = retained + new
        old['posterior_error_selection'] = dict(
            rule='Validation errors: model Top1 has lower mean AND higher normalized path entropy than another lower-probability path. Prefer monkey-chosen alternative, rank by product of mean/entropy/probability gaps, prefer distinct conditions. All lengths eligible. Illustrative selection, not error prevalence.',
            selected=selected,
        )
        if args.lower_actual_reward:
            old['posterior_error_selection'][
                'rule'
            ] = 'Validation errors: model Top1 has strictly lower actual reward and belief mean, higher normalized path entropy, and higher probability than monkey choice. Rank by product of actual reward, mean, entropy and probability gaps; two highest distinct trials per monkey, no condition diversification. Illustrative selection, not error prevalence.'
        old['posterior_error_selection']['conditions'] = ['0.125', '0.0625'] if args.low_contrast else 'all'
        (args.output / 'examples.json').write_text(json.dumps(old, indent=2) + '\n')
        pd.DataFrame(candidates).to_csv(args.output / 'posterior_special_candidates.csv', index=False)
        pd.DataFrame(selected).to_csv(args.output / 'posterior_special_selected.csv', index=False)
        pd.DataFrame(
            [
                {
                    k: v
                    for k, v in r.items()
                    if k not in ('node_beliefs', 'path_beliefs', 'choice_probabilities')
                }
                for r in old['results']
            ]
        ).to_csv(args.output / 'index.csv', index=False)
        print(pd.DataFrame(selected).to_string(index=False))
        return
    selected, support = select_examples(contexts, args.seed)
    previous = (
        json.loads((args.output / 'examples.json').read_text())['results']
        if (args.output / 'examples.json').exists()
        else []
    )
    pd.DataFrame(support).to_csv(args.output / "candidate_counts.csv", index=False)
    results = []
    for selection in selected:
        for kind, label, _, _ in MODELS:
            results.append(
                draw_example(
                    contexts[selection["monkey"], kind, selection["dataset"]],
                    selection,
                    kind,
                    label,
                    args.output,
                )
            )
        print(
            f"Rendered {selection['monkey']} {selection['dataset']} {'correct' if selection['correct'] else 'incorrect'} across four models",
            flush=True,
        )
    (args.output / "examples.json").write_text(
        json.dumps(
            dict(
                subset="validation",
                selection_seed=args.seed,
                selection_rule="Same four trials per monkey across models: two unanimously correct and two unanimously incorrect; true fixation length 3..12. Fixed-seed shuffle, distinct conditions within each correctness category. Illustrations selected by outcome, not an estimate of error prevalence.",
                conditions=['0.125', '0.0625'] if args.low_contrast else 'all',
                results=results,
            ),
            indent=2,
        )
        + "\n"
    )
    pd.DataFrame(
        [
            {
                k: v
                for k, v in r.items()
                if k not in ("node_beliefs", "path_beliefs", "choice_probabilities")
            }
            for r in results
        ]
    ).to_csv(args.output / "index.csv", index=False)
    assert len(results) == 32
    for old in previous:
        if old['image'] not in {r['image'] for r in results}:
            Path(old['image']).unlink(missing_ok=True)
    print(f"Saved {len(results)} PNGs to {args.output}")


if __name__ == "__main__":
    main()
