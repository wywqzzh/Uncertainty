"""Fit the tree-history gaze policy and estimate uncertainty in history coefficients."""

import json
from argparse import ArgumentParser
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from uncertainty.data.datasets import DATASET_PATHS, DATASETS
from uncertainty.data.splits import select_trials
from uncertainty.models.tree_search import (
    HISTORY_TERMS,
    N_STATIC,
    TARGETS,
    build_choices,
    clustered_covariance,
    coefficient_inference,
    fit_history,
    fit_static,
    transition_counts,
    wald_test,
)
from uncertainty.paths import ROOT

OUTPUT = ROOT / "exploration/tree_history_search_pairwise"
SPLITS = ROOT / "bak/data/paper/figure2/transition"
CONDITIONS = ("reference", "c1", "c0.25", "c0.125", "c0.0625")
LABELS = ("No mask", "1", "0.25", "0.125", "0.0625")
MONKEYS = ("Xixi", "Yaya")
TERM_LABELS = ("Unvisited", "Unvisited, parent seen", "Recency", "Coverage × switch")


def load_partitions(dataset):
    split_path = SPLITS / dataset / "model.joblib"
    source = joblib.load(split_path)
    split = {name: source["split"][name] for name in ("train", "validation")}
    columns = ["trial_uid", "session_id", "fixation_seq", "choice_valid"]
    if "_mask_" in dataset and dataset.startswith("Yaya"):
        columns.append("reveal_radius")
    frame = joblib.load(DATASET_PATHS[dataset])
    frame = frame.loc[frame.trial_uid.isin(split["train"] + split["validation"]), columns]
    frame = select_trials(frame, dataset, yaya_reveal_radius=2.4)
    train, validation = (frame.loc[frame.trial_uid.isin(ids)] for ids in split.values())
    if (
        frame.trial_uid.duplicated().any()
        or len(train) != len(split["train"])
        or len(validation) != len(split["validation"])
        or len(frame) != len(train) + len(validation)
    ):
        raise ValueError(f"TRAIN/VALIDATION selection does not match the saved split for {dataset}.")
    return train, validation, source


def analyze_dataset(dataset):
    train, validation, source = load_partitions(dataset)
    tr = build_choices(train.fixation_seq)
    meta = dict(monkey=source["monkey"], condition=source["condition"], dataset=dataset)
    alpha = source["pseudocount"]
    counts = transition_counts(tr)
    initial, _ = fit_static(counts, alpha)
    baseline, weights, grad_history = fit_history(tr, initial, alpha)
    sessions = train.session_id.to_numpy()[tr.trial]
    if len(np.unique(sessions)) > 1:
        unit, keys = "session", sessions
    else:
        unit, keys = "trial (single stored session)", tr.trial
    _, clusters = np.unique(keys, return_inverse=True)
    covariance, df = clustered_covariance(tr, baseline, weights, clusters, alpha)
    se, statistic, lower, upper, p = coefficient_inference(weights, covariance, df)
    varying = np.any(tr.features != tr.features[:, :1], axis=1)
    inference = dict(cluster_unit=unit, n_clusters=df + 1, df=df, fit_subset="train")
    coefficients = [
        dict(
            **meta,
            **inference,
            term=term,
            coefficient=weights[k],
            se=se[k],
            t_value=statistic[k],
            ci_low=lower[k],
            ci_high=upper[k],
            p_value=p[k],
            informative_events=int(varying[:, k].sum()),
            informative_clusters=len(np.unique(clusters[varying[:, k]])),
        )
        for k, term in enumerate(HISTORY_TERMS)
    ]
    stat, df_num, p_value = wald_test(weights, covariance, list(range(len(weights))), df)
    joint = [dict(**meta, **inference, block="visit_history", f_value=stat, df_num=df_num, p_value=p_value)]

    new, frontier = (tr.features[..., HISTORY_TERMS.index(term)] > 0 for term in ("unvisited", "frontier"))
    informative = frontier.any(axis=1) & (new & ~frontier).any(axis=1)
    fit = dict(
        **meta,
        split_source=str((SPLITS / dataset / "model.joblib").relative_to(ROOT)),
        data_source=str(DATASET_PATHS[dataset].relative_to(ROOT)),
        train_trials=len(train),
        validation_trials=len(validation),
        frontier_contrast_events=int(informative.sum()),
        frontier_contrast_trials=len(np.unique(tr.trial[informative])),
        history_baseline_logits=baseline.tolist(),
        history_weights=dict(zip(HISTORY_TERMS, weights.tolist())),
        covariance=covariance.tolist(),
        pseudocount=alpha,
        max_gradient={"tree_history": grad_history},
    )
    return coefficients, joint, fit


def save_plot(fig, directory, name):
    for extension in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{extension}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_coefficients(coefficients, directory):
    fig, axes = plt.subplots(2, 5, figsize=(12.4, 4.6), sharex=True, sharey=True, layout="constrained")
    y = np.arange(len(HISTORY_TERMS))[::-1]
    for row, monkey in enumerate(MONKEYS):
        for col, (condition, label) in enumerate(zip(CONDITIONS, LABELS)):
            ax = axes[row, col]
            part = coefficients[(coefficients.monkey == monkey) & (coefficients.condition == condition)]
            part = part.set_index("term").loc[list(HISTORY_TERMS)]
            ax.axvline(0, color="#bbbbbb", lw=0.8)
            for pos, r in zip(y, part.itertuples()):
                color = "#0072B2" if r.coefficient > 0 else "#D55E00"
                sig = r.p_holm < 0.05
                ax.errorbar(
                    r.coefficient,
                    pos,
                    xerr=[[r.coefficient - r.ci_low], [r.ci_high - r.coefficient]],
                    fmt="o",
                    color=color,
                    mfc=color if sig else "white",
                    markersize=4,
                    elinewidth=1,
                    capsize=2,
                )
                if sig:
                    ax.text(
                        0.98,
                        pos,
                        "*",
                        transform=ax.get_yaxis_transform(),
                        ha="right",
                        va="center",
                        fontsize=9,
                        clip_on=True,
                    )
            ax.set_title(f"{monkey}  ·  {label}", loc="left", fontsize=10)
            ax.set_yticks(y, TERM_LABELS)
            ax.set_ylim(-0.55, len(HISTORY_TERMS) - 0.45)
            ax.tick_params(axis="x", labelsize=8)
            ax.margins(x=0.16)
    fig.suptitle("Visit history with fitted node-pair baselines", fontsize=14)
    fig.supxlabel("Log-odds coefficient  ·  95% cluster CI  ·  * Holm-adjusted p < .05", fontsize=10)
    save_plot(fig, directory, "history_coefficients")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    tables = args.output_dir / "tables"
    figures = args.output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    results = [analyze_dataset(dataset) for dataset in DATASETS]
    coefficients, joint = (pd.DataFrame([row for result in results for row in result[k]]) for k in range(2))
    for table in (coefficients, joint):
        table["p_holm"] = multipletests(table.p_value.to_numpy(), method="holm")[1]
        table["significant_holm"] = table.p_holm < 0.05
    tables.mkdir(parents=True, exist_ok=True)
    for name, table in (("coefficients", coefficients), ("joint_tests", joint)):
        table.to_csv(tables / f"{name}.csv", index=False)
    (tables / "fits.json").write_text(
        json.dumps(
            dict(
                schema="tree-history-search-pairwise-history-v1",
                history_term_order=HISTORY_TERMS,
                baseline_parameters=N_STATIC,
                candidate_nodes=TARGETS.tolist(),
                fits=[result[-1] for result in results],
            ),
            indent=2,
        )
        + "\n"
    )
    plot_coefficients(coefficients, figures)


if __name__ == "__main__":
    main()
