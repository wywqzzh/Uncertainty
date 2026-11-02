#!/usr/bin/env python
"""Preview a signed subtree-choice psychometric curve from real behavior."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
import matplotlib.pyplot as plt
from scripts.paper.figure1.analyze import GROUPS, CONDITIONS, file_hash
from scripts.paper.figure1.plot import set_style, COLORS, MARKERS, heading, axes_in, CONDITION_NAMES
from scripts.descriptive.bayesian_dynamic_decision.common import DATASET_PATHS, select_trials
from uncertainty.task import make_geometry


def logistic_fit(difference, choice):
    """Two-parameter Bernoulli fit to unbinned task choices; no fixed side bias."""
    levels, inverse = np.unique(difference, return_inverse=True)
    count = np.bincount(inverse)
    hits = np.bincount(inverse, weights=choice)
    design = np.c_[np.ones(len(levels)), levels / 4.0]

    def loss(beta):
        z = design @ beta
        return np.sum(count * np.logaddexp(0.0, z) - hits * z)

    def gradient(beta):
        return design.T @ (count * expit(design @ beta) - hits)

    def hessian(beta):
        p = expit(design @ beta)
        return design.T @ ((count * p * (1 - p))[:, None] * design)

    fit = minimize(
        loss, np.zeros(2), jac=gradient, hess=hessian, method="trust-exact", options={"gtol": 1e-8}
    )
    if np.linalg.norm(gradient(fit.x)) > 1e-5:
        raise RuntimeError(f"Psychometric fit did not converge: {fit.message}")
    return fit.x[0], fit.x[1] / 4.0, loss(fit.x)


def analyze(samples=2000, seed=1234, output_dir=None):
    paths = make_geometry(1.0).paths
    trials, sources = [], []
    for monkey, (_, prefix, reference) in GROUPS.items():
        for condition in CONDITIONS:
            dataset = reference if condition == "reference" else f"{prefix}-{condition}_dedup"
            path = DATASET_PATHS[dataset]
            frame = select_trials(joblib.load(path), path.stem, 2.4)
            rewards = np.asarray(frame.node_values.tolist())[:, paths - 1].sum(-1)
            trials.append(
                pd.DataFrame(
                    dict(
                        monkey=monkey,
                        condition=condition,
                        trial_uid=frame.trial_uid,
                        session_id=frame.session_id.astype(str),
                        difference=rewards[:, :4].max(1) - rewards[:, 4:].max(1),
                        choose_left=[int(p[0] == 1) for p in frame.chosen_path],
                    )
                )
            )
            sources.append(dict(path=str(path), sha256=file_hash(path)))
    trials = pd.concat(trials, ignore_index=True)
    points, fits = [], []
    rng = np.random.default_rng(seed)
    for index, monkey in enumerate(GROUPS):
        rows = trials.loc[trials.monkey.eq(monkey)]
        mask_sessions = sorted(rows.loc[rows.condition.ne("reference"), "session_id"].unique())
        mask_weights = rng.multinomial(
            len(mask_sessions), np.full(len(mask_sessions), 1 / len(mask_sessions)), samples
        )
        reference_rng = np.random.default_rng(seed + 100 + index)
        for condition in CONDITIONS:
            part = rows.loc[rows.condition.eq(condition)]
            if condition == "reference":
                sessions = sorted(part.session_id.unique())
                weights = reference_rng.multinomial(
                    len(sessions), np.full(len(sessions), 1 / len(sessions)), samples
                )
            else:
                sessions, weights = mask_sessions, mask_weights
            intercept, slope, nll = logistic_fit(part.difference.to_numpy(), part.choose_left.to_numpy())
            fits.append(
                dict(
                    monkey=monkey,
                    condition=condition,
                    intercept=intercept,
                    slope=slope,
                    nll=nll,
                    n=len(part),
                )
            )
            for difference, group in part.groupby("difference"):
                if len(sessions) == 1:
                    # For a binary response, binomial counts exactly implement
                    # the empirical trial bootstrap of the within-bin mean.
                    bootstrap = reference_rng.binomial(
                        len(group), group.choose_left.mean(), samples
                    ) / len(group)
                    bootstrap_unit = "trial (single stored session)"
                else:
                    summary = (
                        group.groupby("session_id")
                        .choose_left.agg(["sum", "count"])
                        .reindex(sessions, fill_value=0)
                    )
                    denominator = weights @ summary["count"].to_numpy()
                    bootstrap = np.divide(
                        weights @ summary["sum"].to_numpy(),
                        denominator,
                        out=np.full(samples, np.nan),
                        where=denominator > 0,
                    )
                    bootstrap_unit = "session"
                low, high = np.nanquantile(bootstrap, [0.025, 0.975])
                points.append(
                    dict(
                        monkey=monkey,
                        condition=condition,
                        difference=int(difference),
                        mean=group.choose_left.mean(),
                        lower=low,
                        upper=high,
                        n=len(group),
                        bootstrap_unit=bootstrap_unit,
                        displayed=len(group) >= 20 and abs(difference) <= 6,
                    )
                )
    output = Path(output_dir) if output_dir is not None else ROOT / "data/paper/figure1"
    output.mkdir(parents=True, exist_ok=True)
    trials.to_csv(output / "side_choice_trials.csv", index=False)
    pd.DataFrame(points).to_csv(output / "side_choice_points.csv", index=False)
    pd.DataFrame(fits).to_csv(output / "side_choice_fits.csv", index=False)
    (output / "side_choice_metadata.json").write_text(
        json.dumps(
            dict(
                sources=sources,
                seed=seed,
                bootstrap_samples=samples,
                scope="All legal trials; reference separate; Yaya mask MVB radius=2.4",
                reference="Xixi5 and Yaya20; independent from mask c1",
                reference_bootstrap="Session clusters; Xixi5 single stored session uses trial bootstrap",
                stimulus="max(left path rewards) - max(right path rewards)",
                outcome="chosen_path[0] == 1",
                curve="expit(intercept + slope * difference)",
                display="Common -6 to +6 range; empirical bins n>=20; no invented zero-difference point",
                uncertainty="Empirical-point 95% session bootstrap intervals; no fitted-curve confidence band",
                interpretation="Subtree choice, not eight-path optimal-choice accuracy",
            ),
            indent=2,
        )
        + "\n"
    )
    return pd.DataFrame(points), pd.DataFrame(fits)


def draw_panel(fig, rect, points, fits):
    heading(fig, rect, "c", "Subtree choice psychometric curves")
    grid = np.linspace(-6, 6, 301)
    for j, monkey in enumerate(GROUPS):
        ax = axes_in(fig, rect, [0.04 + j * 0.52, 0.16, 0.43, 0.74])
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(0.5, color="#AAAAAA", lw=0.5, ls=":")
        ax.axvline(0, color="#AAAAAA", lw=0.5, ls=":")
        for condition in CONDITIONS:
            part = points.loc[
                points.monkey.eq(monkey) & points.condition.eq(condition) & points.displayed
            ]
            fit = fits.loc[fits.monkey.eq(monkey) & fits.condition.eq(condition)].iloc[0]
            ax.plot(grid, expit(fit.intercept + fit.slope * grid), color=COLORS[condition], lw=0.85)
            # Point intervals are empirical; the fitted line has no shaded band.
            ax.vlines(
                part.difference, part.lower, part.upper, color=COLORS[condition], lw=0.55, alpha=0.65
            )
            ax.plot(
                part.difference,
                part["mean"],
                ls="none",
                marker=MARKERS[condition],
                color=COLORS[condition],
                ms=2.5,
            )
        ax.set_title(monkey, loc="left", pad=2)
        ax.set_xlim(-6.3, 6.3)
        ax.set_ylim(0, 1)
        ax.set_xticks([-6, -3, 0, 3, 6])
        ax.set_yticks([0, 0.5, 1])
        ax.set_xlabel("Best left − best right path reward")
        ax.set_ylabel("P(choose left subtree)")


def plot(points, fits):
    set_style()
    fig = plt.figure(figsize=(183 / 25.4, 78 / 25.4))
    draw_panel(fig, (0.06, 0.17, 0.89, 0.68), points, fits)
    from matplotlib.lines import Line2D

    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=COLORS[c],
                marker=MARKERS[c],
                ms=3,
                lw=0.8,
                label=CONDITION_NAMES[c],
            )
            for c in CONDITIONS
        ],
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=6,
    )
    output = ROOT / "figures/paper/figure1/alternatives"
    output.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(output / f"c_subtree_psychometric.{suffix}", dpi=450)
    plt.close(fig)
    (output / "caption.md").write_text(
        """# Alternative panel c | Signed subtree-choice psychometric curves

Difference is the objective best left-path reward minus the best right-path reward.
The response is whether the monkey selected a left-side path. Each curve is an
unconstrained-intercept two-parameter logistic fit to all unbinned trials of that
monkey and contrast. Points and vertical lines show empirical fractions and 95%
session-bootstrap intervals; Xixi no-mask uses trial bootstrap because only one
stored session label is available. No mask is one of the five visual conditions and is not merged with c=1.
Fitted lines have no confidence bands. Only bins
with n≥20 in the common −6…6 display range are drawn. Source data retain all bins.
There are no zero-difference trials; the fitted value at zero is interpolation.
The plots describe root-subtree choice and side bias, not eight-path optimality or
pure sensory sensitivity. This version is also used in main Figure 1 panel c.
"""
    )
    print(output / "c_subtree_psychometric.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    plot(*analyze(args.bootstrap_samples, args.seed))
