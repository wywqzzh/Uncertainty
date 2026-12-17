"""Observed and simulated downward gaze choices, conditional on entering a direct child."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from scipy.interpolate import PchipInterpolator
from scipy.special import ndtr
from scipy.stats import t

from paper.figure2.measurements import CONDITIONS
from paper.style import CHANCE, DASH, TEAL
from paper.figure3.behavior import simulation
from paper.figure4.search import TABLES
from paper.figure4.uncertainty import replay_fresh
from paper.samples import all_inputs
from uncertainty.data.datasets import SUBJECTS, group_datasets
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.replay import load_job
from uncertainty.paths import FIGURES, FITS
from uncertainty.task import make_geometry

DATA = TABLES
FIG = FIGURES / "paper/figure4"
STYLES = {
    "left_new": ("Left unvisited only", TEAL, "o"),
    "same": ("Same visit status", "#697784", "s"),
    "right_new": ("Right unvisited only", "#CF660C", "^"),
}


def fork_orientation():
    """Local left is counterclockwise from the incoming tree edge, independent of gaze."""
    xy = make_geometry(1, layout="bhv").coordinates
    directions = {}
    for parent in range(1, 7):
        incoming = xy[parent] - xy[(parent - 1) // 2]
        low = 2 * parent + 1
        cross = (xy[[low, low + 1]] - xy[parent]) @ [-incoming[1], incoming[0]]
        if cross[0] * cross[1] >= 0:
            raise ValueError("Children must straddle the incoming tree edge")
        directions[parent] = (low, low + 1) if cross[0] > 0 else (low + 1, low)
    return directions


FORKS = fork_orientation()


def decisions(sequence, values):
    """Index local left/right consistently for reward, history, and observed next gaze."""
    seen = set()
    previous = 0
    for step, (parent, dest) in enumerate(zip(sequence, sequence[1:]), 1):
        if step > 1 and sequence[step - 2] != parent:
            previous = sequence[step - 2]
        seen.add(parent)
        if parent not in FORKS or dest not in FORKS[parent]:
            continue
        left, right = FORKS[parent]
        if (left in seen) == (right in seen):
            status = "both_seen" if left in seen else "both_new"
        else:
            status = "left_new" if left not in seen else "right_new"
        yield dict(
            step=step,
            parent=parent,
            level=2 if parent <= 2 else 3,
            gap=int(values[left - 1]) - int(values[right - 1]),
            status=status,
            group=status if status in ("left_new", "right_new") else "same",
            picked_left=int(dest == left),
            previous=previous,
            immediate=previous in (left, right),
        )


def trajectory_events(gaze, lengths, values):
    """Keep each trajectory's visit history separate, ignoring all padded entries."""
    return pd.DataFrame.from_records(
        dict(draw=draw, trial=i, **event)
        for draw, row in enumerate(lengths)
        for i, n in enumerate(row)
        for event in decisions(gaze[draw, i, :n], values[i])
    )


def collect(*, simulated=False):
    rows, sources = [], []
    for subject in ("xixi", "yaya"):
        names = group_datasets(SUBJECTS[subject])
        for job in jobs(15, subject):
            if simulated and job.group == "no_mask":
                continue
            model, fit = load_job(job, root=FITS)
            data = all_inputs(fit)
            for k, name in enumerate(fit["config"]["model"]["joint_contrast"]["datasets"]):
                dataset = data[name]
                val = dataset["subsets"]["all"]
                tr = val["trials"]
                info = dict(monkey=subject.capitalize(), condition=CONDITIONS[names.index(name)])
                if simulated:
                    print(f"Reading closed-loop trajectories for {name}", flush=True)
                    gaze, lengths, _ = simulation(
                        "belief_search", fit, name, tr, dataset["geometry"].paths
                    )
                    if len(gaze) != 1:
                        raise ValueError("Expected one simulation draw per task")
                    info["draws"] = len(gaze)
                else:
                    gaze, lengths = tr.fixations[None], tr.lengths[None]
                sources.append(
                    dict(
                        **info,
                        dataset=name,
                        split="all",
                        trials=len(tr.lengths),
                        state_sha256=fit["state_sha256"],
                        fingerprint=dataset["fingerprint"],
                    )
                )
                frame = trajectory_events(gaze, lengths, tr.node_values)
                frame["session"] = np.asarray(val["sessions"])[frame.trial]
                frame["trial_id"] = tr.trial_ids[frame.trial]
                for key, value in info.items():
                    frame[key] = value
                if info["condition"] != "No mask":
                    frame = replay_fresh(model, k, gaze, tr.node_values, frame)
                    # Replay returns lower-ID minus higher-ID, with means normalized by 2.5.
                    sign = frame.parent.map({p: 1 if l < r else -1 for p, (l, r) in FORKS.items()})
                    frame["delta_mu"] *= 2.5 * sign
                    frame["delta_h"] *= sign
                rows.append(frame)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(sources)


def proportion(frame, outcome, rng):
    """Resample intact recording sessions. Do not imply certainty for all-zero/all-one cells."""
    counts = frame.groupby("session")[outcome].agg(["sum", "size"]).to_numpy()
    hits, n = counts.sum(axis=0)
    lo = hi = np.nan
    if len(counts) > 1 and 0 < hits < n:
        resampled = rng.integers(len(counts), size=(10000, len(counts)))
        k, total = counts[resampled].sum(axis=1).T
        lo, hi = np.quantile(k / total, [0.025, 0.975])
    return dict(hits=int(hits), n=int(n), sessions=len(counts), rate=hits / n, lo=lo, hi=hi)


def probit(frame, design):
    fit = sm.GLM(
        frame.picked_left,
        design.astype(float),
        family=sm.families.Binomial(link=sm.families.links.Probit()),
    ).fit(cov_type="cluster", cov_kwds={"groups": frame.session})
    if not fit.converged:
        raise RuntimeError("Probit did not converge")
    margin = t.ppf(0.975, frame.session.nunique() - 1) * fit.bse
    return (
        pd.DataFrame(
            dict(
                estimate=fit.params,
                lo=fit.params - margin,
                hi=fit.params + margin,
                n=len(frame),
                sessions=frame.session.nunique(),
            )
        )
        .rename_axis("term")
        .reset_index()
    )


def curves(mask):
    rng = np.random.default_rng(1234)
    points, fits = [], []
    for monkey, f in mask.groupby("monkey"):
        key = dict(monkey=monkey)
        for group, part in f.groupby("group"):
            fit = probit(part, sm.add_constant(part[["gap"]]))
            fits.append(fit.assign(**key, specification=group))
            for bucket, cell in part.groupby(part.gap.round().clip(-2, 2)):
                points.append(
                    dict(
                        **key,
                        group=group,
                        bucket=bucket,
                        x=cell.gap.mean(),
                        **proportion(cell, "picked_left", rng),
                    )
                )

    return pd.DataFrame(points), pd.concat(fits, ignore_index=True)


def checks_and_controls(mask, *, controls=True):
    rng = np.random.default_rng(1234)
    checks, fits = [], []
    for monkey, f in mask.groupby("monkey"):
        key = dict(monkey=monkey)
        if controls:
            # Secondary check for side bias within a parent and contrast.
            strata = pd.get_dummies(f.parent.astype(str) + "_" + f.condition, dtype=float)
            design = strata.assign(
                gap=f.gap,
                left_new=f.group == "left_new",
                right_new=f.group == "right_new",
                both_seen=f.status == "both_seen",
            )
            adjusted = probit(f, design)
            fits.append(
                adjusted[~adjusted.term.isin(strata)].assign(**key, specification="adjusted")
            )
        one = f[f.group != "same"].copy()
        one["hit"] = one.picked_left == (one.group == "left_new")
        relative = np.where(one.group == "left_new", one.gap, -one.gap)
        for subset, selected in {
            "all": one,
            "lower": one[relative < 0],
            "equal": one[relative == 0],
            "higher": one[relative > 0],
            "from_child": one[one.immediate],
            "other_origin": one[~one.immediate],
        }.items():
            checks.append(
                dict(**key, target="unvisited", subset=subset, **proportion(selected, "hit", rng))
            )
        fresh = f[(f.status == "both_new") & (f.gap != 0)].copy()
        fresh["hit"] = fresh.picked_left == (fresh.gap > 0)
        for subset, selected in [("all", fresh), *fresh.groupby("condition")]:
            checks.append(
                dict(
                    **key,
                    target="higher_both_new",
                    subset=subset,
                    **proportion(selected, "hit", rng),
                )
            )
    return pd.DataFrame(checks), pd.concat(fits, ignore_index=True) if fits else pd.DataFrame()


def entropy_groups(mask, threshold):
    return mask.assign(
        gap=mask.delta_mu,
        group=np.select(
            [mask.delta_h > threshold, mask.delta_h < -threshold],
            ["left_high", "right_high"],
            default="similar",
        ),
    )


def styles_for(belief):
    styles = STYLES
    if belief:
        styles = {
            "left_high": ("Higher entropy on left", TEAL, "o"),
            "similar": ("Similar entropy", "#697784", "s"),
            "right_high": ("Higher entropy on right", "#CF660C", "^"),
        }
    return styles


def legend_handles(belief):
    return [
        Line2D([], [], color=c, marker=m, lw=1.1, ms=3.6, label=label)
        for label, c, m in styles_for(belief).values()
    ]


def draw_curve_panel(ax, monkey, points, fits, *, belief, show_xlabel=True, fine=False):
    styles = styles_for(belief)
    xlabel = (
        "Expected reward difference (left − right)"
        if belief
        else "Reward difference (left − right)"
    )
    ticks = np.arange(-2, 3)
    labels = (
        ["≤−1.5", "(−1.5,\n−0.5)", "[−0.5,\n0.5]", "(0.5,\n1.5)", "≥1.5"]
        if belief
        else ["≤−2", "−1", "0", "1", "≥2"]
    )
    if fine:
        ticks = np.arange(-5, 6)
        labels = [str(i).replace("-", "−") for i in ticks]
    if show_xlabel:
        ax.set_xlabel(xlabel)
    ax.set(
        xlim=(ticks[0] - 0.42, ticks[-1] + 0.42),
        ylim=(-0.055, 1.055),
        xticks=ticks,
        xticklabels=labels,
        yticks=np.linspace(0, 1, 5),
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.axvline(0, color="#D2DCE2", lw=0.55, ls=":")
    ax.axhline(0.5, color=CHANCE, lw=0.55, ls=DASH)
    for group, (_, color, marker) in styles.items():
        d = points[(points.monkey == monkey) & (points.group == group)].sort_values("bucket")
        coef = (
            fits[(fits.monkey == monkey) & (fits.specification == group)].set_index("term").estimate
        )
        # All groups share the bin centres. Map only the display coordinate,
        # preserving the probit prediction at each group's actual mean gap.
        x = np.linspace(d.bucket.min(), d.bucket.max(), 121)
        gap = PchipInterpolator(d.bucket, d.x)(x)
        ax.plot(x, ndtr(coef["const"] + coef["gap"] * gap), lw=1.1, color=color)
        if fine:
            # Draw sparse cells hollow. No point or interval is imputed for empty bins.
            ax.vlines(d.bucket, d.lo, d.hi, lw=0.65, color=color, zorder=3)
            for bound in (d.lo, d.hi):
                ax.hlines(bound, d.bucket - 0.085, d.bucket + 0.085, color=color, lw=0.65)
            for sparse, part in d.groupby(d.n < 20):
                ax.plot(
                    part.bucket, part.rate, marker=marker, ls="none", ms=3.8,
                    mfc="white" if sparse else color, mec=color if sparse else "white",
                    mew=0.85 if sparse else 0.4, zorder=4,
                )
            continue
        ax.errorbar(
            d.bucket,
            d.rate,
            yerr=[d.rate - d.lo, d.hi - d.rate],
            marker=marker,
            linestyle="none",
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.4,
            ms=4.2,
            capsize=1.7,
            elinewidth=0.65,
            zorder=4,
        )


def main():
    events, sources = collect()
    mask = events[events.condition != "No mask"]
    points, fits = curves(mask)
    checks, adjusted = checks_and_controls(mask)
    belief_points, belief_fits = curves(entropy_groups(mask, 0.02))
    thresholds = []
    for epsilon in (0.01, 0.02, 0.05):
        grouped = entropy_groups(mask, epsilon)
        stats = grouped.groupby(["monkey", "group"]).agg(
            n=("picked_left", "size"),
            p_left=("picked_left", "mean"),
            mean_mu_gap=("delta_mu", "mean"),
            mean_entropy_gap=("delta_h", "mean"),
        )
        thresholds.append(stats.reset_index().assign(epsilon=epsilon))

    DATA.mkdir(exist_ok=True, parents=True)
    support = (
        events.groupby(["monkey", "level", "condition", "status", "gap"])
        .picked_left.agg(["sum", "size"])
        .reset_index()
    )
    for name, table in {
        "sources": sources,
        "support": support,
        "points": points,
        "probit": pd.concat([fits, adjusted]),
        "checks": checks,
        "belief_points": belief_points,
        "belief_probit": belief_fits,
        "thresholds": pd.concat(thresholds),
    }.items():
        table.to_csv(DATA / f"{name}.csv", index=False)
    print(checks.round(4).to_string(index=False))
    print(adjusted.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
