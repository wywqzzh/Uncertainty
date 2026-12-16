"""Figure 4b. Session-clustered probit models of the next direct child fixation."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import t
from statsmodels.stats.multitest import multipletests

from paper.figure4.sibling_choice import DATA, FIG, FORKS, collect
from uncertainty.task import make_geometry

OUTPUT = DATA / "regression"
DIST = make_geometry(1, layout="bhv").distances
PAIR = np.array([(0, 0), *(FORKS[p] for p in range(1, 7))])
TERMS = {"behavior": ("gap", "novelty"), "belief": ("delta_mu", "delta_h")}


def load_events(simulated):
    d, sources = collect(simulated=simulated)
    folder = DATA / "simulation" if simulated else DATA
    saved = pd.read_csv(folder / "sources.csv", dtype={"condition": str})
    pd.testing.assert_frame_equal(sources.reset_index(drop=True), saved[sources.columns])
    return d.loc[d.condition != "No mask"].copy()


def features(f):
    # The reference is the fixation before the current run of parent fixations.
    left, right = PAIR[f.parent].T
    prev = f.previous.to_numpy()
    return pd.DataFrame(
        dict(
            gap=f.gap,
            novelty=(f.status == "left_new").astype(float)
            - (f.status == "right_new").astype(float),
            delta_mu=f.delta_mu,
            delta_h=f.delta_h,
            from_left=prev == left,
            from_right=prev == right,
            origin_distance=DIST[prev, left] - DIST[prev, right],
        ),
        index=f.index,
    )


def fit_probit(y, design, sessions):
    """Return MLE and session contributions to its finite-sample-corrected sandwich."""
    model = sm.Probit(y, design, check_rank=False)
    fit = model.fit(disp=False, maxiter=80, cov_type="cluster", cov_kwds={"groups": sessions})
    if not fit.mle_retvals["converged"] or not np.isfinite(fit.bse).all():
        raise ValueError("Probit did not converge or has unidentified terms")
    n, k = design.shape
    codes, ids = pd.factorize(sessions, sort=True)
    g = len(ids)
    score = model.score_obs(fit.params)
    summed = np.stack([np.bincount(codes, weights=col, minlength=g) for col in score.T], axis=1)
    influence = (
        summed @ fit.normalized_cov_params.to_numpy() * np.sqrt(g / (g - 1) * (n - 1) / (n - k))
    )
    np.testing.assert_allclose(np.linalg.norm(influence, axis=0), fit.bse, rtol=1e-6, atol=1e-9)
    return fit.params, pd.DataFrame(influence, index=ids, columns=design.columns)


def interval(estimate, influence):
    se = np.linalg.norm(influence)
    df = len(influence) - 1
    margin = t.ppf(0.975, df) * se
    return dict(
        estimate=estimate,
        se=se,
        low=estimate - margin,
        high=estimate + margin,
        p=2 * t.sf(abs(estimate / se), df),
        sessions=df + 1,
    )


def fit_source(f, x, center, scale, specification):
    adjusted = specification == "belief_with_visits"
    terms = TERMS["belief" if adjusted else specification]
    z = (x[list(terms)] - center[list(terms)]) / scale[list(terms)]
    # A separate intercept at each fork in each contrast. No global intercept.
    strata = pd.get_dummies(f.parent.astype(str) + "_" + f.condition, dtype=float)
    controls = x[["from_left", "from_right", "origin_distance"]].astype(float)
    if adjusted:
        controls = controls.join(pd.get_dummies(f.status, dtype=float).drop(columns="both_new"))
    design = pd.concat([z, controls, strata], axis=1)
    params, infl = fit_probit(f.picked_left, design, f.session)
    return params[list(terms)], infl[list(terms)]


def analyze(real, sim):
    records, diagnostics = [], []
    for monkey in ("Xixi", "Yaya"):
        sets = {
            name: d[d.monkey == monkey].reset_index(drop=True)
            for name, d in [("monkey", real), ("simulation", sim)]
        }
        xs = {name: features(f) for name, f in sets.items()}
        # Same measurement unit within monkey, even when simulated variance differs.
        center, scale = xs["monkey"].mean(), xs["monkey"].std(ddof=0)
        for name, x in xs.items():
            diagnostics.append(
                dict(
                    monkey=monkey,
                    source=name,
                    events=len(x),
                    correlation=x.novelty.corr(x.delta_h),
                    **{
                        k + "_sd": x[k].std(ddof=0)
                        for k in ("gap", "novelty", "delta_mu", "delta_h")
                    },
                )
            )
        for specification in (*TERMS, "belief_with_visits"):
            estimates = {}
            for name, f in sets.items():
                print(monkey, specification, name, len(f), flush=True)
                estimates[name] = fit_source(f, xs[name], center, scale, specification)
            (a, u), (b, v) = estimates.values()
            if not u.index.equals(v.index):
                raise ValueError("Unpaired sessions")
            for term in a.index:
                for source, coef, inf in (
                    ("monkey", a, u),
                    ("simulation", b, v),
                    ("difference", a - b, u - v),
                ):
                    records.append(
                        dict(
                            monkey=monkey,
                            model=specification,
                            term=term,
                            source=source,
                            unit_sd=scale[term],
                            **interval(coef[term], inf[term]),
                        )
                    )
    results = pd.DataFrame(records)
    # Two families per source: 8 main terms and 4 sensitivity terms.
    for _, group in results.groupby(["source", results.model == "belief_with_visits"]):
        results.loc[group.index, "p_holm"] = multipletests(group.p, method="holm")[1]
    return results, pd.DataFrame(diagnostics)


def save(real, sim):
    results, diagnostics = analyze(real, sim)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT / "coefficients.csv", index=False)
    diagnostics.to_csv(OUTPUT / "design.csv", index=False)
    print(results.round(5).to_string(index=False))


def draw(results, output=FIG):
    """Compare observed reward and visit effects on a single scale."""
    import matplotlib.pyplot as plt
    from paper.figure1.panel_a import register_fonts
    from paper.figure1.panels_cd import MONKEYS
    from paper.figure2.panels import PLOT_STYLE

    observed = results.loc[(results.source == "monkey") & (results.model == "behavior")].set_index(
        ["monkey", "term"], verify_integrity=True
    )
    register_fonts()
    with plt.rc_context(PLOT_STYLE):
        fig, ax = plt.subplots(figsize=(88 / 25.4, 45 / 25.4))
        fig.subplots_adjust(left=0.24, right=0.975, top=0.969, bottom=0.246)
        ax.set(
            xlim=(-0.015, 0.445),
            ylim=(-0.47, 1.74),
            xticks=np.arange(5) / 10,
            yticks=[1, 0],
            yticklabels=["Reward", "Unvisited"],
            xlabel="Coefficient",
        )
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=3)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E2EAED", lw=0.45)
        ax.axvline(0, color="#6A7A85", lw=0.75, ls=(0, (3, 2)))
        for (monkey, (color, marker)), offset in zip(MONKEYS.items(), (0.145, -0.145)):
            data = observed.loc[monkey].loc[list(TERMS["behavior"])]
            b = data.estimate.to_numpy()
            ax.errorbar(
                b,
                np.array([1, 0]) + offset,
                xerr=[b - data.low, data.high - b],
                fmt=marker,
                ms=4,
                color=color,
                mew=0.85,
                elinewidth=1,
                capsize=2.1,
                label=monkey,
            )
        ax.legend(
            loc="upper left",
            ncol=2,
            fontsize=6.9,
            frameon=False,
            borderaxespad=0.28,
            columnspacing=1.1,
            handletextpad=0.3,
        )
        fig.text(0.018, 0.977, "b", weight="bold", va="top", fontsize=9)
        output.mkdir(parents=True, exist_ok=True)
        fig.savefig(output / "b_sibling_probit.png", dpi=360)
        plt.close(fig)


def render():
    draw(pd.read_csv(OUTPUT / "coefficients.csv"))


if __name__ == "__main__":
    save(load_events(False), load_events(True))
    render()
