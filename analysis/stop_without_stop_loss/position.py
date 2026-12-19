"""Separate a level-1 indicator, depth and node identity in the Mask position CPD."""

import numpy as np
import pandas as pd

from scripts.figure5.supp.stop_cpd import design, reduced, logistic
from . import TABLES


def decompose(d, monkey):
    full = design(d)
    base = reduced(full, "node")
    first = base.assign(level1=d.layer.eq(1).astype(float))
    depth = first.assign(level2=d.layer.eq(2).astype(float))
    split_first = depth.assign(node2=d.node.eq(2).astype(float))
    x = {
        "baseline": base,
        "level1": first,
        "depth": depth,
        "depth_and_node2": split_first,
        "node": full,
    }
    valid = d.split.eq("validation").to_numpy()
    y = d.stop.to_numpy(float)
    v = d.loc[valid].copy()
    session, names = pd.factorize(v.session)
    n = len(names)
    w = np.random.default_rng(1234).multinomial(n, np.full(n, 1 / n), size=5000)
    losses = {}
    for name, model in x.items():
        a = model.to_numpy(float)
        beta = logistic(a[~valid], y[~valid])
        z = a[valid] @ beta
        losses[name] = np.bincount(session, weights=np.logaddexp(0, z) - y[valid] * z)
    ref = (
        pd.read_csv(TABLES / "cpd_15.csv")
        .query("source=='no_stop' & term=='node' & fit_seed==1234")
        .set_index("monkey")
        .loc[monkey]
    )
    np.testing.assert_allclose(
        [losses[k].sum() / v.stop.sum() for k in ("baseline", "node")],
        [ref.nll_without, ref.nll_full],
        atol=1e-9,
        rtol=0,
    )
    total = losses["baseline"] - losses["node"]
    rows = []
    for name, loss in losses.items():
        gain = losses["baseline"] - loss
        lo, hi = np.quantile(100 * (w @ gain) / (w @ total), [0.025, 0.975])
        rows.append(
            dict(
                monkey=monkey,
                model=name,
                nll=loss.sum() / v.stop.sum(),
                cpd_pct=100 * gain.sum() / losses["baseline"].sum(),
                pct_of_node_gain=100 * gain.sum() / total.sum(),
                low=lo,
                high=hi,
            )
        )
    v = v.sort_values(["dataset", "trial", "step"])
    v["prev"] = v.groupby(["dataset", "trial"]).layer.shift()
    stats = []
    for key, mask in {
        **{f"L{k}": v.layer.eq(k) for k in (1, 2, 3)},
        "L1_revisit": v.layer.eq(1) & v.revisit,
        "L1_first": v.layer.eq(1) & ~v.revisit,
        "from_deeper_to_L1": v.layer.eq(1) & v.prev.gt(1),
        **{f"node_{k}": v.node.eq(k) for k in range(1, 15)},
    }.items():
        stops = v.loc[mask, "stop"].sum()
        stats.append(
            dict(
                monkey=monkey,
                subset=key,
                decisions=mask.sum(),
                stops=stops,
                fraction_of_stops=stops / v.stop.sum(),
                stop_rate=stops / mask.sum(),
            )
        )
    return rows, stats


def compute():
    frame = pd.read_pickle(TABLES / "seed_1234/events.pkl.gz").query("group!='no_mask'")
    gains, stats = [], []
    for monkey, d in frame.groupby("monkey"):
        rows, descriptive = decompose(d, monkey)
        gains.extend(rows)
        stats.extend(descriptive)
    for name, rows in (("position_gain", gains), ("position_rates", stats)):
        table = pd.DataFrame(rows)
        table.to_csv(TABLES / f"{name}.csv", index=False)
        if name == "position_gain":
            print(table.round(4).to_string(index=False))


def position_figure(d):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, LinearSegmentedColormap
    from matplotlib.ticker import PercentFormatter
    from uncertainty.task import make_geometry
    from scripts.shared.style import INK

    g = make_geometry(1)
    cmap = LinearSegmentedColormap.from_list("rate", ["#f1f7f7", "#9fd8cf", "#15857e", "#004047"])
    norm = Normalize(0, 0.52)
    labels = ["Where did the last fixation land?", "How often did a fixation end the search?"]
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.4))
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.13, top=0.91, hspace=0.08, wspace=0.05)
    for row, monkey in enumerate(["Xixi", "Yaya"]):
        a = d.loc[d.monkey == monkey].set_index("subset")
        for col, key in enumerate(["fraction_of_stops", "stop_rate"]):
            ax = axes[row, col]
            ax.set(xlim=(-3.5, 3.5), ylim=(-1.99, 1.99), aspect="equal")
            ax.axis("off")
            if not row:
                ax.set_title(labels[col], weight="bold", fontsize=12, color=INK, pad=10)
            if not col:
                ax.text(
                    -0.04,
                    0.5,
                    monkey,
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    rotation=90,
                    weight="bold",
                    size=13,
                    color=INK,
                )
            xy = g.coordinates
            for j in range(1, 15):
                ax.plot(*xy[[j, (j - 1) // 2]].T, color="#9AAFB6", lw=1.8, zorder=1)
            ax.scatter(0, 0, c="white", s=45, edgecolor=INK, zorder=2)
            for j, (x, y) in enumerate(xy[1:], start=1):
                v = a.loc[f"node_{j}", key]
                ax.add_patch(
                    plt.Circle(
                        (x, y),
                        0.409,
                        facecolor=cmap(norm(v)),
                        edgecolor="#b9cccc",
                        lw=0.5,
                        zorder=2,
                    )
                )
                color = INK if v < 0.28 else "white"
                ax.text(x, y + 0.135, str(j), ha="center", va="center", color=color, fontsize=8)
                ax.text(
                    x,
                    y - 0.10,
                    f"{v:.1%}",
                    ha="center",
                    va="center",
                    color=color,
                    weight="bold",
                    fontsize=9.2,
                )
    cax = fig.add_axes([0.32, 0.071, 0.39, 0.019])
    fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=cax,
        orientation="horizontal",
        ticks=np.arange(0, 0.51, 0.1),
        format=PercentFormatter(1, decimals=0),
    ).outline.set_visible(False)
    return fig


def draw():
    import matplotlib.pyplot as plt
    from . import FIGURES

    fig = position_figure(pd.read_csv(TABLES / "position_rates.csv"))
    FIGURES.mkdir(exist_ok=True, parents=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"e_position.{ext}", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    compute()
    draw()
