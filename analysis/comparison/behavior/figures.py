"""Render the seven plates, a multipage PDF and a filterable offline SVG viewer."""

import json
from argparse import ArgumentParser
from io import StringIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib as mpl

mpl.use("Agg")
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from analysis.comparison.behavior.compare import PRIMARY
from analysis.comparison.behavior.metrics import CONDITIONS, MODELS, MONKEYS, OUTPUT, REWARDS
from uncertainty.experiments.registry import CHOICE_GROUPS as GROUPS
from uncertainty.paths import ROOT

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#b8c6cf",
        "axes.labelcolor": "#243441",
        "text.color": "#152936",
        "xtick.color": "#344957",
        "ytick.color": "#344957",
        "axes.axisbelow": True,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "svg.fonttype": "none",
        "svg.hashsalt": "behavior-comparison",
        "axes.unicode_minus": False,
        "savefig.facecolor": "white",
    }
)
INK, MUTED, BLACK = "#152936", "#516572", "#121519"
COLORS = {
    0: BLACK,
    4: "#74b6ed",
    5: "#287cce",
    6: "#103c83",
    8: "#ffb262",
    9: "#e46b21",
    10: "#96320a",
    11: "#64cbb1",
    12: "#109581",
    13: "#005348",
    14: "#bf95ef",
    15: "#8f51c7",
    16: "#512085",
}
FAMILIES = ("Standard ×1", "Sampled ×2", "Sampled ×1", "Expected ×1")
SHAPES = {0: "D", **{m: g for family in GROUPS for m, g in zip(family, ("^", "s", "o"))}}
TITLES = [
    ("1_choice_quality", "Choice quality", "最优选择与奖励损失"),
    ("2_fixation_count", "Fixation count", "注视次数分布"),
    ("3_leaf_accuracy", "Choice of the higher-reward leaf", "注视覆盖与末端选择"),
    ("4_unseen_choice", "Choice of the unfixated leaf", "已看奖励与选择未看叶节点"),
    ("5_sibling_timing", "When the sibling is checked", "兄弟节点的即时与延迟比较"),
    ("6_reward_guided_descent", "Reward-guided exploration", "奖励与向下探索"),
    ("7_reward_and_stop", "Stopping after path discovery", "路径奖励与停止概率"),
]
Y = {
    "optimal": ("Optimal choice", [0.2, 0.4, 0.6, 0.8], (0.13, 0.91)),
    "regret": ("Reward loss", [0, 0.4, 0.8, 1.2, 1.6], (-0.04, 1.76)),
    "immediate": ("Next fixation", [0, 0.25, 0.5, 0.75, 1], (-0.035, 1.05)),
    "delayed": ("2 or 3 fixations later", [0, 0.04, 0.08, 0.12, 0.16], (-0.006, 0.175)),
    "better_leaf": ("Better leaf", [0.25, 0.5, 0.75, 1], (0.18, 1.045)),
    "unseen_choice": ("Unfixated leaf", [0, 0.25, 0.5, 0.75, 1], (-0.04, 1.05)),
    "descend_root": ("Layer 1", [0, 0.25, 0.5, 0.75, 1], (-0.04, 1.05)),
    "descend_middle": ("Layer 2", [0, 0.25, 0.5, 0.75, 1], (-0.04, 1.05)),
    "matched_stop": ("Stop", [0, 0.25, 0.5, 0.75, 1], (-0.04, 1.05)),
}
META = {
    3: (["better_leaf"], ["0", "1", "2"], "Number of siblings fixated in the chosen branch"),
    4: (["unseen_choice"], list("123456"), "Reward of the only fixated sibling"),
    6: (["descend_root", "descend_middle"], list("123456"), "Reward at the current node"),
    7: (["matched_stop"], list(REWARDS), "Highest reward among fully fixated paths"),
}
W = 20.0


def canvas(number, nrow, ncol, height, subtitle, hgap=0.72, left=1.12, gap=0.49):
    fig, axes = plt.subplots(nrow, ncol, figsize=(W, height), squeeze=False)
    top, bottom, right = 1.38, 0.9, 0.29
    w = (W - left - right - (ncol - 1) * gap) / ncol
    h = (height - top - bottom - (nrow - 1) * hgap) / nrow
    fig.subplots_adjust(
        left=left / W,
        right=1 - right / W,
        bottom=bottom / height,
        top=1 - top / height,
        wspace=gap / w,
        hspace=hgap / h,
    )
    fig.text(
        0.018, 1 - 0.26 / height, f"{number:02d}", fontsize=14, color=MUTED, va="center", weight="bold"
    )
    fig.text(0.051, 1 - 0.26 / height, TITLES[number - 1][1], va="center", fontsize=18, weight="bold")
    fig.text(0.98, 1 - 0.26 / height, subtitle, color=MUTED, va="center", ha="right", fontsize=10)
    # A shared legend in the page header leaves every data panel unobscured.
    for j, family in enumerate(GROUPS):
        start = 0.098 + 0.225 * j
        fig.text(
            start,
            1 - 0.72 / height,
            FAMILIES[j],
            fontsize=10.7,
            weight="bold",
            color=COLORS[family[-1]],
            va="center",
        )
        for k, (m, label) in enumerate(zip(family, ("Path", "Depth", "Node"))):
            key(fig, start + 0.063 + 0.050 * k, 1 - 0.72 / height, m, f"{m} {label}")
    key(fig, 0.031, 1 - 0.72 / height, 0, "Observed")
    fig.add_artist(
        Line2D([0.018, 0.985], [1 - 0.96 / height] * 2, transform=fig.transFigure, color="#d5dfe4", lw=0.8)
    )
    return fig, axes


def key(fig, x, y, j, text):
    fig.add_artist(
        Line2D(
            [x],
            [y],
            transform=fig.transFigure,
            marker=SHAPES[j],
            markersize=6.7 if j else 5.6,
            color=COLORS[j],
            linestyle="none",
        )
    )
    fig.text(x + 0.009, y, text, va="center", fontsize=10.1, color=INK)


def axis(ax, ticks, bounds, percent=True):
    ax.set_ylim(*bounds)
    ax.set_yticks(ticks)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(axis="both", labelsize=9, pad=5)
    ax.grid(axis="y", color="#dfe6ea", lw=0.7)
    ax.spines["bottom"].set_linewidth(0.85)


def series(data, name, levels, model):
    frame = data[(data.metric == name) & (data.model == model)]
    frame = frame.set_index(
        "condition" if name in ("optimal", "regret", "immediate", "delayed") else "level"
    )
    return frame.loc[levels]


def wilson(p, n):
    z = 1.95996398454
    div = 1 + z * z / n
    middle = (p + z * z / (2 * n)) / div
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / div
    return middle - half, middle + half


def dots(ax, records, metric, labels, big=False):
    """Center real estimates with a gap between the second and third families."""
    _, ticks, bounds = Y[metric]
    if metric == "matched_stop" and records.condition.iloc[0] != "No mask":
        ticks, bounds = [0, 0.1, 0.2, 0.3, 0.4], (-0.018, 0.432)
    axis(ax, ticks, bounds, metric != "regret")
    levels = list(CONDITIONS) if big else sorted(records[records.metric == metric].level.unique())
    positions = np.arange(len(levels))
    ax.set_xlim(-0.52, len(levels) - 0.48)
    ax.set_xticks(positions, labels)
    for ix in positions[1::2]:
        ax.axvspan(ix - 0.5, ix + 0.5, color="#f6f9fa", lw=0, zorder=-3)
    real = series(records, metric, levels, 0)
    obs = real.estimate.to_numpy()
    n = real.denominator.to_numpy()
    if metric == "better_leaf":
        ax.axhline(0.5, ls=(0, (3, 3)), lw=0.9, color="#82939b", zorder=1)
    # Observations are anchored by black horizontal ticks across each cluster.
    # A pale connector shows the trend only when the categories are ordered.
    first = 1 if metric == "matched_stop" else 0
    if metric != "immediate" and metric != "delayed":
        ax.plot(positions[first:], obs[first:], color=BLACK, lw=1.15, alpha=0.52, zorder=2)
    if metric in ("better_leaf", "unseen_choice", "optimal"):
        lo, hi = wilson(obs, n)
        ax.vlines(positions, lo, hi, color="#657078", alpha=0.8, lw=0.9, zorder=2)
        for cap in (lo, hi):
            ax.hlines(cap, positions - 0.038, positions + 0.038, color="#657078", lw=0.9, zorder=2)
    ax.hlines(obs, positions - 0.45, positions + 0.45, lw=1.15, color=BLACK, zorder=3)
    ax.plot(positions, obs, color=BLACK, marker="D", ms=4.6 if big else 3.5, lw=0, zorder=6)
    for ix, j in enumerate(MODELS[1:]):
        group, member = divmod(ix, len(GROUPS[0]))
        shift = (group - 1.5) * 0.226 + (member - 1) * 0.067 + (-0.02 if group < 2 else 0.02)
        ys = series(records, metric, levels, j).estimate
        size = 6 if big else 4.0 if len(levels) <= 4 else 2.8
        (ln,) = ax.plot(
            positions + shift,
            ys,
            ls="none",
            marker=SHAPES[j],
            ms=size * (1.12 if SHAPES[j] == "^" else 1.0),
            mec="white",
            mew=0.24,
            color=COLORS[j],
            zorder=5,
        )
        ln.set_gid(f"m{j}-{ax.get_label()}")
    for ix, den in enumerate(n):
        ax.text(
            ix,
            -0.193 if not big else -0.154,
            str(int(den)),
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=8.8 if big else 8,
            color=MUTED if den >= 20 else "#ab4138",
            weight="normal" if den >= 20 else "bold",
        )


def overall(d, number):
    one = number == 1
    metrics = ["optimal", "regret"] if one else ["immediate", "delayed"]
    sub = (
        "Reward loss = best − chosen   ·   95% Wilson intervals for observed optimal choice"
        if one
        else "First leaf in each trial   ·   At least three subsequent fixations required"
    )
    fig, axes = canvas(number, 2, 2, 8.25, sub, left=0.97, hgap=0.86, gap=0.86)
    for r, name in enumerate(metrics):
        for c, m in enumerate(MONKEYS):
            ax = axes[r, c]
            ax.set_label(f"p{r}{c}")
            dots(ax, d[d.monkey == m], name, CONDITIONS, big=True)
            ax.set_ylabel(Y[name][0], fontsize=11, labelpad=6)
            if r == 0:
                ax.set_title(m, fontsize=12.3, weight="bold", pad=9)
    caption(fig, "Contrast", "n   Observed trials", sparse=not one)
    return fig, axes


def caption(fig, xlabel, note, sparse=False):
    height = fig.get_figheight()
    fig.text(0.5, 0.20 / height, xlabel, ha="center", va="center", fontsize=11.2, weight="medium")
    fig.text(0.02, 0.20 / height, note, va="center", color=MUTED, fontsize=9.2)
    if sparse:
        fig.text(
            0.982,
            0.20 / height,
            "Red counts   n < 20",
            ha="right",
            va="center",
            color="#ab4138",
            fontsize=9.2,
        )


def conditional(d, steps, number):
    metrics, labels, xlabel = META[number]
    subtitle = {
        3: "Unequal leaf rewards   ·   Dashed line at 50%   ·   Observed 95% Wilson intervals",
        4: "One sibling directly fixated   ·   Observed 95% Wilson intervals",
        6: "Next fixation in the current node’s subtree   ·   Continue events only",
        7: "STOP probability   ·   Matched fixation steps   ·   None = no fully fixated path",
    }[number]
    nrow = 2 * len(metrics)
    fig, axes = canvas(
        number, nrow, 5, 8.05 if nrow == 2 else 13.65, subtitle, hgap=1.12, left=1.05, gap=0.53
    )
    for m, mon in enumerate(MONKEYS):
        for j, name in enumerate(metrics):
            r = m * len(metrics) + j
            for c, cond in enumerate(CONDITIONS):
                ax = axes[r, c]
                ax.set_label(f"p{r}{c}")
                records = d[(d.monkey == mon) & (d.condition == cond)]
                dots(ax, records, name, labels)
                desc = mon if number != 6 else f"{mon}  ·  {Y[name][0]}"
                if not c:
                    ax.set_ylabel(desc, fontsize=11.2, labelpad=7, weight="bold")
                title = cond if not c else f"c = {cond}"
                if number == 7:
                    ts = steps[(steps.monkey == mon) & (steps.condition == cond) & (steps.weight > 0)].step
                    title += f"   ·   t = {ts.min()}–{ts.max()}"
                if r == 0 or number == 7 or (number == 6 and j == 0):
                    ax.set_title(title, fontsize=10.7, weight="bold", pad=10)
    note = {3: "Observed trials", 4: "Observed trials", 6: "Observed transitions", 7: "Observed states"}[
        number
    ]
    caption(fig, xlabel, "n   " + note, sparse=True)
    return fig, axes


def counts(d):
    fig, axes = canvas(
        2,
        len(MONKEYS) * len(GROUPS),
        len(CONDITIONS),
        18.4,
        "Probability mass   ·   Consecutive repeats merged",
        left=1.84,
        gap=0.49,
        hgap=0.59,
    )
    frame = d[d.metric == "count"]
    for m, monkey in enumerate(MONKEYS):
        for c, cond in enumerate(CONDITIONS):
            z = frame[(frame.monkey == monkey) & (frame.condition == cond)]
            maxk = 8 if not c else (22 if not m else 34)
            assert not (z[z.level > maxk].estimate > 0).any()
            z = z[z.level <= maxk]
            ticks = [0, 0.2, 0.4] if not c else [0, 0.1, 0.2]
            top = 0.52 if not c else 0.266
            xticks = [0, 2, 4, 6, 8] if not c else ([0, 5, 10, 15, 20] if not m else [0, 8, 16, 24, 32])
            for j, family in enumerate(GROUPS):
                r = len(GROUPS) * m + j
                ax = axes[r, c]
                ax.set_label(f"p{r}{c}")
                axis(ax, ticks, (-0.006, top))
                ax.set_xlim(-0.38, maxk + 0.38)
                ax.set_xticks(xticks)
                if not c:
                    ax.set_ylabel(
                        f"{monkey}\n{FAMILIES[j]}",
                        rotation=0,
                        fontsize=10.4,
                        labelpad=7,
                        weight="bold",
                        ha="right",
                        va="center",
                        color=COLORS[family[-1]],
                    )
                if j == 0:
                    ax.set_title(cond if not c else f"c = {cond}", fontsize=11.1, weight="bold", pad=9)
                for index, model in enumerate(family):
                    series_d = z[z.model == model]
                    (line,) = ax.plot(
                        series_d.level,
                        series_d.estimate,
                        color=COLORS[model],
                        ls=["-", (0, (4, 2)), (0, (1, 1.4))][index],
                        lw=[2.2, 1.75, 1.6][index],
                        marker=SHAPES[model],
                        markersize=[3.7, 3.1, 2.9][index],
                        markeredgewidth=0,
                    )
                    line.set_gid(f"m{model}-{ax.get_label()}")
                real = z[z.model == 0]
                ax.plot(
                    real.level,
                    real.estimate,
                    color=BLACK,
                    lw=1.2,
                    marker="D",
                    markersize=2.8,
                    mec="white",
                    mew=0.25,
                )
    caption(fig, "Fixations per trial", "Observed and simulated trials")
    return fig, axes


def make_plot(data, steps, number):
    if number in (1, 5):
        return overall(data, number)
    if number == 2:
        return counts(data)
    return conditional(data, steps, number)


def score_table(folder):
    path = folder / "comparison/errors.csv"
    if not path.exists():
        return ""
    table = pd.read_csv(path, dtype={"model": str})
    scores = table[table.scope == "all"].set_index("model")[PRIMARY + ["seven_mean"]]
    headers = [
        "最优率",
        "注视次数",
        "叶节点择优",
        "选未看叶节点",
        "检查同胞节点",
        "向下探索",
        "停止概率",
        "七项均值",
    ]
    families = [f"{g[0]}-{g[-1]}" for g in GROUPS]
    individuals = [str(m) for m in MODELS[1:]]
    rows = []
    for labels in (families, individuals):
        best = scores.loc[labels].min()
        for label in labels:
            color = COLORS[int(label.split("-")[-1])]
            name = label.replace("-", "–") if label in families else "M" + label
            cells = [f'<td style="color:{color}"><strong>{name}</strong></td>']
            for key, value in scores.loc[label].items():
                number = f"{value:.2f}"
                cells.append(f"<td><b>{number}</b></td>" if value == best[key] else f"<td>{number}</td>")
            rows.append("<tr>" + "".join(cells) + "</tr>")
    return (
        '<details id="scores"><summary>四组及十二个模型的七项偏差总表</summary>'
        "<p>汇总两只猴子的全部条件，越小越接近真实行为。注视次数用总变差距离乘 100，其余用绝对百分点差。"
        '粗体分别标出四组和十二个模型中的最低值。<a href="comparison/errors.csv">下载偏差表</a></p>'
        '<div class="wide"><table><thead><tr><th>模型</th>'
        + "".join(f"<th>{name}</th>" for name in headers)
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div></details>"
    )


def export(folder, dpi, viewer=True):
    figures = folder / "figs"
    figures.mkdir(exist_ok=True, parents=True)
    data = pd.read_csv(folder / "data/metrics.csv", dtype={"condition": str})
    steps = pd.read_csv(folder / "data/stop_by_step.csv", dtype={"condition": str}, keep_default_na=False)
    pages = []
    with PdfPages(folder / "seven_metrics.pdf") as pdf:
        for number, (slug, title, cn) in enumerate(TITLES, 1):
            fig, axes = make_plot(data, steps, number)
            for ax in axes.flat:
                key_id = ax.get_label()
                ax.set_gid(f"panel-{key_id}")
                ax.title.set_gid(f"title-{key_id}")
                ax.yaxis.label.set_gid(f"ylabel-{key_id}")
            fig.savefig(figures / f"{slug}.png", dpi=dpi)
            fig.savefig(figures / f"{slug}.pdf")
            pdf.savefig(fig)
            if viewer:
                stream = StringIO()
                fig.savefig(stream, format="svg")
                svg = stream.getvalue()
                w, h = fig.get_size_inches() * 72
                panels = []
                for r, row in enumerate(axes):
                    for c, ax in enumerate(row):
                        pos = ax.get_position()
                        panels.append(
                            [
                                r,
                                c,
                                round(pos.x0 * w, 1),
                                round((1 - pos.y1) * h, 1),
                                round(pos.width * w, 1),
                                round(pos.height * h, 1),
                            ]
                        )
                step_ranges = (
                    [ax.get_title().split("·")[-1].strip() for ax in axes.flat] if number == 7 else []
                )
                pages.append(
                    dict(
                        title=cn,
                        slug=slug,
                        panels=panels,
                        steps=step_ranges,
                        svg=svg[svg.index("<svg") :],
                    )
                )
            plt.close(fig)
            print(slug, flush=True)
    if viewer:
        template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
        content = template.replace("__PAGES__", json.dumps(pages, ensure_ascii=False))
        content = content.replace("__DATA__", data.to_json(orient="values", double_precision=9))
        content = content.replace("__COLORS__", json.dumps(COLORS))
        content = content.replace("__GROUPS__", json.dumps(GROUPS))
        content = content.replace("__SCORES__", score_table(folder))
        n = data.loc[(data.model == 0) & (data.metric == "optimal"), "layouts"].sum()
        content = content.replace("__TRIALS__", f"{n:,}")
        (folder / "index.html").write_text(content, encoding="utf-8")
        outputs = [folder / "index.html", folder / "seven_metrics.pdf"]
        outputs.extend(figures / f"{slug}.{ext}" for slug, _, _ in TITLES for ext in ("png", "pdf"))
        outputs.extend(
            folder / "data" / f"{name}.csv" for name in ("metrics", "count_summary", "stop_by_step")
        )
        outputs.extend(sorted((folder / "comparison").glob("*.csv")))
        if (folder / "comparison/analysis.md").exists():
            outputs.append(folder / "comparison/analysis.md")
        with ZipFile(folder / "seven_metrics.zip", "w", compression=ZIP_DEFLATED) as archive:
            for file in outputs:
                archive.write(file, file.relative_to(folder))
            sources = [
                Path(__file__).with_name(name)
                for name in ("metrics.py", "compare.py", "figures.py", "viewer.html")
            ]
            sources.extend(
                (ROOT / "tests/evaluation/test_behavior_metrics.py", ROOT / "docs/behavior_comparison.md")
            )
            for source in sources:
                archive.write(source, source.relative_to(ROOT))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--static-only", action="store_true", help="Skip the optional offline gallery.")
    args = parser.parse_args()
    export(args.output, args.dpi, not args.static_only)
