"""Build the model introduction and results slides with linked paper figures."""

import argparse
from functools import lru_cache
import os
from io import BytesIO
from pathlib import Path
import subprocess
import tempfile

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR, MSO_SHAPE_TYPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR, MSO_AUTO_SIZE
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Pt

HERE = Path(__file__).resolve().parent
INK, GRAY, RULE = "1E222D", "4C606B", "C9D4DA"
PURPLE, BLUE, GREEN = "753977", "2F607F", "117359"
WHITE = "FFFFFF"
FONT = "Arial"
mpl.rcParams.update(
    {"mathtext.fontset": "stix", "font.family": "DejaVu Sans", "axes.unicode_minus": False}
)
deck = Presentation()
deck.slide_width, deck.slide_height = Pt(960), Pt(540)
TITLE_LINES = ("How Beliefs Guide", "Multistep Planning in Macaques")
deck.core_properties.title = " ".join(TITLE_LINES)
deck.core_properties.subject = "Visual exploration, stopping and path choice"
deck.core_properties.author = "Uncertainty"

CHAPTERS = (
    "Multi-step planning task and behavioral performance",
    "Tree search with Bayesian belief updating",
    "Bayesian model performance in prediction and simulation",
    "Belief-guided exploration and choice",
    "Uncertainty-driven stopping strategies",
)
MUTED = "788F9F"
COORDS = np.array(
    [
        (0, 0),
        (-1, 0),
        (1, 0),
        (-1.866, -0.5),
        (-1.866, 0.5),
        (1.866, -0.5),
        (1.866, 0.5),
        (-1.866, -1.5),
        (-2.866, -0.5),
        (-2.866, 0.5),
        (-1.866, 1.5),
        (1.866, -1.5),
        (2.866, -0.5),
        (2.866, 0.5),
        (1.866, 1.5),
    ]
)


def rgb(c):
    return RGBColor.from_string(c)


def text(s, x, y, w, h, label, sz=15, c=INK, bold=False, align="left"):
    box = s.shapes.add_textbox(Pt(x), Pt(y), Pt(w), Pt(h))
    box.name = label[:45]
    tf = box.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.word_wrap = False
    tf.auto_size = MSO_AUTO_SIZE.NONE
    p = tf.paragraphs[0]
    p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[align]
    p.space_after = p.space_before = Pt(0)
    run = p.add_run()
    run.text = label
    font = run.font
    font.name = FONT
    font.size = Pt(sz)
    font.bold = bold
    font.color.rgb = rgb(c)
    props = run._r.get_or_add_rPr()
    props.set("lang", "en-US")
    return box


def mid(s, x, y, w, h, label, sz=15, c=INK, bold=False):
    return text(s, x, y, w, h, label, sz, c, bold, "center")


def line(s, x, y, x2, y2, c=RULE, lw=1):
    a = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Pt(x), Pt(y), Pt(x2), Pt(y2))
    a.line.color.rgb = rgb(c)
    a.line.width = Pt(lw)


def shape(s, x, y, w, h, c, edge=None, lw=1, oval=False):
    a = s.shapes.add_shape(MSO_SHAPE.OVAL if oval else MSO_SHAPE.RECTANGLE, Pt(x), Pt(y), Pt(w), Pt(h))
    a.fill.solid()
    a.fill.fore_color.rgb = rgb(c)
    a.shadow.inherit = False
    if edge:
        a.line.color.rgb = rgb(edge)
        a.line.width = Pt(lw)
    else:
        a.line.fill.background()
    return a


def dot(s, x, y, r, c, edge=None, lw=1):
    return shape(s, x - r, y - r, 2 * r, 2 * r, c, edge, lw, True)


def arrow(s, x, y, u, v, col=MUTED, lw=1.55):
    conn = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Pt(x), Pt(y), Pt(u), Pt(v))
    conn.line.color.rgb = rgb(col)
    conn.line.width = Pt(lw)
    head = OxmlElement("a:tailEnd")
    head.set("type", "triangle")
    head.set("w", "med")
    head.set("len", "med")
    conn._element.spPr.get_or_add_ln().append(head)


def page(chapter, title, notes=""):
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    slide._element.cSld.set("name", title)
    label = f"{chapter:02}    {CHAPTERS[chapter-1]}" if isinstance(chapter, int) else chapter
    text(slide, 42, 13, 705, 23, label, 12.5, GRAY).click_action.target_slide = deck.slides[1]
    text(slide, 860, 13, 58, 23, f"{len(deck.slides):02}", 13, GRAY, True, "right")
    text(slide, 41, 40, 876, 47, title, 26 if len(title) > 60 else 28, INK, True)
    line(slide, 42, 100, 918, 100, RULE, 0.9)
    if notes:
        slide.notes_slide.notes_text_frame.text = notes
    return slide


def title_page():
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    slide._element.cSld.set("name", deck.core_properties.title)
    tree(slide, 480, 176, 55, True, {j: PURPLE for j in (2, 6, 14)})
    for i, label in enumerate(TITLE_LINES):
        mid(slide, 42, 305 + 56 * i, 876, 56, label, 46, INK, True)


def contents():
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    text(slide, 42, 13, 700, 23, deck.core_properties.title, 12.5, GRAY)
    text(slide, 41, 40, 500, 47, "Contents", 30, INK, True)
    line(slide, 42, 100, 918, 100, RULE, 0.9)
    tree(slide, 176, 299, 43, True, {j: PURPLE for j in (2, 6, 14)})
    slide._element.cSld.set("name", "Contents")
    links = []
    for i, title in enumerate(CHAPTERS):
        y = 119 + 75 * i
        number = mid(slide, 328, y, 54, 60, f"{i+1:02}", 20, PURPLE, True)
        name = text(slide, 395, y, 525, 60, title, 18, INK, True)
        if i:
            line(slide, 342, y - 7.5, 912, y - 7.5, RULE, 0.75)
        links.append((number, name))
    return links


def chapter_opener(chapter):
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    slide._element.cSld.set("name", CHAPTERS[chapter - 1])
    number = text(slide, 79, 177, 160, 80, f"{chapter:02}", 58, PURPLE, True)
    line(slide, 82, 270, 879, 270, RULE, 1.1)
    line(slide, 82, 270, 165, 270, PURPLE, 2.8)
    text(slide, 78, 285, 815, 72, CHAPTERS[chapter - 1], 29, INK, True)
    number.click_action.target_slide = deck.slides[1]
    return slide


@lru_cache(None)
def render_math(expr, color):
    """Typeset one reusable TeX symbol or formula. Output is tightly cropped and transparent."""
    tex = (
        r"\documentclass{article}\usepackage{amsmath,amssymb,xcolor}"
        r"\definecolor{ink}{HTML}{" + color + "}"
        r"\definecolor{value}{HTML}{" + BLUE + "}"
        r"\definecolor{entropy}{HTML}{" + GREEN + "}"
        r"\definecolor{position}{HTML}{" + GRAY + "}"
        r"\pagestyle{empty}\begin{document}\color{ink}\boldmath\noindent"
        r"$\displaystyle " + expr + r"$\end{document}"
    )
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        (path / "eq.tex").write_text(tex)
        for command in [
            ["latex", "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error", "eq.tex"],
            [
                "dvipng",
                "-q",
                "-D",
                "1200",
                "-T",
                "tight",
                "-bg",
                "Transparent",
                "-o",
                "eq.png",
                "eq.dvi",
            ],
        ]:
            run = subprocess.run(command, cwd=path, capture_output=True, text=True)
            if run.returncode:
                raise ValueError(f"{expr}\n{run.stdout[-1500:]}\n{run.stderr}")
        data = (path / "eq.png").read_bytes()
        return data, Image.open(BytesIO(data)).size


def eq(s, x, y, expr, size=23, color=INK, width=855):
    """Center an equation on (x,y) in points and keep the source in the PowerPoint alt text."""
    data, (w, h) = render_math(expr, color)
    scale = min(72 / 1200 * size / 10, width / w)
    w, h = w * scale, h * scale
    assert x - w / 2 > 0 and x + w / 2 < 960 and y - h / 2 > 0 and y + h / 2 < 540, expr
    pic = s.shapes.add_picture(BytesIO(data), Pt(x - w / 2), Pt(y - h / 2), Pt(w), Pt(h))
    pic.name = expr
    pic._element.nvPicPr.cNvPr.set("descr", expr)


def heading(s, x, label, c=INK):
    mid(s, x - 134, 116, 268, 38, label, 19, c, True)


def footer(s, expr, size=26):
    line(s, 42, 410, 918, 410, RULE, 0.85)
    eq(s, 480, 465, expr, size, PURPLE)


def tree(s, cx, cy, scale, path=False, colors=None, labels=None, focus=None):
    """Draw the task in screen coordinates. The filled central dot is not a reward node."""
    xy = COORDS * scale + [cx, cy]
    colors = colors or {}
    labels = labels or {}
    for j in range(1, 15):
        selected = path and j in (2, 6, 14)
        line(
            s,
            *xy[(j - 1) // 2],
            *xy[j],
            (colors.get(14, PURPLE)) if selected else "A3B6C2",
            2.8 if selected else 1.6,
        )
    dot(s, cx, cy, scale * 0.069, INK)
    for j, (x, y) in enumerate(xy[1:], 1):
        c = colors.get(j)
        radius = scale * (0.30 if j in labels else 0.155)
        if j == focus:
            dot(s, x, y, radius + 4.8, WHITE, BLUE, 1.55)
        dot(s, x, y, radius, c or "F4F7F9", c or "94AAB7", 1.45)
        if j in labels:
            eq(s, x, y, labels[j], scale * 0.30, WHITE if c else INK, 1.7 * radius)
    return xy


def histogram(s, x, base, w, peak, dist, color, labels=None):
    """A schematic mass function. All bars are native PowerPoint objects."""
    dx = w / len(dist)
    for k, p in enumerate(dist):
        h = peak * p / max(dist)
        shape(s, x + dx * (k + 0.17), base - h, 0.66 * dx, h, color)
        if labels is not None:
            mid(s, x + dx * k - 4, base + 3, dx + 8, 20, str(labels[k]), 12, GRAY)
    line(s, x - 2, base, x + w + 2, base, MUTED, 0.95)


def overview():
    s = page(
        2,
        "Algorithm overview",
        "The tree has 14 nodes. Search starts at the center, which has no value. Each node is worth 1 "
        "to 6 points. The value of a path is the sum of the values of its three nodes. The purple line "
        "marks one candidate path.\n"
        "The model starts with a uniform prior and makes an initial observation from the center. At "
        "fixation t, it looks at position iₜ and updates its beliefs Bₜ about the values of all 14 "
        "nodes. It can switch branches or revisit nodes.\n"
        "The model first computes the distribution of the next fixation πₜ if search continues. It uses "
        "this distribution to compute the probability of stopping hₜ. If it continues, it draws the "
        "next fixation from πₜ. If it stops, it draws a path from the choice distribution.\n"
        "The diagrams in this section illustrate the algorithm.",
    )
    heading(s, 246, "14 nodes, 8 paths")
    tree(
        s,
        246,
        276,
        63,
        True,
        {j: PURPLE for j in (2, 6, 14)},
        {j: rf"j_{i}" for i, j in enumerate((2, 6, 14), 1)},
    )
    eq(s, 246, 439, r"R_p=r_{j_1}+r_{j_2}+r_{j_3}", 25, PURPLE, 397)
    eq(s, 246, 487, r"r_j\in\{1,2,3,4,5,6\}", 18, GRAY)
    line(s, 472, 125, 472, 496)
    # The two lower branches represent alternative actions after a single update.
    for y, lab, sym, c in [
        (143, "Fixation", r"i_t", BLUE),
        (230, "Belief update", r"B_t", INK),
        (317, "Stop probability", r"h_t", INK),
    ]:
        text(s, 531, y - 19, 205, 38, lab, 19, c, True, "right")
        eq(s, 772, y, sym, 24, c)
    arrow(s, 702, 167, 702, 203)
    arrow(s, 702, 254, 702, 290)
    for x, lab, sym, c in [(590, "Keep searching", r"1-h_t", GREEN), (814, "Choose a path", r"h_t", PURPLE)]:
        line(s, 702, 348, x, 348, c, 1.8)
        arrow(s, x, 348, x, 412, c, 1.8)
        eq(s, x + 41, 379, sym, 18, c)
        mid(s, x - 91, 419, 182, 32, lab, 18.2, c, True)
    eq(s, 590, 475, r"i_{t+1}\sim\pi_t", 22, GREEN)
    eq(s, 814, 475, r"p\sim\pi^{\rm path}_t", 22, PURPLE)
    line(s, 527, 475, 497, 475, GREEN, 1.25)
    line(s, 497, 475, 497, 143, GREEN, 1.25)
    arrow(s, 497, 143, 642, 143, GREEN, 1.25)


def observation():
    s = page(
        2,
        "The observation function",
        "The current fixation is iₜ and the target node is j. The Euclidean distance between them is d. "
        "The largest distance between any two nodes in the tree is D. The observation model applies to "
        "every node.\n"
        "For a node with true value r, the probability of observing the correct value is q_c(d). The "
        "five incorrect values are equally likely. We denote the likelihood by ℓ and omit the condition "
        "c and distance d in the following equations.\n"
        "The model fixes accuracy at 1 at the point of fixation and at 1/6 at the maximum distance. We "
        "estimate γ_c separately for each condition. Larger values imply a steeper decline in accuracy "
        "with distance. The curves on the right are illustrative.",
    )
    heading(s, 245, "Fixation and target node", BLUE)
    xy = tree(s, 234, 274, 61, colors={6: BLUE, 12: PURPLE}, labels={6: "i_t", 12: "j"}, focus=6)
    x, y = xy[6]
    for k in range(3, 10, 2):
        line(s, x + 5 * k, y - 5 * k, x + 5 * k + 5, y - 5 * k - 5, GRAY, 1.35)
    eq(s, x + 47, y - 16, "d", 19.5, GRAY)
    heading(s, 701, "Accuracy by distance", INK)
    line(s, 463, 129, 463, 388)
    fig, ax = plt.subplots(figsize=(5.8, 3.18))
    fig.subplots_adjust(left=0.118, right=0.96, top=0.93, bottom=0.195)
    u = np.linspace(0, 1, 301)
    for gamma, clr in [(1.35, BLUE), (5, GREEN)]:
        ax.plot(u, (1 + 5 * (1 - u) ** gamma) / 6, lw=2.6, color="#" + clr)
    ax.axhline(1 / 6, ls=(0, (4, 3)), lw=1.25, color="#96A8B4")
    ax.text(0.62, 0.775, r"$\gamma_2>\gamma_1$", size=20, color="#" + INK)
    ax.text(0.37, 0.68, r"$\gamma_1$", size=20, color="#" + BLUE)
    ax.text(0.18, 0.37, r"$\gamma_2$", size=20, color="#" + GREEN, va="top")
    ax.set(
        xticks=[0, 1],
        xticklabels=["0", "1"],
        yticks=[1 / 6, 1],
        yticklabels=["1/6", "1"],
        xlim=(0, 1),
        ylim=(0.06, 1.04),
    )
    ax.text(0.50, -0.10, r"$d/D$", fontsize=18, ha="center", transform=ax.transAxes)
    ax.text(-0.11, 0.70, r"$q_c$", fontsize=18, ha="center", transform=ax.transAxes)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#8999A3")
    ax.tick_params(labelsize=15, colors="#324655", length=3)
    bio = BytesIO()
    fig.savefig(bio, format="png", dpi=320)
    plt.close(fig)
    s.shapes.add_picture(bio, Pt(474), Pt(155), Pt(441), Pt(240)).name = "Example observation functions"
    line(s, 42, 405, 918, 405, RULE, 0.85)
    eq(
        s,
        239,
        462,
        r"q_c(d)=\frac{1}{6}+\frac{5}{6}\left(1-\frac{d}{D}\right)^{\gamma_c}",
        23.8,
        BLUE,
        387,
    )
    eq(
        s,
        696,
        462,
        r"\ell(o\mid r)=\begin{cases}q_c(d)&o=r\\[3pt]\dfrac{1-q_c(d)}5&o\ne r\end{cases}",
        21.5,
        INK,
        420,
    )


def schematic_beliefs():
    # Purely schematic prior and observation kernel. All six branches enter the average.
    prev = np.array([0.06, 0.15, 0.32, 0.22, 0.17, 0.08])
    prior = 0.72 * prev + 0.28 / 6
    likelihood = 0.46 * np.eye(6) + 0.54 / 6
    post = prior * likelihood
    post /= post.sum(1, keepdims=True)
    result = likelihood[:, 4] @ post
    np.testing.assert_allclose(result.sum(), 1)
    return prior, post, result


def update():
    s = page(
        2,
        "Bayesian belief updating",
        "Consider one node and omit its index. The belief b assigns a probability to each of six "
        "possible values r. The true value r* is 5 in this example. The initial distribution is "
        "uniform, with u(r) = 1/6.\n"
        "The retention parameter ρ sets how much of the previous belief the model preserves as it "
        "shifts back toward the uniform distribution. For each possible observation o, the model "
        "multiplies the prior by the observation likelihood and normalizes across r.\n"
        "The model uses the true value only to compute the probability ℓ(o|r*) of generating each "
        "observation. The model averages the six posteriors using these probabilities as weights. It "
        "repeats this update for all 14 nodes, then computes expected value and entropy from each "
        "averaged distribution.",
    )
    for x, t, c in [(172, "Memory decay", BLUE), (479, "Bayesian update", INK), (787, "Posterior averaging", PURPLE)]:
        heading(s, x, t, c)
    prior, post, result = schematic_beliefs()
    shared_peak = max(prior.max(), result.max())
    histogram(s, 82, 339, 180, 95 * prior.max() / shared_peak, prior, BLUE, range(1, 7))
    eq(s, 172, 212, "b_t^{-}", 22, BLUE)
    histogram(s, 697, 339, 180, 95 * result.max() / shared_peak, result, PURPLE, range(1, 7))
    eq(s, 787, 212, "b_t", 22, PURPLE)
    for k, y in [(0, 197), (4, 295), (5, 368)]:
        eq(s, 395, y, rf"o={k+1}", 17, GRAY)
        histogram(s, 438, y + 22, 113, 46 * post[k].max() / post[[0, 4, 5]].max(), post[k], MUTED)
        arrow(s, 277, 283 + (y - 283) * 0.15, 354, y, MUTED, 1.35)
        arrow(s, 569, y, 680, 283 + (y - 283) * 0.15, MUTED, 1.35)
    eq(s, 490, 245, r"\vdots", 18, GRAY)
    line(s, 42, 411, 918, 411, RULE, 0.8)
    eq(s, 170, 462, r"b_t^-=\rho\,b_{t-1}+(1-\rho)\,u", 21, BLUE, 253)
    eq(s, 474, 462, r"b_t^{(o)}(r)\propto b_t^-(r)\,\ell(o\mid r)", 20.7, INK, 285)
    eq(s, 782, 462, r"b_t=\sum_{o=1}^{6}\ell(o\mid r^\ast)\,b_t^{(o)}", 21, PURPLE, 268)


def features():
    s = page(
        2,
        "Expected value and uncertainty",
        "We omit the time index t. The left panel shows the updated belief from the previous slide. To "
        "scale expected node value to [−1, 1], the model subtracts the midpoint 3.5 and divides by "
        "2.5.\n"
        "Path value is the sum of three node values. Assuming independent node beliefs, the model "
        "convolves the three discrete distributions to obtain a distribution over path values from 3 to "
        "18.\n"
        "Normalized entropy measures uncertainty. A node has 6 possible values and a path has 16. More "
        "concentrated distributions have lower entropy. We write Hⱼ and Hₚ for H(bⱼ) and H(bₚ).",
    )
    heading(s, 252, "Node value", BLUE)
    heading(s, 708, "Path value", GREEN)
    line(s, 480, 124, 480, 381)
    _, _, node = schematic_beliefs()
    path = np.convolve(
        np.convolve([0.05, 0.1, 0.36, 0.26, 0.14, 0.09], node), [0.14, 0.21, 0.29, 0.17, 0.12, 0.07]
    )
    histogram(s, 96, 291, 306, 102, node, BLUE, range(1, 7))
    histogram(s, 536, 291, 344, 102, path, GREEN, range(3, 19))
    eq(s, 252, 359, r"v_j=\frac{\mathbb E_{b_j}[r]-3.5}{2.5}", 23, BLUE, 388)
    eq(s, 708, 359, r"b_p=b_{j_1}*b_{j_2}*b_{j_3}", 23, GREEN, 384)
    footer(s, r"H(b)=-\frac{\sum_x b(x)\log b(x)}{\log n}\,,\qquad n\in\{6,16\}", 23.8)


def tint(color, ratio):
    return "".join(f"{int(255+(int(color[j:j+2],16)-255)*ratio):02X}" for j in (0, 2, 4))


def bracket(s, x, y, w, h):
    for x0, offset in [(x, 7), (x + w, -7)]:
        line(s, x0, y, x0 + offset, y, GRAY, 1.45)
        line(s, x0, y, x0, y + h, GRAY, 1.45)
        line(s, x0, y + h, x0 + offset, y + h, GRAY, 1.45)


def gaze():
    s = page(
        2,
        "How does the model explore the tree?",
        "At each step, the model uses 14 normalized expected node values, 14 normalized node entropies "
        "and a 15-element one-hot vector for the current position. The position can be the center or "
        "any of the 14 nodes.\n"
        "Together, the three matrices form a 14 × 43 linear map with no additional bias. Each row "
        "corresponds to a potential fixation target. Information from anywhere in the tree can affect "
        "the score for that target.\n"
        "A softmax over the 14 scores gives the distribution πₜ of the next fixation if search "
        "continues. The model uses πₜ to compute the stopping probability and samples a fixation only "
        "if it continues.",
    )
    heading(s, 168, "Inputs", INK)
    heading(s, 475, "Fixation weights", INK)
    heading(s, 792, "Candidate nodes", INK)
    parts = [
        ("Value", r"\mathbf v_t", 14, BLUE),
        ("Entropy", r"\mathbf H_t", 14, GREEN),
        ("Position", r"\mathbf s_t", 15, GRAY),
    ]
    for k, (name, symbol, n, c) in enumerate(parts):
        y = 199 + 57 * k
        text(s, 50, y - 19, 102, 38, name, 17, c, True)
        eq(s, 165, y, symbol, 22, c)
        eq(s, 233, y, rf"\in\mathbb R^{{{n}}}", 18.5, c)
        if k < 2:
            line(s, 50, y + 28, 273, y + 28, RULE, 0.7)
    arrow(s, 294, 258, 335, 258)
    bracket(s, 350, 204, 250, 108)
    left = 359
    for var, n, c in [("v", 14, BLUE), ("H", 14, GREEN), ("s", 15, GRAY)]:
        w = 230 * n / 43
        shape(s, left, 210, w - 1.4, 96, tint(c, 0.11))
        eq(s, left + (w - 1) / 2, 258, rf"W_{var}", 22.4, c)
        left += w
    arrow(s, 614, 258, 652, 258)
    tree(s, 793, 258, 39)
    for x, label in [(168, "43"), (475, r"14\times 43"), (793, "14")]:
        eq(s, x, 365, label, 20.5, GRAY)
    footer(
        s,
        r"\pi_t=\operatorname{softmax}\!\left({\color{value}W_v\mathbf v_t}+{\color{entropy}W_H\mathbf H_t}+{\color{position}W_s\mathbf s_t}\right)",
        26,
    )


def stopping():
    s = page(
        2,
        "How does the model decide when to stop?",
        "The model converts uncertainty H to certainty 1 − H. It weights node certainty by its "
        "predicted fixation distribution πₜ, without using the actual next fixation. The path term is "
        "the highest certainty across the eight paths.\n"
        "The third term counts completed exploratory fixations. The count t starts at zero during the "
        "initial central fixation and increases by one after each exploratory fixation.\n"
        "Given that search has continued up to this point, hₜ is the probability of stopping now. The "
        "function σ is logistic. Each condition has its own intercept and three positive weights. The "
        "model centers both certainty terms at 0.5.",
    )
    for x, label, c in [
        (177, "Weighted node certainty", BLUE),
        (480, "Maximum path certainty", GREEN),
        (783, "Fixation count", GRAY),
    ]:
        heading(s, x, label, c)
    for x in (326, 634):
        line(s, x, 133, x, 378, RULE, 0.7)
    # The first icon concerns all nodes and the second one complete paths.
    tree(s, 177, 238, 40, colors={i: BLUE for i in range(1, 15)})
    tree(s, 480, 238, 40, colors={2: GREEN, 6: GREEN, 14: GREEN}, path=True)
    for j, x in enumerate([695, 752, 809, 866]):
        if j != 2:
            dot(s, x, 238, 16, WHITE, GRAY, 1.4)
            eq(s, x, 238, ["1", "2", "", "t"][j], 18, GRAY)
        else:
            eq(s, x, 238, r"\cdots", 21, GRAY)
        if j < 3:
            arrow(s, x + 19, 238, x + 38, 238, MUTED, 1.25)
    eq(s, 177, 354, r"C_N=\sum_{j=1}^{14}\pi_t(j)\,(1-H_j)", 20.7, BLUE, 263)
    eq(s, 480, 354, r"C_P=\max_{p}\,(1-H_p)", 21.2, GREEN, 260)
    eq(s, 783, 354, "t", 24, GRAY)
    footer(
        s,
        r"h_t=\sigma\!\left[b_c+{\color{value}\eta_{N,c}(C_N-0.5)}+{\color{entropy}\eta_{P,c}(C_P-0.5)}+{\color{position}\beta_c t}\right]",
        23.8,
    )


def choice():
    s = page(
        2,
        "How does the model choose a path?",
        "Each candidate path p contains three nodes, denoted j₁, j₂ and j₃. At each level, the model "
        "subtracts an uncertainty penalty from the weighted node value. It learns a pair of positive "
        "weights for each level and shares them across nodes at that level.\n"
        "Summing the three contributions gives the path score. A single softmax over all eight scores "
        "gives the distribution over paths at the end of search. There are no path-specific biases.\n"
        "During training, the model updates its beliefs along the observed fixation sequence. We "
        "jointly fit predictions of the next fixation, stopping time and path choice. In closed-loop "
        "simulations, the model generates its own fixations, stopping time and choice.",
    )
    heading(s, 233, "Candidate path", PURPLE)
    tree(s, 233, 277, 58, True, {2: PURPLE, 6: PURPLE, 14: PURPLE}, {2: "j_1", 6: "j_2", 14: "j_3"})
    line(s, 431, 126, 431, 384)
    for x, w, title, c in [
        (453, 106, "Level", INK),
        (563, 168, "Value", BLUE),
        (736, 178, "Uncertainty", GREEN),
    ]:
        mid(s, x, 116, w, 38, title, 18.3, c, True)
        line(s, x, 165, x + w, 165, c, 1.3)
    for depth in range(1, 4):
        y = 202 + (depth - 1) * 70
        eq(s, 503, y, str(depth), 20, INK)
        eq(s, 647, y, rf"\alpha_{depth}\,v_{{j_{depth}}}", 24.4, BLUE)
        eq(s, 823, y, rf"-\lambda_{depth}\,H_{{j_{depth}}}", 24.4, GREEN)
        if depth < 3:
            line(s, 453, y + 35, 914, y + 35, RULE, 0.8)
    line(s, 42, 407, 918, 407, RULE, 0.9)
    eq(
        s,
        252,
        467,
        r"S_p=\sum_{d=1}^{3}\left({\color{value}\alpha_d v_{j_d}}-{\color{entropy}\lambda_d H_{j_d}}\right)",
        23.4,
        INK,
        411,
    )
    arrow(s, 466, 467, 512, 467, PURPLE, 1.9)
    eq(s, 711, 467, r"\pi^{\rm path}_t(p)=\frac{\exp S_p}{\sum_{q=1}^{8}\exp S_q}", 22.7, PURPLE, 369)


# Keep the original picture and a relative link together, so the presentation also
# works offline in viewers that do not resolve external PowerPoint relationships.
FIGURE_DIR = HERE.parents[1] / "figures/paper"
PANEL = {
    "1a": "figure1/a_task_structure.png",
    "1b": "figure1/b_trial_sequence.png",
    "1c": "figure1/c_optimal_choice.png",
    "1d": "figure1/d_fixation_count.png",
    "1e": "figure1/e_branch_levels.png",
    "2a": "figure2/a_model.png",
    "2b": "figure2/b_observation.png",
    "2c": "figure2/c_belief_updates.png",
    "3a": "figure3/a_choice_accuracy.png",
    "3b": "figure3/b_stop_auc.png",
    "3c": "figure3/c_belief_vs_hybrid.png",
    "3d": "figure3/d_fixation_distribution.png",
    "3e": "figure3/e_objective_choice.png",
    "3f": "figure3/f_descend.png",
    "3g": "figure3/g_gaze_share.png",
    "4a": "figure4/a_sibling_comparison.png",
    "4b": "figure4/b_behavior_softmax.png",
    "4c": "figure4/c_sibling_weights.png",
    "4d": "figure4/d_choice_comparison.png",
    "4ef": "figure4/ef_density.png",
    "5a": "figure5/a_stop_by_reward.png",
    "5b": "figure5/b_stop_by_expected_reward.png",
    "5c": "figure5/c_certainty_gain.png",
    "5d": "figure5/d_policy_uncertainty.png",
    "5e": "figure5/e_search_composition.png",
    "5f": "figure5/f_search_vs_chance.png",
    "5c_supp": "figure5/supp/c_stop_cpd.png",
}
DEST = HERE / "belief_search.pptx"


def fit_box(pic, box, path):
    x, y, width, height = box
    with Image.open(path) as im:
        iw, ih = im.size
    scale = min(width / iw, height / ih)
    pic.width, pic.height = round(iw * scale), round(ih * scale)
    pic.left = round(x + (width - pic.width) / 2)
    pic.top = round(y + (height - pic.height) / 2)


def add_panel(s, key, box, description):
    path = FIGURE_DIR / PANEL[key]
    target = Path(os.path.relpath(path, HERE)).as_posix()
    pic = s.shapes.add_picture(str(path), 0, 0)
    fit_box(pic, tuple(Pt(x) for x in box), path)
    pic.name = path.name
    pic._element.nvPicPr.cNvPr.set("descr", description)
    link = s.part.relate_to(target, RT.IMAGE, is_external=True)
    pic._element.blipFill.blip.set(qn("r:link"), link)


def behavior_chapter():
    s = page(
        1,
        "Task structure and experimental procedure",
        "The tree on the left contains 14 nodes and eight paths. Six symbols represent values from 1 to "
        "6 points. A path earns the sum of its three node values. The left branch starts with 4 points "
        "but offers at most 8 in total. The right branch starts with only 2 points but can yield 11.\n"
        "Fixating a symbol makes it easier to see, while the white masking lines remain visible. We "
        "used four contrast levels with a mask and collected the unmasked condition separately.\n"
        "Each trial starts with a 200 ms central fixation. The monkey can then explore freely, switch "
        "branches and revisit nodes. The diagram shows one fixation during exploration.\n"
        "After the monkey returns to the center and holds gaze for 300 ms, the central marker "
        "disappears, signaling the start of choice. At each level, the monkey selects one of two nodes "
        "by fixating it for 300 ms and receives the corresponding liquid reward. Only the children of "
        "the chosen node remain available at the next level.\n"
        "The timeline is schematic. Exploratory fixation counts include only fixations on nodes during "
        "free exploration.",
    )
    add_panel(s, "1a", (17, 116, 320, 388), "The task tree, six reward symbols and five viewing conditions")
    add_panel(s, "1b", (355, 116, 588, 388), "Trial sequence from central fixation through exploration, refixation and choice at each level")

    s = page(
        1,
        "Behavioral performance in monkeys",
        "The left panel shows 50,262 valid trials from Xixi and Yaya. Both monkeys chose the optimal "
        "path more often than the 12.5% chance rate in all five conditions.\n"
        "As contrast decreased from 1 to 0.0625 in the masked conditions, optimal choices fell from "
        "44.4% to 27.5% for Xixi and from 53.7% to 43.6% for Yaya. The unmasked data came from a "
        "separate batch.\n"
        "Top 2 includes all paths tied for second place, so the chance rate varies with the set of "
        "trials. Error bars show pointwise 95% confidence intervals from resampling recording days. For "
        "Xixi in the unmasked condition, we resampled trials.\n"
        "The right panel shows exploratory fixation counts. Consecutive fixations on the same node "
        "count once. Returning to it after looking elsewhere counts as a new fixation. We exclude "
        "central fixations and fixations during choice but retain trials with no exploratory "
        "fixations.\n"
        "As contrast fell from 1 to 0.0625, the mean number of exploratory fixations rose from 5.95 to "
        "6.60 for Xixi and from 9.14 to 10.71 for Yaya. Both monkeys chose the optimal path less "
        "often.\n"
        "This comparison across conditions cannot establish that making an extra fixation impairs "
        "choice. We next examine which branch decisions were most difficult.",
    )
    # Keep c and d as separate linked originals, at the same visual scale.
    add_panel(s, "1c", (19, 116, 620, 376), "Proportions of choices ranked first or in the top two by total path value")
    add_panel(s, "1d", (642, 116, 301, 376), "Mean number of exploratory fixations per trial")

    s = page(
        1,
        "Behavioral performance in monkeys",
        "Recall the example in which a first step worth 4 points leads to at most 8 points, while a "
        "first step worth 2 can yield 11. We call this a conflict. The two cues are congruent when the "
        "larger immediate reward also leads to the higher possible total.\n"
        "Teal circles indicate level 1 and purple triangles indicate level 2. At level 1 we compare the "
        "best totals on the two sides. At level 2 we compare the options within the chosen subtree, "
        "even after a suboptimal first choice. We exclude ties in immediate reward or maximum remaining "
        "reward. At level 3 there are no future rewards.\n"
        "At the lowest contrast, the fraction of optimal first-level choices fell from 80.5% on "
        "congruent trials to 51.6% on conflict trials for Xixi and from 80.9% to 65.2% for Yaya. The "
        "same pattern appeared at level 2.\n"
        "Final choices alone cannot tell us whether the monkeys overlooked future rewards or saw them "
        "and still favored the immediate reward.",
    )
    add_panel(s, "1e", (30, 114, 900, 402), "Optimal branch choices at levels 1 and 2 when immediate and total rewards agree or conflict")


def model_summary():
    s = page(2, "Figure 2. Model overview and an example of belief updating")
    # Match the 183 × 92 mm layout of Figure 2a–c, including the 1 mm row gap.
    scale = 420 / 92
    left = (960 - 183 * scale) / 2
    for key, x, y, w, h, description in (
        ("2a", 0, 0, 94, 40, "Search from observation and belief updating to the next fixation or final path choice"),
        ("2b", 94, 0, 89, 40, "Fitted observation functions for both monkeys in the five viewing conditions"),
        ("2c", 0, 41, 183, 51, "Xixi’s fixation sequence and updates to the value belief for node 14 at contrast 0.25"),
    ):
        add_panel(s, key, (left + x * scale, 111 + y * scale, w * scale, h * scale), description)


def prediction_chapter():
    single = (30, 111, 900, 420)
    left, right = (42, 111, 420, 420), (498, 111, 420, 420)

    s = page(3, "The contribution of beliefs to behavioral prediction")
    eq(s, 252, 123, r"\textstyle A_{T,j}=\sum_{t=1}^{T}\lambda_{d(j)}^{T-t}\,\mathbf{1}(f_t=j)", 18)
    eq(s, 252, 155, r"\textstyle P(p)=\operatorname{softmax}_p\!\left(\sum_{d=1}^{3}w_d A_{T,j_d}\right)", 18)
    eq(s, 708, 119, r"P_t(\mathrm{stop})=\sigma(z_t)", 18)
    eq(
        s,
        708,
        145,
        r"{z_t=\underbrace{\vphantom{K_t}b}\; +\; \underbrace{\beta_t t}\; +\; \underbrace{\beta_K K_t}"
        r"\; +\; \underbrace{\beta_M M_t}\; +\; \underbrace{\beta_L L_t}\; +\; "
        r"\underbrace{\beta_{LR} L_t R_t}}",
        17,
        width=432,
    )
    for x, labels in (
        (543, ("Intercept",)),
        (599, ("Fixation", "count")),
        (663, ("Fully viewed", "paths")),
        (738, ("Maximum", "revisits")),
        (810, ("At level 1",)),
        (890, ("Revisit to", "level 1")),
    ):
        for i, label in enumerate(labels):
            mid(s, x - 31, 158 + 12 * i, 62, 12, label, 10, GRAY)
    add_panel(s, "3a", (42, 187, 420, 344), "Top-1 and top-2 accuracy for predicting path choice")
    add_panel(s, "3b", (498, 187, 420, 344), "ROC AUC and incident/dynamic AUC for predicting when search ends")

    s = page(3, "The contribution of beliefs to behavioral prediction")
    eq(
        s,
        480,
        125,
        r"{S_t(j)=\underbrace{B_{i,j}}+\beta_N\underbrace{N_t(j)}"
        r"+\beta_F\underbrace{F_t(j)}+\beta_R\underbrace{R_t(j)}"
        r"+\beta_S\underbrace{C_t(i)}\;\underbrace{D(i,j)}"
        r"\qquad P(f_{t+1}=j)=\operatorname{softmax}_j(S_t)}",
        18,
        width=858,
    )
    # Editable captions centered on the six brace tips in the equation above.
    for x, labels in (
        (149, ("Transition bias",)),
        (241, ("Unvisited",)),
        (336, ("Parent visited,", "node unvisited")),
        (430, ("Inverse lag", "since last visit")),
        (520, ("Current side", "coverage")),
        (586, ("Switch", "sides")),
    ):
        for i, label in enumerate(labels):
            width = 84 if x < 500 else 64
            mid(s, x - width / 2, 142 + 14 * i, width, 14, label, 11, GRAY)
    add_panel(s, "3c", (30, 174, 900, 357), "Test-set performance for predicting the next fixation, stopping and path choice")

    s = page(3, "The Bayesian model reproduces the monkeys’ planning strategies")
    add_panel(s, "3d", single, "Distributions of fixation counts for both monkeys and the model across five viewing conditions")

    s = page(3, "The Bayesian model reproduces the monkeys’ planning strategies")
    add_panel(s, "3e", single, "Proportions of choices ranked first or in the top two by total path value")

    s = page(3, "The Bayesian model reproduces the monkeys’ planning strategies")
    add_panel(s, "3f", left, "Probability of looking at a descendant after fixating a level 1 node")
    add_panel(s, "3g", right, "Share of level 2 and 3 fixations on the sides with higher and lower first-level rewards")


def relative_gaze_weights():
    s = page(
        4,
        "How do we calculate sensitivity?",
        "Consider the value weight matrix W. Its rows index fixation targets and its columns index "
        "sources of information. Hold all other inputs fixed and increase the normalized expected value "
        "of node 7 by one unit.\n"
        "We compare one sibling pair at each level. For example, at level 2 we compare nodes 3 and 4. "
        "Taking the log ratio of their fixation probabilities cancels the common softmax denominator. "
        "The change in log odds is exactly W₃,₇ minus W₄,₇. Nodes 5 and 6 still contribute to the full "
        "fixation policy.\n"
        "Repeat the calculation for each of the eight source nodes at level 3. At each target level, "
        "compare the node on the source path with its sibling, then average the weight differences "
        "across source nodes. These averages form the L3 column on the next slide. "
        "Rows represent target levels and columns represent source levels. We apply the same "
        "calculation to the entropy weights.",
    )
    orange = "BA521A"
    mid(s, 42, 115, 404, 29, "Raise node 7’s normalized value by one unit", 16, PURPLE, True)

    # A top-down view keeps each sibling pair level with its log-odds contrast.
    ys = (165, 215, 292, 369)
    xy = {0: (266, ys[0])}
    pairs = ((1, 2), (3, 4), (7, 8))
    colors = {node: color for pair in pairs for node, color in zip(pair, (GREEN, orange))}
    for level in range(1, 4):
        n = 2**level
        mid(s, 40, ys[level] - 12, 29, 24, f"L{level}", 14, GRAY, True)
        for i in range(n):
            node = n - 1 + i
            xy[node] = (266 + (i - (n - 1) / 2) * 384 / n, ys[level])
            line(s, *xy[(node - 1) // 2], *xy[node], colors.get(node, RULE), 2 if node in colors else 1.2)
    dot(s, *xy[0], 4, INK)
    for node in range(1, 15):
        x, y = xy[node]
        color = colors.get(node)
        if node == 7:
            dot(s, x, y, 20, WHITE, PURPLE, 2)
        dot(s, x, y, 15.6, color or "F3F6F8", color or RULE)
        mid(s, x - 15, y - 11, 30, 22, str(node), 14, WHITE if color else MUTED, True)

    for x, label, color in ((538, "Levels", GRAY), (649, "Log-odds shift", INK),
                            (783, "On path", GREEN), (885, "Sibling", orange)):
        mid(s, x - 58, 115, 116, 29, label, 15, color, True)
    for level, (own, rival) in enumerate(pairs, 1):
        y = ys[level]
        mid(s, 490, y - 13, 96, 26, f"L3 → L{level}", 15, GRAY, True)
        eq(s, 649, y, rf"\Delta\log\frac{{P({own})}}{{P({rival})}}", 19)
        eq(s, 727, y, "=", 19)
        eq(s, 783, y, rf"W_{{{own},7}}", 22, GREEN)
        eq(s, 834, y, "-", 21)
        eq(s, 885, y, rf"W_{{{rival},7}}", 22, orange)

    # The highlighted column uses the same reversed level order as Figure 4c.
    line(s, 42, 416, 918, 416, RULE, 0.9)
    mid(s, 56, 449, 488, 38, "Average across nodes 7–14 at each target level", 19, PURPLE, True)
    arrow(s, 547, 468, 599, 468, PURPLE, 1.6)
    for i, label in enumerate(("L3", "L2", "L1")):
        mid(s, 649 + 28 * i, 423, 26, 18, label, 11, PURPLE if not i else GRAY, True)
        mid(s, 618, 442 + 28 * i, 26, 26, label, 11, GRAY, True)
        for j in range(i + 1):
            shape(s, 649 + 28 * j, 442 + 28 * i, 26, 26, PURPLE if not j else "E8EEF1")
    mid(s, 742, 452, 176, 32, "Sensitivity to L3", 15, PURPLE, True)


def exploration_and_choice_chapter():
    s = page(4, "How do value and uncertainty guide exploration?")
    add_panel(s, "4a", (30, 111, 900, 420), "Fixation preferences between two child nodes in the monkeys and the model")

    relative_gaze_weights()

    s = page(4, "How do model weights reflect the monkeys’ exploration preferences?")
    # Keep all five braces level with the bottom of the log-odds fraction.
    depth = r"\vphantom{\frac{P(L)}{P(R)}}"
    eq(
        s,
        245,
        135,
        r"\underbrace{\log\frac{P(L)}{P(R)}}"
        rf"=\underbrace{{{depth}\;b_{{p,c}}\;}}"
        rf"+\underbrace{{{depth}\beta_V Z(\Delta r)}}"
        rf"+\underbrace{{{depth}\beta_N Z(\Delta N)}}"
        rf"+\underbrace{{{depth}\beta_D Z(\Delta D)}}",
        17,
        width=428,
    )
    for x, labels in (
        (67, ("Log odds of", "looking left")),
        (145, ("Bias by fork", "and contrast")),
        (220, ("Node reward", "left − right")),
        (317.5, ("Visit count", "right − left")),
        (418.5, ("Max. child value", "left − right")),
    ):
        for i, label in enumerate(labels):
            mid(s, x - 38, 163 + 14 * i, 76, 14, label, 10.5, GRAY)
    add_panel(s, "4b", (17, 196, 456, 265), "Regression coefficients for immediate reward, fewer visits and downstream reward by contrast group")
    add_panel(s, "4c", (487, 196, 456, 265), "Value and uncertainty sensitivity for two groups of masked conditions. Rows show fixation target levels and columns show source levels.")

    s = page(4, "How do value and uncertainty influence the final choice?")
    add_panel(s, "4d", (30, 111, 900, 420), "Branch choices along the final path in the monkeys and the model")

    s = page(4, "Uncertainty plays different roles in exploration and choice")
    eq(
        s,
        480,
        133,
        r"\log\frac{P_s(L)}{P_s(R)}=b_{p,c}^{s}"
        r"+\beta_V^{s}Z(\Delta r)+\beta_N^{s}Z(\Delta N)+\beta_D^{s}Z(\Delta D)",
        19,
    )
    add_panel(s, "4ef", (30, 162, 900, 370), "Softmax regression coefficients and between-stage differences for observed behavior and closed-loop simulations")


def stopping_regression(s, panel):
    """Place the discrete-time hazard equation above its plot, as on slide 18."""
    # Each offset locates a brace tip relative to the 18 pt equation center.
    centers = {"5a": 252, "5b": 708, "5d": 725}
    terms = [
        (r"\alpha_c", ("Contrast",)),
        (r"\beta t", ("Fixation", "count")),
    ]
    if panel == "5a":
        terms.append((r"g(R_{\mathrm{seen},t})", ("Best inspected", "path reward")))
        offsets = (-42, 25, 117)
    else:
        terms.append((r"\gamma H_t^*", ("Best path", "entropy")))
        if panel == "5b":
            terms.append((r"g(\mu_t^*)", ("Highest", "expected reward")))
            offsets = (-61, 5, 76, 154)
        else:
            terms.extend([
                (r"\delta\mu_t^*", ("Highest", "expected reward")),
                (r"g(U_t)", ("Weighted node", "uncertainty")),
            ])
            offsets = (-94, -28, 43, 113, 188)
    rhs = r"\;+\;".join(r"\underbrace{\vphantom{H_t^*}" + term + "}" for term, _ in terms)
    center = centers[panel]
    eq(s, center, 125, r"{\operatorname{logit}(h_t)=" + rhs + "}", 18)
    for offset, (_, labels) in zip(offsets, terms, strict=True):
        for i, label in enumerate(labels):
            mid(s, center + offset - 43, 142 + 14 * i, 86, 14, label, 11, GRAY)


def stopping_and_search_chapter():
    s = page(
        5,
        "The value of the best path is one of several cues for stopping",
        "We have seen how the monkeys decide where to look and which branch to choose. We now ask "
        "whether they continue searching after each fixation.\n"
        "The four masked conditions include 5,116 validation trials. Black lines show the monkeys’ "
        "behavior and green lines show one closed-loop simulation per task. We follow the respective "
        "fixation histories for each.\n"
        "Panel a groups 27,114 observed decisions by the highest actual reward among paths whose "
        "three nodes the monkey has inspected. Panel b uses all 41,619 observed decisions and groups "
        "them by the highest expected reward across the eight paths. Both panels use two-point bins.\n"
        "In these discrete-time survival regressions, hₜ is the probability of stopping after "
        "fixation t given that the search has lasted at least that long. The function g estimates "
        "a separate effect for each reward bin relative to the first. The star marks the path "
        "with the highest expected reward at that step.\n"
        "We fit a separate logistic regression for each monkey, data source and panel. Only the "
        "intercept varies across contrasts. The effect of fixation count is shared across contrasts. "
        "Panel b also includes the entropy of the highest-mean path as a continuous predictor.\n"
        "For each reward bin, we average both sets of predictions over the same observed decisions, "
        "keeping the other variables at their observed values. Error bars show 95% intervals from "
        "10,000 paired session bootstrap samples.\n"
        "Stopping generally becomes more likely as path value rises. Yaya’s estimated stopping "
        "probability dips in the last bin of panel b. That bin has only 22 observed decisions for "
        "Yaya and 11 for Xixi, so the estimates are imprecise.",
    )
    stopping_regression(s, "5a")
    stopping_regression(s, "5b")
    add_panel(s, "5a", (42, 174, 420, 357), "Stopping probability by the highest reward among fully inspected paths, controlling for contrast and fixation count")
    add_panel(s, "5b", (498, 174, 420, 357), "Stopping probability by the highest expected path reward, controlling for contrast, fixation count and continuous path entropy")

    s = page(
        5,
        "Policy-weighted node uncertainty best predicts when monkeys stop",
        "Panel c compares policy-weighted node certainty, fixation count and maximum path certainty for "
        "each monkey and viewing condition. We use 7,540 validation trials, starting at the central "
        "fixation and including trials with no exploratory fixations. We hold belief updating and the "
        "fixation policy fixed.\n"
        "On the left, we keep the weights fixed and replace one feature with its training mean. We "
        "measure the increase in negative log-likelihood of stopping per trial. On the right, we refit "
        "the full and reduced stopping models and measure the percentage reduction in validation "
        "deviance from retaining each feature.\n"
        "Both methods identify policy-weighted node certainty as the largest contributor for both "
        "monkeys in all five conditions. The relative contributions are not additive.\n"
        "Panel d uses all 41,619 observed and 42,622 simulated decisions after exploratory fixations "
        "in the four masked conditions. We weight each node’s entropy by the predicted probability "
        "of looking there next and group the resulting uncertainty scores in bins of 0.1.\n"
        "The equation above panel d describes the stopping hazard after fixation t. Here g "
        "estimates the effect of each policy-weighted uncertainty bin relative to the first. "
        "The two starred terms refer to the same path, the one with the highest expected reward.\n"
        "As on the previous slide, only the intercept varies across contrasts. Fixation count, "
        "the highest expected path reward and the entropy of that path enter the regression as "
        "continuous predictors with shared slopes across contrasts. Only the uncertainty score on "
        "the horizontal axis is binned.\n"
        "For both monkeys, stopping probability falls as uncertainty increases at likely targets "
        "of the next fixation. The simulations reproduce this decline.",
    )
    stopping_regression(s, "5d")
    add_panel(s, "5c", (14, 111, 494, 420), "Contributions of three stopping predictors across five conditions, assessed by mean substitution and refitting after feature removal")
    add_panel(s, "5d", (574, 174, 302, 357), "Stopping probability by policy-weighted node uncertainty, controlling for contrast, fixation count, continuous path value and entropy")

    s = page(
        5,
        "Monkeys’ search strategies after finding a high-value path",
        "This analysis uses observed behavior only. In each trial, we identify the first time the "
        "monkey has inspected all three nodes of a path worth at least 12.5 in expectation and goes on "
        "to make another fixation. We apply no entropy threshold. This yields 432 trials for Xixi and "
        "488 for Yaya.\n"
        "We exclude the current path and identify the two alternatives with the highest model choice "
        "probabilities at that moment. If the next fixation lands on a shared node, we use the "
        "following fixation to distinguish the two categories. Stopping at a shared node and choosing "
        "the current path counts as confirmation.\n"
        "The four categories on the left are mutually exclusive. The right panel applies the same "
        "categories to a random baseline. We keep the path sets, remaining fixation count and final "
        "choice fixed and draw each subsequent fixation uniformly from the 14 nodes.\n"
        "Both monkeys inspected alternatives more often than this baseline predicts. For Xixi, 87 of 89 "
        "confirmations involved stopping at a shared node and choosing the current path. This "
        "classification uses final choice, and the random baseline does not account for spatial "
        "transition preferences.",
    )
    add_panel(s, "5e", (27, 157, 252, 309), "Proportions of four mutually exclusive types of search after finding a high-value path")
    add_panel(s, "5f", (300, 157, 633, 293), "Confirmation and inspection of alternatives relative to a conditional random-fixation baseline")


def supplement():
    s = page(
        "Supplement    Figure 5c",
        "How search history, path value and certainty help predict stopping",
        "We pool the four masked conditions for each monkey and analyze observed behavior from the "
        "first exploratory fixation onward. The validation set contains 2,882 trials for Xixi and 2,230 "
        "for Yaya.\n"
        "We fit an auxiliary logistic regression with 15 feature groups on the training set. We remove "
        "one group at a time and refit. CPD measures the percentage reduction in validation deviance "
        "from retaining that group relative to the reduced model. Error bars show 95% confidence "
        "intervals from paired resampling of sessions.\n"
        "Policy-weighted node certainty contributes the most for both monkeys, with CPD of 5.36% for "
        "Xixi and 13.81% for Yaya. The features, pooling of conditions and starting point differ from "
        "those in the main panel 5c, so the numbers cannot be compared directly.",
    )
    add_panel(s, "5c_supp", (30, 111, 900, 420), "Validation CPD for 15 groups of stopping predictors in each monkey across the four pooled masked conditions")


def refresh_pictures(presentation):
    """Refresh linked images only. Preserve manually edited slide content and ordering."""
    sources = {p.resolve() for p in (FIGURE_DIR / name for name in PANEL.values())}
    found = set()
    for slide in presentation.slides:
        for pic in slide.shapes:
            if pic.shape_type != MSO_SHAPE_TYPE.PICTURE:
                continue
            blip = pic._element.blipFill.blip
            link = blip.get(qn("r:link"))
            if not link:
                continue
            path = (HERE / slide.part.rels[link].target_ref).resolve()
            if path not in sources:
                continue
            old = blip.get(qn("r:embed"))
            _, new = slide.part.get_or_add_image_part(str(path))
            if old != new:
                fit_box(pic, (pic.left, pic.top, pic.width, pic.height), path)
                if old:
                    slide.part.drop_rel(old)
                blip.set(qn("r:embed"), new)
            found.add(path)
    if found != sources:
        raise ValueError(f"Missing links to {sorted(p.name for p in sources-found)}")


def build():
    title_page()
    links = contents()
    for chapter, entries in enumerate(links, 1):
        opener = chapter_opener(chapter)
        for entry in entries:
            entry.click_action.target_slide = opener
        if chapter == 1:
            behavior_chapter()
        elif chapter == 2:
            for draw in (overview, observation, update, features, gaze, stopping, choice):
                draw()
            model_summary()
        elif chapter == 3:
            prediction_chapter()
        elif chapter == 4:
            exploration_and_choice_chapter()
        elif chapter == 5:
            stopping_and_search_chapter()
    supplement()
    # Do not inherit PowerPoint's default shadows on thin rules or chart elements.
    for s in deck.slides:
        for ref in s._element.xpath(".//a:effectRef"):
            ref.set("idx", "0")
    return deck


def save(presentation):
    presentation.save(DEST)
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run(
            [
                "libreoffice",
                "-env:UserInstallation=" + Path(profile).as_uri(),
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                str(HERE),
                str(DEST),
            ],
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sync-figures",
        action="store_true",
        help="Refresh linked figures and export the PDF without rebuilding slides.",
    )
    if parser.parse_args().sync_figures:
        presentation = Presentation(DEST)
        refresh_pictures(presentation)
    else:
        presentation = build()
    save(presentation)
