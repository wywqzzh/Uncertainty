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
FONT = "Noto Sans CJK SC"
mpl.rcParams.update(
    {"mathtext.fontset": "stix", "font.family": "DejaVu Sans", "axes.unicode_minus": False}
)
deck = Presentation()
deck.slide_width, deck.slide_height = Pt(960), Pt(540)
deck.core_properties.title = "决策树中的多步规划与感知不确定性"
deck.core_properties.subject = "视觉探索、停止与路径选择"
deck.core_properties.author = "Uncertainty"

CHAPTERS = (
    "感知不确定性下的多步规划",
    "信念引导的树搜索模型",
    "模型预测与行为复现",
    "价值与不确定性在探索和选择中的作用",
    "停止决策与后续探索方向",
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
    font.name = FONT if any(ord(ch) > 0x2EFF for ch in label) else "Arial"
    font.size = Pt(sz)
    font.bold = bold
    font.color.rgb = rgb(c)
    props = run._r.get_or_add_rPr()
    props.set("lang", "zh-CN")
    ea = OxmlElement("a:ea")
    ea.set("typeface", FONT)
    props.append(ea)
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
    text(slide, 42, 13, 705, 23, label, 12.5, GRAY).click_action.target_slide = deck.slides[0]
    text(slide, 860, 13, 58, 23, f"{len(deck.slides):02}", 13, GRAY, True, "right")
    text(slide, 41, 40, 876, 47, title, 30, INK, True)
    line(slide, 42, 100, 918, 100, RULE, 0.9)
    if notes:
        slide.notes_slide.notes_text_frame.text = notes
    return slide


def contents():
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    text(slide, 42, 13, 700, 23, deck.core_properties.title, 12.5, GRAY)
    text(slide, 41, 40, 500, 47, "目录", 30, INK, True)
    line(slide, 42, 100, 918, 100, RULE, 0.9)
    tree(slide, 199, 299, 49, True, {j: PURPLE for j in (2, 6, 14)})
    slide._element.cSld.set("name", "目录")
    links = []
    for i, title in enumerate(CHAPTERS):
        y = 119 + 75 * i
        number = mid(slide, 379, y, 54, 60, f"{i+1:02}", 22, PURPLE, True)
        name = text(slide, 457, y, 463, 60, title, 22, INK, True)
        if i:
            line(slide, 388, y - 7.5, 912, y - 7.5, RULE, 0.75)
        links.append((number, name))
    return links


def chapter_opener(chapter):
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    slide._element.cSld.set("name", CHAPTERS[chapter - 1])
    number = text(slide, 79, 177, 160, 80, f"{chapter:02}", 58, PURPLE, True)
    line(slide, 82, 270, 879, 270, RULE, 1.1)
    line(slide, 82, 270, 165, 270, PURPLE, 2.8)
    text(slide, 78, 285, 815, 72, CHAPTERS[chapter - 1], 39, INK, True)
    number.click_action.target_slide = deck.slides[0]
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
        "奖励信念如何引导探索、停止与选择？",
        "任务树有 14 个奖励节点。中心是起点，没有奖励。每个节点可能值 1 至 6 分，路径总奖励是沿途三个节点的奖励之和。紫色只标记一条候选路径。\n"
        "模型从均匀先验出发，在中心做初始观测。第 t 次注视位置为 iₜ，更新后所有节点的奖励信念记为 Bₜ。搜索时可以跨分支和回访。\n"
        "先计算假设继续时的下一眼分布 πₜ，用它求停止概率 hₜ。继续时按 πₜ 抽取下一眼，停止时按路径分布选择一条路径。"
        "各页图形均为算法示意。",
    )
    heading(s, 246, "14 个节点，8 条路径")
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
        (143, "注视", r"i_t", BLUE),
        (230, "信念更新", r"B_t", INK),
        (317, "停止概率", r"h_t", INK),
    ]:
        text(s, 592, y - 19, 125, 38, lab, 19, c, True, "right")
        eq(s, 753, y, sym, 24, c)
    arrow(s, 702, 167, 702, 203)
    arrow(s, 702, 254, 702, 290)
    for x, lab, sym, c in [(590, "继续注视", r"1-h_t", GREEN), (814, "停止选路", r"h_t", PURPLE)]:
        line(s, 702, 348, x, 348, c, 1.8)
        arrow(s, x, 348, x, 412, c, 1.8)
        eq(s, x + 41, 379, sym, 18, c)
        mid(s, x - 73, 419, 146, 32, lab, 18.2, c, True)
    eq(s, 590, 475, r"i_{t+1}\sim\pi_t", 22, GREEN)
    eq(s, 814, 475, r"p\sim\pi^{\rm path}_t", 22, PURPLE)
    line(s, 527, 475, 497, 475, GREEN, 1.25)
    line(s, 497, 475, 497, 143, GREEN, 1.25)
    arrow(s, 497, 143, 653, 143, GREEN, 1.25)


def observation():
    s = page(
        2,
        "离注视点越远，奖励越难辨认",
        "用 iₜ 表示注视位置，j 为任一目标节点。d 是两点间的欧氏距离，D 是任务树的最大节点间距。该观测模型作用于每个节点。\n"
        "真实奖励为 r 时，观测 o 正确的概率为 q_c(d)。另外五类平分错误概率。用 ℓ 表示这个观测似然，以下将省略条件 c 和距离 d。\n"
        "直接注视处的识别率固定为 1，最远处为 1/6。各条件单独估计 γ_c，值越大，离开注视点后识别率下降越快。右侧仅示意函数形状。",
    )
    heading(s, 245, "注视位置与目标节点", BLUE)
    xy = tree(s, 234, 274, 61, colors={6: BLUE, 12: PURPLE}, labels={6: "i_t", 12: "j"}, focus=6)
    x, y = xy[6]
    for k in range(3, 10, 2):
        line(s, x + 5 * k, y - 5 * k, x + 5 * k + 5, y - 5 * k - 5, GRAY, 1.35)
    eq(s, x + 47, y - 16, "d", 19.5, GRAY)
    heading(s, 701, "观测函数", INK)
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
    s.shapes.add_picture(bio, Pt(474), Pt(155), Pt(441), Pt(240)).name = "观测函数示意"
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
        "模型如何结合已有记忆与新观测？",
        "只看一个节点，省略节点下标。r 是候选奖励，r* 是任务设定的真实奖励。每个节点的信念 b 是六个奖励值上的概率分布。示意图设 r* 为 5。起始分布 u(r)=1/6。\n"
        "先按记忆保持率 ρ 将上一时刻的分布向均匀分布拉回。对六种可能的观测 o，分别把先验乘以对应的观测似然，再沿 r 归一化。\n"
        "真值只用于确定各种观测的生成概率 ℓ(o|r*)。将六个后验加权平均，得到唯一的下一时刻信念。模型对 14 个节点都这样更新，再从平均后的分布提取价值和熵。",
    )
    for x, t, c in [(172, "记忆衰减", BLUE), (479, "贝叶斯更新", INK), (787, "后验加权平均", PURPLE)]:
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
        "如何从奖励分布估计价值与不确定性？",
        "以下省略当前时间下标 t。左图沿用上一页更新后的节点信念。模型用期望奖励表示价值，减去中点 3.5 后除以 2.5，把价值缩放到 [−1,1]。\n"
        "每条路径的总奖励为三个节点奖励之和。在节点信念独立的假设下，路径信念由三个离散分布卷积得到，取值为 3 至 18。\n"
        "归一化熵衡量不确定性。节点有 6 个可能值，路径有 16 个。分布越集中，熵越小。后续用 Hⱼ 和 Hₚ 分别简写 H(bⱼ) 和 H(bₚ)。",
    )
    heading(s, 252, "节点奖励", BLUE)
    heading(s, 708, "路径总奖励", GREEN)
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
        "模型如何决定下一眼看哪里？",
        "每一眼都用当前的 14 个归一化价值、14 个归一化熵和 15 维位置独热编码。位置包括中心和 14 个节点。\n"
        "三个矩阵块对应一个 14×43 的无额外偏置线性映射。矩阵的每一行对应一个候选注视目标，因而一个位置的得分可以受全树信息影响。\n"
        "对 14 个得分做 softmax，得到继续搜索时的下一眼概率 πₜ。先算出分布给停止决策使用，只有在继续时才抽取下一眼。",
    )
    heading(s, 168, "输入", INK)
    heading(s, 475, "注视权重", INK)
    heading(s, 792, "候选节点", INK)
    parts = [
        ("节点价值", r"\mathbf v_t", 14, BLUE),
        ("节点熵", r"\mathbf H_t", 14, GREEN),
        ("当前位置", r"\mathbf s_t", 15, GRAY),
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
        "确定性和注视次数如何影响停止决策？",
        "模型把不确定性 H 转换成确定性 1−H。节点项按模型预测的下一眼分布 πₜ 加权，未使用真实下一眼。路径项取八条路径里最高的确定性。\n"
        "第三项为已完成的探索注视次数 t。初始中心观察时 t=0，之后每看一眼增加一次。\n"
        "hₜ 是此前未停止时，本步停止的条件概率。σ 为 logistic 函数。每个条件各有一个偏置和三个正权重，节点和路径确定性都以 0.5 为中心。",
    )
    for x, label, c in [
        (177, "加权节点确定性", BLUE),
        (480, "最大路径确定性", GREEN),
        (783, "注视次数", GRAY),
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
        "模型如何整合各层信息来选择路径？",
        "一条候选路径 p 包含三个节点 j₁、j₂、j₃。每一层把价值贡献与不确定性惩罚相减。三层分别学习一对正权重，同层节点共享权重。\n"
        "三层得分相加得到整条路径的分数。对八条完整路径同时做一次 softmax，得到停止后的路径选择分布。路径没有独立偏置。\n"
        "训练时根据真实注视历史更新信念，联合优化下一眼、停止时刻和最终路径选择。闭环模拟时模型自行产生注视、停止和路径选择。",
    )
    heading(s, 233, "候选路径", PURPLE)
    tree(s, 233, 277, 58, True, {2: PURPLE, 6: PURPLE, 14: PURPLE}, {2: "j_1", 6: "j_2", 14: "j_3"})
    line(s, 431, 126, 431, 384)
    for x, w, title, c in [
        (453, 106, "层级", INK),
        (563, 168, "价值", BLUE),
        (736, 178, "不确定性", GREEN),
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
        "树形规划任务中的自由探索与路径选择",
        "左图是任务树。14 个节点构成 8 条路径，六种符号对应 1 至 6 分。每条路径的总回报是沿途三个节点的奖励之和。左侧第一步有 4 分，最多拿 8 分。右侧第一步只有 2 分，最多却能拿 11 分。\n"
        "注视使当前符号更清晰，白色遮罩线仍然存在。实验有四种遮罩对比度，另有独立采集的无遮罩条件。\n"
        "猴子先在中心注视 200 毫秒，再自由查看任务树。自由探索时可以跨分支，也可以回到看过的节点。图中仅展示探索过程中的一眼。\n"
        "猴子回到中心并保持注视 300 毫秒后，中心标记消失，提示可以开始选路。之后每层在两个候选节点之间选择一个，注视 300 毫秒确认并获得该节点的液体奖励。下一层只保留选中分支下的选项。\n"
        "时间轴没有按实际时长缩放。后面统计的探索注视次数只包括自由探索期的节点注视。",
    )
    add_panel(s, "1a", (17, 116, 320, 388), "任务树、六种奖励符号与五种呈现条件")
    add_panel(s, "1b", (355, 116, 588, 388), "中央注视、自由探索、回到中心和逐层选择的事件时序")

    s = page(
        1,
        "视觉对比度如何影响探索与路径选择？",
        "左图是 Xixi 和 Yaya 的真实行为，共 50,262 个有效试次。两只猴子的最优路径选择率在五个条件下都高于随机选择的 12.5%。\n"
        "比较有遮罩的两个端点，对比度从 1 降至 0.0625 时，Xixi 的最优选择率从 44.4% 降至 27.5%，Yaya 从 53.7% 降至 43.6%。No mask 来自独立批次。\n"
        "Top 2 包含所有并列次优路径，因此随机基线随任务构成而变。误差条为按记录日重采样的逐点 95% 置信区间，Xixi 的 No mask 按试次重采样。\n"
        "右图统计探索注视次数。每次探索中连续注视同一节点只计一次，离开后回访另计。不计中心注视或选路阶段的注视，零次注视的试次保留。\n"
        "对比度从 1 降至 0.0625，Xixi 平均每次探索从 5.95 眼增至 6.60 眼，Yaya 从 9.14 眼增至 10.71 眼。两只猴子的最优路径选择率同时下降。\n"
        "这是条件间的比较，不能由此推断多看一眼会降低选择表现。接下来看哪些分叉更容易选错。",
    )
    # Keep c and d as separate linked originals, at the same visual scale.
    add_panel(s, "1c", (19, 116, 620, 376), "最优及前两名路径选择率")
    add_panel(s, "1d", (642, 116, 301, 376), "每个试次的平均探索注视次数")

    s = page(
        1,
        "猴子如何权衡即时奖励与路径总回报？",
        "回到任务示意图中的例子。先拿 4 分的一侧最多只能拿到 8 分，先拿 2 分的一侧却能拿到 11 分。把这类分叉归为冲突。如果即时奖励较大的一侧也能获得更高总回报，则归为一致。\n"
        "蓝色圆点是第一层，紫色三角是第二层。第一层比较左右两侧的最高总回报。第二层只在实际进入的子树内比较，即使第一层选错也计入。两侧即时奖励或最高剩余总分相同的分叉不参与一致与冲突的比较。第三层没有后续奖励。\n"
        "最低对比度下，第一层从一致到冲突，Xixi 选对的比例从 80.5% 降到 51.6%，Yaya 从 80.9% 降到 65.2%。第二层也有同方向差异。\n"
        "单看最终选择，还无法区分猴子没有充分查看未来奖励，还是在看过后仍偏好眼前奖励。",
    )
    add_panel(s, "1e", (30, 114, 900, 402), "第一层和第二层的一致与冲突条件下的最优分支选择率")


def model_summary():
    s = page(2, "奖励信念如何随注视逐步更新？")
    # Match the 183 × 92 mm layout of Figure 2a–c, including the 1 mm row gap.
    scale = 420 / 92
    left = (960 - 183 * scale) / 2
    for key, x, y, w, h, description in (
        ("2a", 0, 0, 94, 40, "从观测、信念更新到继续注视或停止选路的搜索流程"),
        ("2b", 94, 0, 89, 40, "两只猴子在五种视觉条件下的拟合观测函数"),
        ("2c", 0, 41, 183, 51, "Xixi 在对比度 0.25 下的注视序列与节点 14 的奖励信念更新"),
    ):
        add_panel(s, key, (left + x * scale, 111 + y * scale, w * scale, h * scale), description)


def prediction_chapter():
    single = (30, 111, 900, 420)
    left, right = (42, 111, 420, 420), (498, 111, 420, 420)

    s = page(3, "仅凭注视历史能否预测停止与路径选择？")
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
    for x, label in (
        (543, "基础倾向"),
        (599, "注视次数"),
        (663, "完整访问路径数"),
        (738, "最大回访次数"),
        (810, "位于第一层"),
        (890, "回访第一层"),
    ):
        width = 10.9 * len(label)
        mid(s, x - width / 2, 158, width, 14, label, 10.5, GRAY)
    add_panel(s, "3a", (42, 177, 420, 354), "路径选择预测的 Top 1 和 Top 2 准确率")
    add_panel(s, "3b", (498, 177, 420, 354), "停止预测的 ROC-AUC 和 I/D AUC")

    s = page(3, "用奖励信念引导探索能否改善行为预测？")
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
        (149, ("转移偏好",)),
        (241, ("未访问",)),
        (336, ("父节点已访问", "自身未访问")),
        (430, ("距上次访问的", "步数倒数")),
        (523, ("本侧覆盖率",)),
        (584, ("跨侧转移",)),
    ):
        for i, label in enumerate(labels):
            width = 12 * len(label)
            mid(s, x - width / 2, 142 + 14 * i, width, 14, label, 11.5, GRAY)
    add_panel(s, "3c", (30, 174, 900, 357), "下一次注视、停止和路径选择的测试集预测比较")

    s = page(3, "模型能否复现猴子的注视次数分布？")
    add_panel(s, "3d", single, "两只猴子与模型在五种视觉条件下的注视次数分布")

    s = page(3, "模型能否复现猴子对高回报路径的偏好？")
    add_panel(s, "3e", single, "按路径总奖励排名统计的最优及前两名路径选择率")

    s = page(3, "第一层奖励如何影响两只猴子的后续探索？")
    add_panel(s, "3f", left, "注视第一层节点后转向同侧后代节点的概率")
    add_panel(s, "3g", right, "第二、三层注视在高奖励侧和低奖励侧的分配比例")


def relative_gaze_weights():
    s = page(
        4,
        "如何计算各层的相对注视权重？",
        "以价值权重矩阵为例。W 的行是注视目标，列是信息来源。固定其他输入，让节点 7 的归一化期望价值增加一个单位。\n"
        "图中每层只比较一对兄弟节点。比如在第二层，比较节点 3 和 4。它们的注视概率之比取对数后，"
        "Softmax 的公共分母抵消，变化量正好是 W₃,₇ 减去 W₄,₇。节点 5、6 仍参与完整的注视策略。\n"
        "对第三层的八个节点分别找到同侧目标和它的兄弟，按目标层平均三组权重差，得到下一页矩阵的 L3 列。"
        "矩阵中行是注视目标层，列是信息来源层。熵权重采用相同的算法。",
    )
    orange = "BA521A"
    mid(s, 42, 115, 404, 29, "节点 7 的归一化价值增加 1 个单位", 16, PURPLE, True)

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

    for x, label, color in ((538, "层级", GRAY), (649, "注视偏好变化", INK),
                            (783, "同侧权重", GREEN), (885, "竞争权重", orange)):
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
    mid(s, 56, 449, 488, 38, "对节点 7–14 分别计算，按目标层取平均", 19, PURPLE, True)
    arrow(s, 547, 468, 599, 468, PURPLE, 1.6)
    for i, label in enumerate(("L3", "L2", "L1")):
        mid(s, 649 + 28 * i, 423, 26, 18, label, 11, PURPLE if not i else GRAY, True)
        mid(s, 618, 442 + 28 * i, 26, 26, label, 11, GRAY, True)
        for j in range(i + 1):
            shape(s, 649 + 28 * j, 442 + 28 * i, 26, 26, PURPLE if not j else "E8EEF1")
    mid(s, 742, 452, 176, 32, "L3 对各层的影响", 15, PURPLE, True)


def exploration_and_choice_chapter():
    s = page(4, "价值与不确定性如何引导探索？")
    add_panel(s, "4a", (30, 111, 900, 420), "猴子与模型在两个子节点之间的注视偏好")

    relative_gaze_weights()

    s = page(4, "猴子的探索偏好如何体现在模型权重中？")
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
        (67, ("向左注视的", "对数优势")),
        (145, ("分叉与对比度", "对应的偏置")),
        (220, ("即时奖励", "左 − 右")),
        (317.5, ("访问次数", "右 − 左")),
        (418.5, ("下游最高奖励", "左 − 右")),
    ):
        for i, label in enumerate(labels):
            mid(s, x - 38, 163 + 14 * i, 76, 14, label, 10.5, GRAY)
    add_panel(s, "4b", (17, 196, 456, 265), "分对比度组的奖励、较少访问和下游奖励系数")
    add_panel(s, "4c", (487, 196, 456, 265), "两组 Mask 条件的模型权重。行表示注视目标层，列表示信息来源层。")

    s = page(4, "价值与不确定性如何影响最终选择？")
    add_panel(s, "4d", (30, 111, 900, 420), "猴子与模型在最终路径上的分支选择")

    s = page(4, "探索与选择如何随奖励和访问次数变化？")
    eq(
        s,
        480,
        133,
        r"\log\frac{P_s(L)}{P_s(R)}=b_{p,c}^{s}"
        r"+\beta_V^{s}Z(\Delta r)+\beta_N^{s}Z(\Delta N)+\beta_D^{s}Z(\Delta D)",
        19,
    )
    add_panel(s, "4ef", (30, 162, 900, 370), "猴子与闭环模拟行为的 Softmax 回归系数及阶段间差值分布")


def stopping_and_search_chapter():
    s = page(
        5,
        "路径奖励越高，猴子越容易停止搜索吗？",
        "上一章讨论猴子在分叉处看哪边、选哪边。这一章讨论每次注视后，猴子是否还会继续搜索。\n"
        "四个 Mask 条件共 5,116 个验证任务。黑线是猴子的真实行为，绿线是每个任务一次闭环模拟。两者分别沿自己的注视序列计算。\n"
        "左图要求至少完整看过一条路径，横轴是看全三个节点的路径中最高的实际总奖励。右图使用八条路径中最高的期望总奖励，无需看全。两图的样本和纵轴刻度不同。\n"
        "按对比度和已完成的注视次数分层，并对各奖励组使用相同权重。两只猴子的停止概率都随奖励升高而上升。模型复现了总体趋势，但在最高奖励组低估了停止率。",
    )
    add_panel(s, "5a", (125, 111, 300, 420), "已完整查看路径的最高实际奖励与停止概率")
    add_panel(s, "5b", (535, 111, 300, 420), "八条路径的最高期望奖励与停止概率")

    s = page(
        5,
        "哪些因素最能预测猴子是否停止搜索？",
        "图 c 按猴子和五个视觉条件分别比较策略加权节点确定性、注视次数和最大路径确定性。共 7,540 个验证试次，从中央注视后开始，包含零次注视的试次。信念更新和注视策略保持固定。\n"
        "左列固定权重，用训练均值替换一项，衡量每试次停止负对数似然增加多少。右列分别重拟合完整和删项后的停止模型，衡量保留该项使验证集偏差降低的百分比。\n"
        "两种方法下，策略加权节点确定性在两只猴子的五个条件中贡献都最大。各项的相对贡献不能相加。\n"
        "图 d 只分析四个 Mask 条件。最高期望奖励至少为 11.5 且该路径归一化熵不超过 0.5 时，控制对比度、注视次数和奖励组后，下一眼可能查看的节点越不确定，猴子越少停止。",
    )
    add_panel(s, "5c", (29, 111, 582, 420), "五种视觉条件下三个停止特征的均值替换与删项重拟合结果")
    add_panel(s, "5d", (629, 111, 302, 420), "已有高价值低熵路径时，策略加权节点不确定性与停止概率")

    s = page(
        5,
        "找到高价值路径后，猴子会继续查看哪些路径？",
        "只看真实行为。每个试次取首次看全一条期望总奖励至少为 12.5 的路径且还有后续注视的时刻。这里不按熵筛选。Xixi 有 432 个试次，Yaya 有 488 个。\n"
        "排除当前路径后，按当时模型的选择概率取前两条竞争路径。下一眼若落在共享节点，再看后一眼能否区分两类路径。若在共享节点停止并选择当前路径，归为确认。\n"
        "左图的四类互斥。右图沿用同一分类，虚线固定路径集合、剩余注视次数和最终选择，将后续注视在 14 个节点间均匀随机化。\n"
        "两只猴子查看竞争路径的比例均高于这一基线。Xixi 的 89 次确认中有 87 次来自共享节点上停止后选择当前路径。该分类结合了最终选择，随机基线也未控制空间转移偏好。",
    )
    add_panel(s, "5e", (27, 157, 252, 309), "发现高价值路径后四类互斥搜索行为的比例")
    add_panel(s, "5f", (300, 157, 633, 293), "确认当前路径和查看竞争路径的比例与条件随机注视基线")


def supplement():
    s = page(
        "补充材料    图 5c",
        "搜索历史、路径价值与确定性对停止预测的贡献",
        "合并每只猴子的四个 Mask 条件，使用真实行为，从第一眼注视后开始分析。验证集包含 Xixi 的 2,882 个试次和 Yaya 的 2,230 个试次。\n"
        "在训练集拟合含 15 类特征的辅助逻辑回归，逐类删除并重新拟合。CPD 表示保留该类特征时，验证集偏差相对删项模型降低的百分比。误差线为按场次配对重采样得到的 95% 置信区间。\n"
        "策略加权节点确定性的贡献在两只猴子中均最大，Xixi 为 5.36%，Yaya 为 13.81%。这里的特征集、条件合并方式和起始时刻均与正文图 5c 不同，数值不能直接比较。",
    )
    add_panel(s, "5c_supp", (30, 111, 900, 420), "两只猴子在四个 Mask 条件下的 15 类停止预测特征及验证集 CPD")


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
