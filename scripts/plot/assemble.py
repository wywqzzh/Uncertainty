"""Assemble the existing vector panels. No task data or model access."""

import pymupdf

from scripts.paper import PAPER_FIGURES as ROOT

MM = 72 / 25.4


def panel_page(output, folder, width, height, layout):
    page = output.new_page(width=width * MM, height=height * MM)
    for name, x, y, w in layout:
        with pymupdf.open(folder / f"{name}.pdf") as source:
            bounds = source[0].rect
            h = w * bounds.height / bounds.width
            if y + h > height + 0.05 or x + w > width + 0.05:
                raise ValueError(f"Panel outside page: {name}")
            rect = pymupdf.Rect(x * MM, y * MM, (x + w) * MM, (y + h) * MM)
            page.show_pdf_page(rect, source, 0)
    return page


def compose(number, width, height, layout):
    folder = ROOT / f"figure{number}"
    with pymupdf.open() as output:
        page = panel_page(output, folder, width, height, layout)
        output.save(folder / f"figure{number}.pdf", garbage=4, deflate=True)
        page.get_pixmap(dpi=350).save(folder / f"figure{number}.png")


def compose_figure4():
    # The regression and weight matrix need a full row each at journal width.
    exploration = [
        ("a_sibling_comparison", 2, 2, 179),
        ("b_behavior_softmax", 22, 82, 139),
        ("c_sibling_weights", 22, 162, 139),
    ]
    choice = [("d_choice_comparison", 2, 2, 179), ("ef_density", 2, 82, 179)]
    compose(4, 183, 415, exploration + [(p, x, y + 242, w) for p, x, y, w in choice])
    folder = ROOT / "figure4"
    with pymupdf.open() as doc:
        panel_page(doc, folder, 183, 242, exploration)
        panel_page(doc, folder, 183, 173, choice)
        doc.save(folder / "figure4_print.pdf", garbage=4, deflate=True)


def compose_figure1():
    compose(
        1,
        183,
        240,
        [
            ("a_task_structure", 2, 2, 58),
            ("b_trial_sequence", 62, 2, 119),
            ("c_optimal_choice", 2, 52, 179),
            ("d_fixation_count", 47, 111, 89),
            ("e_branch_levels", 2, 169, 179),
        ],
    )


def main():
    compose_figure1()
    compose_figure4()
    compose_figure5()
    assemble_album()


def compose_figure5():
    """Pair reward, STOP mechanisms and follow-up search in three rows."""
    compose(
        5,
        183,
        255,
        [
            ("a_stop_by_reward", 2, 2, 88),
            ("b_stop_by_expected_reward", 93, 2, 88),
            ("c_certainty_gain", 2, 92, 118),
            ("d_policy_uncertainty", 122, 92, 59),
            ("e_search_composition", 2, 184, 56),
            ("f_search_vs_chance", 60, 184, 121),
        ],
    )


def assemble_album():
    with pymupdf.open() as album:
        contents = []
        for number in range(1, 6):
            name = f"figure{number}_print" if number in (3, 4) else f"figure{number}"
            with pymupdf.open(ROOT / f"figure{number}/{name}.pdf") as doc:
                for page in doc:
                    title = f"Figure {number}"
                    if number == 3:
                        title += ("a–c   Test", "d–g   All tasks")[page.number]
                    if number == 4:
                        title += ("a–c   Exploration", "d–f   Choice and stage differences")[
                            page.number
                        ]
                    contents.append([1, title, len(album) + page.number + 1])
                album.insert_pdf(doc)
        album.set_toc(contents)
        album.set_metadata({"title": "Figures 1–5"})
        album.save(ROOT / "figures_1-5.pdf", deflate=True, garbage=4)


if __name__ == "__main__":
    main()
