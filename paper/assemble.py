"""Assemble the existing vector panels. No task data or model access."""

import pymupdf

from uncertainty.paths import FIGURES

ROOT = FIGURES / "paper"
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
    exploration = [
        ("a_sibling_comparison", 2, 2, 267),
        ("b_behavior_softmax", 2, 120, 132),
        ("c_sibling_weights", 137, 120, 132),
    ]
    choice = [("d_choice_comparison", 2, 2, 267), ("ef_density", 2, 119, 267)]
    compose(4, 271, 448, exploration + [(p, x, y + 194, w) for p, x, y, w in choice])
    folder = ROOT / "figure4"
    with pymupdf.open() as doc:
        panel_page(doc, folder, 271, 194, exploration)
        panel_page(doc, folder, 271, 254, choice)
        doc.save(folder / "figure4_print.pdf", garbage=4, deflate=True)


def main():
    compose(
        1,
        278,
        210,
        [
            ("a_task_structure", 2, 2, 89),
            ("b_trial_sequence", 93, 2, 183),
            ("c_optimal_choice", 2, 77, 183),
            ("d_fixation_count", 187, 77, 89),
            ("e_branch_levels", 47.5, 137, 183),
        ],
    )
    compose_figure4()
    compose_figure5()
    assemble_album()


def compose_figure5():
    """Place the wide STOP ablation beside a–b, with d–f on the second row."""
    compose(
        5,
        278,
        190,
        [
            ("a_stop_by_reward", 3, 2, 66),
            ("b_stop_by_expected_reward", 71, 2, 67.5),
            ("c_certainty_gain", 140.5, 2, 134.5),
            ("d_policy_uncertainty", 3, 103, 60),
            ("e_search_composition", 65, 103, 69),
            ("f_search_vs_chance", 136, 103, 139),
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
                        title += ("a–c   Exploration", "d–f   Choice and stage differences")[page.number]
                    contents.append([1, title, len(album) + page.number + 1])
                album.insert_pdf(doc)
        album.set_toc(contents)
        album.set_metadata({"title": "Figures 1–5"})
        album.save(ROOT / "figures_1-5.pdf", deflate=True, garbage=4)


if __name__ == "__main__":
    main()
