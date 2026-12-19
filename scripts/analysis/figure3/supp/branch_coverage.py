"""按条件保存深入探索、分支注视分配和两侧覆盖情况。"""

from scripts.paper import CONDITIONS


def save_details(table, folder):
    folder.mkdir(exist_ok=True, parents=True)
    metrics = {
        "f_descend_by_contrast": ("grouped_l1", "grouped_l2"),
        "g_gaze_share_by_contrast": ("relative_l1", "relative_l2"),
        "h_branch_coverage": ("both_contrast",),
        "i_both_branches_by_contrast": ("both_length",),
    }
    for name, keys in metrics.items():
        sub = table[table.condition.isin(CONDITIONS) & table.metric.isin(keys)]
        sub.to_csv(folder / f"{name}.csv", index=False)
