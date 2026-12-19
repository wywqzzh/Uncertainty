"""从已有统计表重画单幅论文图或图 1–5 全集。"""

import argparse
import subprocess
import sys

from . import assemble

PANELS = {
    1: (
        "a_task_structure",
        "b_trial_sequence",
        "cd_behavior_performance",
        "e_branch_decisions",
        "supp.choice_confusion",
        "supp.conditional_errors",
    ),
    2: ("panels",),
    3: ("panels",),
    4: ("panels",),
    5: (
        "abd_stop_regression",
        "c_stop_ablation",
        "ef_search_strategy",
        "supp.stop_cpd",
        "supp.stop_transfer",
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", type=int, choices=PANELS, nargs="?", help="省略时同时生成合订本")
    args = parser.parse_args()
    for number in [args.figure] if args.figure else PANELS:
        for module in PANELS[number]:
            # 各面板有独立的 matplotlib 设置和命令行选项。
            subprocess.run(
                [sys.executable, "-m", f"scripts.plot.figure{number}.{module}"], check=True
            )
        if number == 1:
            assemble.compose_figure1()
        elif number == 4:
            assemble.compose_figure4()
        elif number == 5:
            assemble.compose_figure5()
    if not args.figure:
        assemble.assemble_album()


if __name__ == "__main__":
    main()
