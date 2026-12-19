"""图 1 补充分析。按最优路径类型统计实际选择，分母包含并列情况。"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.paper import CONDITIONS
from scripts.paper import SUBJECTS as MONKEYS
from uncertainty.data.datasets import SUBJECTS, group_datasets

from .path_patterns import TABLE_DIR, trial_patterns

ROWS = ("ccc", "cic", "icc", "iic")
COLS = ROWS + tuple(code[:2] + "i" for code in ROWS)
GROUPS = {
    "No tie": COLS,
    "Tie at level 2": ("ctc", "itc", "cti", "iti"),
    "Tie at level 3": ("cct", "cit", "ict", "iit"),
    "Both ties": ("ctt", "itt"),
}
ALL_COLS = sum(GROUPS.values(), ())


def summarise():
    parts = []
    details = []
    for monkey in MONKEYS:
        datasets = group_datasets(SUBJECTS[monkey.lower()])
        for condition, dataset in zip(CONDITIONS, datasets, strict=True):
            codes, optimal, chosen = trial_patterns(dataset)
            if set(optimal) != set(ROWS) or not np.isin(codes, ALL_COLS).all():
                raise ValueError(f"Unexpected path patterns in {dataset}")
            pairs = pd.DataFrame(dict(optimal=optimal, chosen=chosen))
            parts.append(pairs.assign(monkey=monkey, condition=condition))
            for row in ROWS:
                subset = optimal == row
                options, choices = codes[subset], chosen[subset]
                for group, labels in GROUPS.items():
                    for code in labels:
                        # Several paths in one tree can share a code when siblings tie.
                        available = int((options == code).any(axis=1).sum())
                        n = int((choices == code).sum())
                        details.append(
                            dict(
                                monkey=monkey,
                                condition=condition,
                                optimal=row,
                                chosen=code,
                                tie_group=group,
                                n=n,
                                row_trials=len(choices),
                                available_trials=available,
                                fraction=n / len(choices),
                            )
                        )
    data = pd.concat(parts, ignore_index=True)
    tables = []
    for keys in (["monkey", "condition"], ["monkey"], []):
        counts = data.groupby(keys + ["optimal", "chosen"]).size().rename("n").reset_index()
        counts["row_trials"] = counts.groupby(keys + ["optimal"]).n.transform("sum")
        counts["fraction"] = counts.n / counts.row_trials
        for key in ("monkey", "condition"):
            if key not in keys:
                counts[key] = "All"
        tables.append(counts)
    return pd.concat(tables, ignore_index=True), pd.DataFrame(details)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--table-dir", type=Path, default=TABLE_DIR)
    args = parser.parse_args()
    table, details = summarise()
    args.table_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.table_dir / "choice_confusion.csv", index=False)
    details.to_csv(args.table_dir / "choice_confusion_by_contrast.csv", index=False)


if __name__ == "__main__":
    main()
