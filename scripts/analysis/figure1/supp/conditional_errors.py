"""Supplement to Figure 1. Conditional errors at successive choices along the optimal path."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.paper import CONDITIONS
from scripts.paper import SUBJECTS as MONKEYS
from uncertainty.data.datasets import SUBJECTS, group_datasets

from ..step1_behavior_performance import TABLES
from .path_patterns import trial_patterns

STEM = "conditional_error_by_choice_level"
PATTERNS = ("CCC", "CIC", "ICC", "IIC")
LEVELS = (1, 2, 3)


def conditional_counts(pattern, choices):
    """Each optimal fork has distinct sibling rewards, so C/I identifies its child.

    Once a choice diverges, later letters (including ties) are irrelevant.
    """
    remaining = list(choices)
    for depth, target in enumerate(pattern):
        eligible = len(remaining)
        remaining = [s for s in remaining if s[depth] == target]
        errors = eligible - len(remaining)
        yield dict(
            level=depth + 1,
            eligible=eligible,
            errors=errors,
            error_rate=errors / eligible if eligible else np.nan,
        )


def summarise():
    rows = []
    for monkey in MONKEYS:
        datasets = group_datasets(SUBJECTS[monkey.lower()])
        for condition, dataset in zip(CONDITIONS, datasets, strict=True):
            _, optimal, chosen = trial_patterns(dataset)
            optimal, chosen = np.char.upper(optimal), np.char.upper(chosen)
            if not np.isin(optimal, PATTERNS).all():
                raise ValueError(f"Unexpected optimal path type in {dataset}")
            for pattern in PATTERNS:
                choices = chosen[optimal == pattern]
                for counts in conditional_counts(pattern, choices):
                    rows.append(
                        dict(
                            monkey=monkey,
                            condition=condition,
                            optimal=pattern,
                            trials=len(choices),
                            **counts,
                        )
                    )
    table = pd.DataFrame(rows)
    return table


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--table-dir", type=Path, default=TABLES / "supp")
    args = parser.parse_args()
    table = summarise()
    args.table_dir.mkdir(exist_ok=True, parents=True)
    table.to_csv(args.table_dir / f"{STEM}.csv", index=False)


if __name__ == "__main__":
    main()
