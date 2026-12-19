"""Compare Mask choice matrices with within-day, within-optimal-type permutations."""

from itertools import combinations

import joblib
import numpy as np
import pandas as pd

from uncertainty.data.datasets import (
    CONTRASTS,
    DATASET_PATHS,
    SUBJECTS,
    frozen_split,
    group_datasets,
)

from .choice_confusion import ALL_COLS, ROWS
from .path_patterns import TABLE_DIR, trial_patterns

B = 4999


def normalize(x):
    return x / x.sum(-1, keepdims=True)


def cosine(a, b):
    return (a * b).sum((-1, -2)) / np.sqrt(
        (a * a).sum((-1, -2)) * (b * b).sum((-1, -2))
    )


def tv(a, b):
    return np.abs(a - b).sum(-1).mean(-1) / 2


def null(a, b, rng):
    """Shuffle contrast labels in each day and row, preserving both group sizes."""
    first = np.zeros((B, 4, 18), dtype=int)
    for day in range(len(a)):
        for i in range(4):
            n = a[day, i].sum()
            if n:
                first[:, i] += rng.multivariate_hypergeometric(
                    a[day, i] + b[day, i], n, size=B
                )
    second = (a + b).sum(0) - first
    return normalize(first), normalize(second)


def main():
    rng = np.random.default_rng(1234)
    details = pd.read_csv(TABLE_DIR / "choice_confusion_by_contrast.csv")
    out = []
    for m, g in SUBJECTS.items():
        parts = []
        for c, ds in zip(CONTRASTS, group_datasets(g)[1:], strict=True):
            ids = frozen_split(ds)
            frame = (
                joblib.load(DATASET_PATHS[ds])
                .set_index("trial_uid")
                .loc[ids["train"] + ids["validation"] + ids["test"]]
            )
            opt, choices = trial_patterns(ds)[1:]
            parts.append(
                pd.DataFrame(
                    dict(
                        day=frame.session_id.values, optimal=opt, chosen=choices, cond=c
                    )
                )
            )
        data = pd.concat(parts)
        ndays = data.day.nunique()
        idx = pd.MultiIndex.from_product(
            [CONTRASTS, sorted(data.day.unique()), ROWS, ALL_COLS]
        )
        arr = (
            data.groupby(["cond", "day", "optimal", "chosen"])
            .size()
            .reindex(idx, fill_value=0)
            .to_numpy()
            .reshape(4, ndays, 4, 18)
        )
        check = (
            details.loc[
                (details.monkey == m.title()) & (details.condition != "No mask")
            ]
            .n.to_numpy()
            .reshape(4, 4, 18)
        )
        np.testing.assert_array_equal(arr.sum(1), check)
        for version in ("full", "errors"):
            if version == "errors":
                arr[:, :, np.arange(4), np.arange(4)] = 0
            for i, j in combinations(range(4), 2):
                a, b = arr[i], arr[j]
                x, y = normalize(a.sum(0)), normalize(b.sum(0))
                cos = cosine(x, y)
                u, v = null(a, b, rng)
                h = cosine(u, v)
                out.append(
                    dict(
                        monkey=m.title(),
                        version=version,
                        contrast_a=CONTRASTS[i],
                        contrast_b=CONTRASTS[j],
                        cosine=cos,
                        pearson=np.corrcoef(x.ravel(), y.ravel())[0, 1],
                        tv=tv(x, y),
                        null_cosine_median=np.median(h),
                        p=(1 + (h <= cos).sum()) / (1 + B),
                    )
                )
    d = pd.DataFrame(out)
    ind = d.p.sort_values().index
    d.loc[ind, "holm_p"] = np.minimum(
        1, (d.p.loc[ind] * np.arange(len(d), 0, -1)).cummax()
    )
    print(d.round(5).to_string(index=False))
    d.to_csv(TABLE_DIR / "mask_matrix_similarity.csv", index=False)


if __name__ == "__main__":
    main()
