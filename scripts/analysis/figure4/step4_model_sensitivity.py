"""Figure 4c. Signed effects of a candidate's own and downstream inputs on sibling log odds."""

from itertools import combinations_with_replacement

import numpy as np
import pandas as pd

from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.records import load_job
from uncertainty.paths import FITS
from uncertainty.task import make_geometry

from . import GROUPS
from . import TABLES as DATA

LEVELS = tuple(combinations_with_replacement((1, 2, 3), 2))

PATHS = make_geometry(1, layout="bhv").paths
OUT = DATA / "weights"


def contrasts(weight):
    """Each distinct (candidate, input node) contributes once, even on shared paths."""
    if weight.shape != (14, 43):
        raise ValueError("Expected a 14 × 43 fixation readout")
    rows = []
    for target, source in LEVELS:
        for node, feature in np.unique(PATHS[:, [target - 1, source - 1]], axis=0):
            j, k = node - 1, feature - 1
            sibling = j ^ 1
            for block, col in (("value", k), ("entropy", k + 14)):
                rows.append(
                    dict(
                        block=block,
                        target=target,
                        source=source,
                        node=node,
                        sibling=sibling + 1,
                        feature_node=feature,
                        relative_weight=weight[j, col] - weight[sibling, col],
                    )
                )
    return pd.DataFrame(rows)


def collect():
    parts = []
    for job in jobs(15):
        if job.group not in GROUPS:
            continue
        model, fit = load_job(job, root=FITS)
        w = model.gaze.weight.detach().cpu().numpy()
        parts.append(
            contrasts(w).assign(
                monkey=job.monkey.capitalize(), fit=job.group, state_sha256=fit["state_sha256"]
            )
        )
    detail = pd.concat(parts, ignore_index=True)
    keys = ["monkey", "fit", "block", "target", "source"]
    # The task is a balanced tree. Give each branch equal weight within a sibling pair.
    sides = detail.groupby(keys + ["node", "sibling"], as_index=False).relative_weight.mean()
    sides["parent"] = (sides.node - 1) // 2
    pairs = sides.groupby(keys + ["parent"], as_index=False).relative_weight.mean()
    summary = pairs.groupby(keys, as_index=False).agg(
        weight=("relative_weight", "mean"),
        n_pairs=("parent", "size"),
        positive_pairs=("relative_weight", lambda x: (x > 0).sum()),
    )
    return detail, pairs, summary


def main():
    detail, pairs, summary = collect()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, table in (("by_node", detail), ("by_pair", pairs), ("by_level", summary)):
        table.to_csv(OUT / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
