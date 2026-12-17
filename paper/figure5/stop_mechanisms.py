"""Figure 5 reward bins, deviance and supplementary STOP regression helpers."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.special import expit


VALUE = ("best", "gap")
BINS = {"seen": [6.5, 8.5, 10.5, 12.5], "best": [9.5, 10.5, 11.5, 12.5]}


def history(d):
    # Separate baseline log odds by contrast and step; pool the sparse right tail.
    keys = d.condition.astype(str) + "_" + d.step.clip(upper=15).astype(str)
    return pd.concat(
        [
            pd.get_dummies(keys, prefix="time", dtype=float),
            pd.get_dummies(d.node, prefix="node", drop_first=True, dtype=float),
            pd.get_dummies(d.n.clip(upper=5), prefix="complete", drop_first=True, dtype=float),
            d[["both", "revisit", "unique", "max_visits"]].astype(float),
            (d.revisit & d.layer.eq(1)).astype(float).rename("root_revisit"),
        ],
        axis=1,
    )


def logistic(x, y, penalty=0.01):
    """Newton updates. Small L2 on the summed loss stabilizes empty or separated strata."""
    x = csr_matrix(x)
    b = np.zeros(x.shape[1])
    ident = penalty * np.eye(len(b))
    for _ in range(60):
        p = expit(x @ b)
        score = x.T @ (y - p) - penalty * b
        h = (x.T @ x.multiply((p * (1 - p))[:, None])).toarray() + ident
        if np.max(np.abs(score)) < 1e-7:
            return b
        delta = np.linalg.solve(h, score)
        b += delta / max(1.0, np.max(abs(x @ delta)) / 5.0)
    raise ArithmeticError("Logit did not converge")


def deviance_reduction(full, without):
    """Percent reduction relative to a refitted reduced model on the same events."""
    return 100 * (1 - full / without)
