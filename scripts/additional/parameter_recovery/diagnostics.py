"""Paired differences between low contrasts and the selected versus final STOP slope."""

from itertools import combinations

import joblib
import numpy as np
import pandas as pd

from .metrics import CONDITIONS


def low_contrast_pairs(scalars):
    rows = []
    low = scalars[(scalars.group == 'low') & (scalars.parameter == 'q1')]
    for animal, sub in low.groupby('monkey'):
        wide = sub.pivot(index='job', columns='condition', values=['truth', 'estimate'])
        for a, b in combinations(CONDITIONS[2:], 2):
            truth = wide['truth'][a] - wide['truth'][b]
            diff = wide['estimate'][a] - wide['estimate'][b]
            same_order = np.sign(truth) == np.sign(diff)
            rows.append(
                dict(
                    monkey=animal,
                    first=a,
                    second=b,
                    n=len(diff),
                    truth=truth.iloc[0],
                    mean=diff.mean(),
                    sd=diff.std(),
                    mae=(diff - truth).abs().mean(),
                    correct_order=int(same_order.sum()),
                )
            )
    return pd.DataFrame(rows)


def time_weights(root, scalars):
    out = []
    for job, g in scalars[scalars.parameter == 'count_weight'].groupby('job'):
        rec = joblib.load(root / 'fits' / job / 'fit.joblib')
        for j, c in enumerate(rec['config']['model']['joint_contrast']['contrasts']):
            ref = g[g.condition == c].iloc[0]
            for entry in rec['history']:
                if 'score' in entry:
                    out.append(
                        dict(
                            job=job,
                            monkey=rec['monkey'],
                            condition=c,
                            epoch=entry['epoch'],
                            selected=entry['epoch'] == rec['best_epoch'],
                            score=entry['score'],
                            truth=ref.truth,
                            estimate=entry['count_weight'][j],
                        )
                    )
    return pd.DataFrame(out)
