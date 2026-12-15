"""Verify each experiment A fit and summarize its recovery at the selected epoch."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import DATA, FIGS, REPEATS, manifest
from .diagnostics import low_contrast_pairs, time_weights
from .metrics import compare, compensation, generator, summarize


def collect(root, device, first=False):
    folder = root / ('pilot' if first else 'summary')
    folder.mkdir(exist_ok=True)
    matrices = {}
    runs, scalars, blocks, policy, scores = [], [], [], [], []
    jobs = sorted(manifest(root), key=lambda row: (row["monkey"], row["group"], int(row["repeat"])))
    for row in jobs:
        repeat = int(row['repeat'])
        if first and repeat != 1:
            continue
        template = row['monkey'] + '_' + row['group']
        if repeat == 1:
            ref_digest = row['truth_sha256']
            truth = generator(root, template, ref_digest)
            group = []
        if ref_digest != row['truth_sha256']:
            raise ValueError('True weights vary within a template')
        run, s, b, p, y, base, est = compare(root, row, truth, device)
        runs.append(run)
        scalars.extend(s)
        blocks.extend(b)
        policy.extend(p)
        scores.extend(y)
        group.append(est)
        if first or repeat == REPEATS:
            matrices[template] = np.stack([base, *group])
            print(template, 'replayed', len(group), 'fits', flush=True)
    runs, scalars, blocks, policy, scores = map(
        pd.DataFrame, (runs, scalars, blocks, policy, scores)
    )
    n = 1 if first else REPEATS
    assert len(runs) == 6 * n and len(matrices) == 6 and len(policy) == 10 * n
    assert len(scalars) == 102 * n and len(blocks) == 24 * n and len(scores) == 80 * n
    assert runs.seed.is_unique and runs.sha256.is_unique
    output = dict(
        runs=runs, scalars=scalars, gaze_blocks=blocks, gaze_policy=policy, behavior=scores
    )
    if not first:
        output.update(
            scalar_summary=summarize(scalars),
            behavior_summary=summarize(scores, 'metric'),
            error_correlations=compensation(scalars),
            low_contrast_pairs=low_contrast_pairs(scalars),
            time_weights=time_weights(root, scalars),
        )
        for src, dest, keys, values in (
            (
                blocks,
                'gaze_blocks_summary',
                ['monkey', 'group', 'block'],
                ['correlation', 'relative_error', 'mae', 'rmse'],
            ),
            (
                policy,
                'gaze_policy_summary',
                ['monkey', 'group', 'condition'],
                ['tv', 'agreement', 'kl', 'fixation_tv', 'choice_tv', 'stop_tv', 'terminal_tv'],
            ),
        ):
            aggregate = src.groupby(keys, sort=False)[values].agg(['mean', 'std'])
            aggregate.columns = ['_'.join(col) for col in aggregate.columns]
            output[dest] = aggregate.reset_index()
    for name, df in output.items():
        if name != 'error_correlations' and not np.isfinite(df.select_dtypes('number')).all().all():
            raise ValueError('Invalid estimates: ' + name)
        df.to_csv(folder / f'{name}.csv', index=False)
    np.savez_compressed(folder / 'gaze_centered.npz', **matrices)
    print(
        runs.groupby(['monkey', 'group'], sort=False)[['best', 'score', 'seconds']].mean().round(3)
    )
    print(
        scalars[scalars.parameter.isin(['gamma', 'retention', 'q1'])]
        .groupby('parameter')
        .error.apply(lambda x: x.abs().mean())
    )
    print(
        'Mean gaze TV',
        policy.tv.mean(),
        'Mean validation score gap',
        scores[scores.metric == 'score'].error.mean(),
    )
    return folder


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=DATA)
    p.add_argument('--figures', type=Path, default=FIGS)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        '--first',
        action='store_true',
        help='Audit the first six replicates before launching the rest',
    )
    mode.add_argument('--plot-only', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    if not args.plot_only:
        collect(args.root, args.device, args.first)
    if not args.first:
        from .plots import draw

        draw(args.root / 'summary', args.figures)
