"""Paired task distributions of time-averaged drift, using one simulation per task."""

import argparse
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from analysis.evidence.evidence import (
    COLORS,
    VARIANTS,
    mean_trial_drift,
    simulation_paths,
)
from uncertainty.data.datasets import group_datasets
from uncertainty.models.diffusion import condition_snapshot
from uncertainty.paths import DIFFUSION_DIR, diffusion_path, simulation_path
from uncertainty.simulation.diffusion import load_state, state_path
from uncertainty.training.diffusion import load_model


def run(output=DIFFUSION_DIR, destination=None):
    from analysis.evidence.combined import save

    output = Path(output)
    destination = Path(destination) if destination else output / 'figs/summary'
    torch.set_num_threads(2)
    rows, counts = [], []
    for group in ('xixi_bhv', 'yaya_mvb'):
        for variant in VARIANTS:
            checkpoint = diffusion_path(output, group, variant == 'forgetting')
            model, geometry, record = load_model(checkpoint, 'cpu')
            for condition, (contrast, dataset) in enumerate(zip(COLORS, group_datasets(group))):
                data = checkpoint.parent / 'data' / dataset
                observed = joblib.load(data / 'stopped_evidence.joblib')['trial_speed']
                observed = observed[observed.source == 'Inferred'].reset_index(drop=True)
                source = simulation_path(checkpoint.parent / 'data', dataset, seed=1234)
                generated = joblib.load(source)
                np.testing.assert_array_equal(generated.trial_uid, observed.trial_uid)
                simulation = load_state(state_path(source, 1234))
                snapshot = condition_snapshot(model, record['config'], geometry, condition)
                paths = simulation_paths(simulation, float(snapshot.boundary))
                parts = []
                for start in range(0, len(observed), 128):
                    section = slice(start, start + 128)
                    with torch.no_grad():
                        drift = snapshot.race_drifts(torch.from_numpy(simulation.beliefs[section])).numpy()
                    parts.append(
                        mean_trial_drift(
                            drift,
                            paths['lengths'][section],
                            paths['duration'][section],
                            paths['choices'][section],
                        )
                    )
                speed = np.concatenate(parts)
                keep = ~paths['truncated']
                counts.append(
                    dict(
                        group=group,
                        variant=variant,
                        contrast=contrast,
                        real_tasks=len(observed),
                        simulated_tasks=len(generated),
                        paired_tasks=int(keep.sum()),
                        excluded_pairs=int((~keep).sum()),
                    )
                )
                for label, values in [
                    ('Observed', observed[['chosen_drift', 'other_drift']].to_numpy()),
                    ('Simulated', speed),
                ]:
                    for j, signal in enumerate(('Chosen', 'Unchosen')):
                        rows.append(
                            pd.DataFrame(
                                dict(
                                    trial_uid=observed.trial_uid[keep].to_numpy(),
                                    group=group,
                                    variant=variant,
                                    contrast=contrast,
                                    source=label,
                                    signal=signal,
                                    drift=values[keep, j],
                                )
                            )
                        )
                print(f'drift distribution: {group} {variant} {contrast}', flush=True)
    table = pd.concat(rows, ignore_index=True)
    stats = []
    fig, axes = plt.subplots(
        len(VARIANTS),
        4,
        squeeze=False,
        figsize=(24, 5.5 * len(VARIANTS)),
        layout='constrained',
        sharey='col',
    )
    for row, (variant, memory) in enumerate(VARIANTS.items()):
        for gi, (group, monkey) in enumerate([('xixi_bhv', 'Xixi'), ('yaya_mvb', 'Yaya')]):
            for col, signal in enumerate(('Chosen', 'Unchosen')):
                ax = axes[row, 2 * gi + col]
                for index, (contrast, color) in enumerate(COLORS.items()):
                    for label, offset, marker in [('Observed', -0.19, 'o'), ('Simulated', 0.19, 's')]:
                        values = table.loc[
                            (table.group == group)
                            & (table.variant == variant)
                            & (table.contrast == contrast)
                            & (table.source == label)
                            & (table.signal == signal),
                            'drift',
                        ].to_numpy()
                        q05, q25, median, q75, q95 = np.quantile(values, [0.05, 0.25, 0.5, 0.75, 0.95])
                        mean = values.mean()
                        x = index + offset
                        violin = ax.violinplot(
                            values,
                            positions=[x],
                            widths=0.32,
                            showmeans=False,
                            showmedians=False,
                            showextrema=False,
                        )
                        for body in violin['bodies']:
                            body.set_facecolor(color)
                            body.set_edgecolor(color)
                            body.set_alpha(0.16 if label == 'Observed' else 0.40)
                        ax.vlines(x, q05, q95, color=color, lw=1)
                        ax.vlines(x, q25, q75, color=color, lw=4)
                        ax.plot(
                            x,
                            mean,
                            marker,
                            color=color,
                            mfc='white' if label == 'Observed' else color,
                            ms=5,
                        )
                        stats.append(
                            dict(
                                group=group,
                                variant=variant,
                                contrast=contrast,
                                source=label,
                                signal=signal,
                                n=len(values),
                                mean=mean,
                                sd=values.std(ddof=1),
                                q05=q05,
                                q25=q25,
                                median=median,
                                q75=q75,
                                q95=q95,
                            )
                        )
                ax.axhline(0, color='#999999', lw=0.7)
                ax.set(
                    title=f'{monkey} · {memory}\n{signal if col == 0 else "Other seven paths: mean"}',
                    xticks=range(5),
                    xticklabels=['Ref.', '1', '0.25', '0.125', '0.0625'],
                    xlabel='Contrast',
                    ylabel='Trial mean drift' if col == 0 else '',
                )
                ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Trial-to-trial drift variability', fontsize=18)
    fig.supxlabel(
        'Open circle: observed-history posterior mean; filled square: simulation seed 1234. Markers: mean.\n'
        'Thick lines: 25–75%; thin lines: 5–95% trial quantiles (not confidence intervals). Same paired tasks; truncated pairs excluded.',
        fontsize=11,
    )
    folder = output / 'batch'
    table.to_csv(folder / 'drift_distribution_trials.csv', index=False)
    pd.DataFrame(stats).to_csv(folder / 'drift_distribution_summary.csv', index=False)
    pd.DataFrame(counts).to_csv(folder / 'drift_distribution_counts.csv', index=False)
    save(fig, destination / '4.3_drift_distribution', pdf=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DIFFUSION_DIR)
    args = parser.parse_args()
    run(args.output)
