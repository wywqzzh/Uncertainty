#!/usr/bin/env python
"""Plot empirical switch probability by preceding same-side run length."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))

import joblib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from uncertainty.task import make_geometry
from uncertainty.categorical.switch_calibration import switch_statistics


def load_statistics(path: Path) -> dict:
    frame = joblib.load(path)
    sequences = frame.loc[frame['choice_valid'], 'fixation_seq'].tolist()
    lengths = np.array([len(sequence) for sequence in sequences], dtype=np.int64)
    fixations = np.full((len(lengths), lengths.max(initial=0)), -1, dtype=np.int64)
    for row, sequence in enumerate(sequences):
        fixations[row, :len(sequence)] = sequence
    return switch_statistics(fixations, lengths, make_geometry(1.).side)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', required=True)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/processed')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    statistics = [load_statistics(
        args.data_dir / "Xixi_mask_8" / f'{name}.joblib'
        if name == "Xixi_mask_8" or name.startswith("Xixi_mask_8_")
        else args.data_dir / f'{name}.joblib') for name in args.datasets]
    maximum = max(max(item['run_lengths']) for item in statistics)
    figure, axes = plt.subplots(1, len(statistics), figsize=(6*len(statistics), 5.5),
                                squeeze=False, layout='constrained', sharey=True)
    for index, (name, item, axis) in enumerate(zip(args.datasets, statistics, axes[0])):
        r = np.array(item['run_lengths'])
        counts = np.array(item['opportunities'])
        switches = np.array(item['switches'])
        rates = switches / counts
        axis.barh(r, rates, height=.62, color=('#287b9b', '#c05843')[index % 2])
        for length, probability, hits, count in zip(r, rates, switches, counts):
            axis.text(.99, length, f'{probability:.2%}   ({hits:,}/{count:,})',
                      va='center', ha='right', fontsize=10,
                      bbox=dict(facecolor='white', edgecolor='none', alpha=.9, pad=2))
            print(f'{name}: r={length} switches={hits} opportunities={count} probability={probability:.6f}')
        axis.set(title=f'{name}\nCompleted-run mean = {item["center"]:.4f}',
                 xlabel='Switch probability', xlim=(0, 1.02), ylim=(maximum+.65, .35),
                 yticks=np.arange(1, maximum+1), ylabel='Consecutive same-side fixations before decision (r)')
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(axis='x', alpha=.2)
        axis.set_axisbelow(True)
    figure.suptitle('Observed switching by same-side run length', fontsize=15)
    figure.supxlabel('Choice-valid, deduplicated trials. Labels: switches / observed next-fixation opportunities.\n'
                     'Trial-ending runs have no next decision; no cross-trial transitions. No fitted curve.', fontsize=9)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=170, facecolor='white')
    plt.close(figure)
    print(f'saved {args.output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
