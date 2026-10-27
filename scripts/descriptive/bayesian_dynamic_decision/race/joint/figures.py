"""Keep joint analysis figures in figs/<dataset>/ and figs/summary/."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[5]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

EXTENSIONS = {'.png', '.pdf'}
OBSERVABLE_NAMES = {
    '3.1_stopping': '3.3_stopping',
    '3.2_reward_guided_search': '3.4_reward_guided_search',
    '3.3_choice': '3.5_choice',
}
LENGTH_NAMES = {
    '1_chosen_evidence_by_time': '4.2_chosen_evidence_by_time',
    '2_chosen_evidence_by_progress': '4.3_chosen_evidence_by_progress',
}
SUMMARY_NAMES = {
    '1_prediction_accuracy': '1.1_prediction_accuracy',
    '2_fixation_count_distributions': '3.1_fixation_count_distributions',
    '3_observation_function': '2.1_observation_function',
}
TRAINING_NAMES = {'1.6_training_history': '1.2_training_history'}
CONTRAST_NAMES = {'1_contrast_evidence_alignment': '4.1_contrast_evidence_alignment'}


def figure_name(path, label='', names=None):
    stem = (names or {}).get(path.stem, path.stem)
    if stem.startswith('fixations_'):
        stem = '4.2_contrast_evidence_' + stem
    number, description = stem.split('_', 1)
    return f'{number}_{label}_{description}{path.suffix}' if label else f'{stem}{path.suffix}'


def publish_figures(source, destination, label='', names=None):
    destination.mkdir(parents=True, exist_ok=True)
    for path in sorted(source.iterdir()):
        if path.is_file() and path.suffix in EXTENSIONS:
            shutil.move(str(path), destination / figure_name(path, label, names))


@contextmanager
def figure_workspace(destination, label='', names=None):
    """Reuse plot functions' filenames, then publish with an explicit model label."""
    with TemporaryDirectory(prefix='joint-figures-') as folder:
        source = Path(folder)
        yield source
        publish_figures(source, destination, label, names)


def existing_figure_moves(output):
    """Map only the previous joint figure layout; parameter/data files stay in place."""
    from scripts.descriptive.bayesian_dynamic_decision.race.joint.common import GROUPS
    for group in GROUPS:
        root = output / group
        for variant in ('no_forgetting', 'forgetting'):
            for path in sorted((root / variant / 'figs').rglob('*')):
                if not path.is_file() or path.suffix not in EXTENSIONS:
                    continue
                names = OBSERVABLE_NAMES if path.parent.parent.name == 'observable' else None
                yield path, output / 'figs' / path.parent.name / figure_name(path, variant, names)
            for path in sorted((root / variant / 'summary').rglob('*')):
                if not path.is_file() or path.suffix not in EXTENSIONS:
                    continue
                names = {**TRAINING_NAMES, **CONTRAST_NAMES}
                yield path, output / 'figs/summary' / figure_name(path, f'{group}_{variant}', names)
        for path in sorted((root / 'comparison').rglob('*')):
            if not path.is_file() or path.suffix not in EXTENSIONS:
                continue
            if path.parent.parent.name == 'evidence_by_length':
                yield path, output / 'figs' / path.parent.name / figure_name(path, 'comparison', LENGTH_NAMES)
            else:
                yield path, output / 'figs/summary' / figure_name(path, group, SUMMARY_NAMES)


def organize_existing(output):
    moves = list(existing_figure_moves(output))
    targets = [target for _, target in moves]
    if len(targets) != len(set(targets)) or any(path.exists() for path in targets):
        raise ValueError('Figure destinations overlap; resolve before moving any files.')
    manifest = []
    for source, target in moves:
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        target.parent.mkdir(parents=True, exist_ok=True)
        source.rename(target)
        assert hashlib.sha256(target.read_bytes()).hexdigest() == digest
        manifest.append(dict(source=str(source.relative_to(output)),
                             target=str(target.relative_to(output)), sha256=digest))
    # Remove only empty ancestors of moved figures, never data or training folders.
    parents = {parent for source, _ in moves for parent in source.parents if output in parent.parents}
    for parent in sorted(parents, key=lambda p: len(p.parts), reverse=True):
        if parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()
    if manifest:
        (output / 'batch').mkdir(exist_ok=True)
        (output / 'batch/figure_relocation.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return len(manifest)


def main():
    from scripts.descriptive.bayesian_dynamic_decision.race.joint.common import OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(json.dumps(dict(moved=organize_existing(args.output), figures=str(args.output / 'figs'))))


if __name__ == '__main__':
    main()
