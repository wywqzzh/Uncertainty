"""Count terminal fixations and their timing relative to event 22, without saving data."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np

import process_dataset as source
from uncertainty.eye_tracking import FixationConfig, extract_fixations


def audit_file(task):
    dataset, path = task
    counts = Counter()
    a = 1 + np.sqrt(3) / 2
    layout = np.array([
        [0, 0], [-1, 0], [1, 0], [-a, .5], [-a, -.5], [a, .5], [a, -.5],
        [-a, 1.5], [-a - 1, .5], [-a - 1, -.5], [-a, -1.5],
        [a, 1.5], [a + 1, .5], [a + 1, -.5], [a, -1.5],
    ])
    with h5py.File(path, 'r') as handle:
        bhv = handle['BHV']
        rate = source._group_scalar(handle, handle['MLConfig'], 'AISampleRate') \
            if 'MLConfig/AISampleRate' in handle else 100.0
        for index in range(bhv['sample'].shape[1]):
            counts['trials'] += 1
            changes = source._dereference(handle, bhv['VariableChanges'][0, index])
            eye = source._hdf_array(handle, bhv['Eye'], index).T
            events = source._hdf_array(handle, bhv['event_marker_time'], index).T
            result = extract_fixations(eye, events, layout * source._group_scalar(handle, changes, 'target_dist'),
                config=FixationConfig(resample_method='none' if rate == 1000 else 'linear',
                    sample_rate_hz=rate, sample_start_ms=1000 / rate,
                    roi_radius=source._group_scalar(handle, changes, 'hold_radius')))
            nodes = result.nodes
            counts['nonempty_extraction'] += int(len(nodes) > 0)
            strict = len(nodes) >= 2 and nodes[-2] == 0 and nodes[-1] in (1, 2)
            counts['tail_0_1_or_2'] += int(strict)
            if len(nodes):
                counts['last_' + str(nodes[-1])] += 1
            valid_nodes = nodes[nodes >= 1]
            counts['nonempty_task_sequence'] += int(len(valid_nodes) > 0)
            counts['task_sequence_ends_1_or_2'] += int(len(valid_nodes) > 0 and valid_nodes[-1] in (1, 2))
            start = events[events[:, 0] == 20, 1]
            markers = events[events[:, 0] == 22, 1]
            if len(start):
                markers = markers[markers > start[0]]
            else:
                markers = np.array([])
            if not len(markers):
                counts['no_22_in_window'] += 1
                continue
            counts['window_with_22'] += 1
            after = result.start_ms >= markers[0]
            # The last sample is one millisecond before the exclusive segment stop.
            overlap = (result.start_ms + result.duration_ms - 1 >= markers[0]) & (nodes >= 1)
            counts['task_fixation_starts_after_22'] += int(np.any(after & (nodes >= 1)))
            counts['task_fixation_overlaps_after_22'] += int(np.any(overlap))
            counts['tail_0_1_or_2_after_22'] += int(strict and after[-1])
            for node in nodes[after & (nodes >= 1)]:
                counts['after22_node_' + str(node)] += 1
    return dataset, path.name, counts


if __name__ == '__main__':
    totals = {}
    tasks = []
    for dataset in ('Xixi_mask_8', 'Xixi_mask_bhv', 'Yaya_mask_bhv'):
        paths, _ = source._source_files(source.PROJECT_ROOT / 'data/raw', source.CONTRAST_DATASETS.get(dataset, dataset))
        tasks.extend((dataset, path) for path in paths)
    with ProcessPoolExecutor(max_workers=8) as pool:
        for future in as_completed([pool.submit(audit_file, task) for task in tasks]):
            dataset, name, counts = future.result()
            totals.setdefault(dataset, Counter()).update(counts)
            print(name, dict(counts), flush=True)
    for dataset, counts in sorted(totals.items()):
        print('TOTAL', dataset, dict(counts), flush=True)
