"""Trial population, split and ordered input fingerprints."""

import hashlib

import numpy as np


def session_split(frame) -> dict[str, list[str]]:
    sessions = sorted(frame.loc[frame.choice_valid, "session_id"].astype(str).unique())
    train_end = int(np.floor(len(sessions) * 0.70))
    validation_end = int(np.floor(len(sessions) * 0.85))
    return {
        "train": sessions[:train_end],
        "validation": sessions[train_end:validation_end],
        "test": sessions[validation_end:],
    }


def select_trials(frame, dataset: str, yaya_reveal_radius: float | None = None):
    frame = frame.loc[frame.choice_valid].copy()
    if dataset.startswith(("Yaya_mask_bhv-", "Yaya_mask_mvb-")) and yaya_reveal_radius is not None:
        selected = np.isclose(frame.reveal_radius, yaya_reveal_radius, rtol=0, atol=1e-9)
        frame = frame.loc[selected].copy()
        frame.attrs["reveal_radius_filter"] = float(yaya_reveal_radius)
    return frame


def trial_split(frame, seed: int) -> dict[str, list[int]]:
    trial_ids = np.random.default_rng(seed).permutation(frame.trial_uid.to_numpy(dtype=np.int64))
    train_end = int(np.floor(len(trial_ids) * 0.70))
    validation_end = int(np.floor(len(trial_ids) * 0.85))
    return {
        "train": trial_ids[:train_end].tolist(),
        "validation": trial_ids[train_end:validation_end].tolist(),
        "test": trial_ids[validation_end:].tolist(),
    }


def trial_digest(trials):
    """Cover actual input values, not just the sample membership."""
    digest = hashlib.sha256()
    for name in ('trial_ids', 'node_values', 'lengths', 'fixations', 'chosen_paths', 'optimal_paths'):
        a = np.ascontiguousarray(getattr(trials, name))
        digest.update(f"{name}:{a.shape}:{a.dtype.str}".encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def input_hashes(prepared):
    return {
        name: {
            split: trial_digest(entry["trials"])
            for split, entry in item["subsets"].items()
            if split in ("train", "validation")
        }
        for name, item in prepared.items()
    }


def check_inputs(record, prepared):
    expected = record.get("input_sha256")
    if expected is None:
        return  # Historical fits predate input hashes.
    for name, parts in input_hashes(prepared).items():
        for subset, digest in parts.items():
            if digest != expected[name][subset]:
                raise ValueError(f"Input changed for {name} {subset}")
