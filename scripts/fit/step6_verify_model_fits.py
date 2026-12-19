"""Verify formal fits on validation data. Only --write-summary writes a file."""

import csv
from argparse import ArgumentParser

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import _bootstrap  # noqa: F401

import torch

from scripts.fit import step3_fit_history_choice, step4_fit_history_stop, step5_fit_belief_without_stop
from uncertainty.config import FIT_GROUPS
from uncertainty.data.datasets import DATASETS
from uncertainty.evaluation.verification import verify, verify_pair
from uncertainty.experiments.jobs import jobs
from uncertainty.paths import FITS, ensure_writable_destination


def verify_pairs(replay, device):
    hybrids = {(j.monkey, j.group): j for j in jobs(17)}
    rows = []
    for job in jobs(15):
        hybrid = hybrids[job.monkey, job.group]
        rows.extend(verify_pair(job, hybrid, device if replay else "cpu", replay_predictions=replay))
    if sorted(row['dataset'] for row in rows) != sorted(DATASETS):
        raise ValueError('Expected exactly the ten primary validation conditions')
    rows.sort(key=lambda row: (row['monkey'], FIT_GROUPS.index(row['group'])))
    for row in rows:
        print(
            f"{row['dataset']}   n={row['transitions']}   "
            f"Belief-Guided Search={row['belief_search_transition_top1']:.2%}   Hybrid={row['hybrid_transition_top1']:.2%}"
        )
    return rows


def write_summary(rows):
    path = FITS / "validation.csv"
    ensure_writable_destination(path)
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)
    print(path)


def main():
    parser = ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group(required=True)
    select.add_argument("--all", action="store_true", help="Check the 12 paired three-stage fits")
    select.add_argument("--paper", action="store_true", help="Check all 42 fits from steps 1–5")
    select.add_argument("--model-id", nargs="+", type=int, choices=(15, 17), help="Check independently")
    parser.add_argument("--replay", action="store_true", help="Recompute predictions for 15 and 17")
    parser.add_argument("--device", default="cuda", help="Replay device for 15 and 17")
    parser.add_argument("--write-summary", action="store_true", help="Update data/fits/validation.csv")
    args = parser.parse_args()
    if args.write_summary and (args.model_id or not args.replay):
        parser.error("--write-summary requires --all or --paper with --replay")
    torch.set_num_threads(1)
    if args.model_id:
        for number in args.model_id:
            count = sum(verify(job, args.replay, args.device) for job in jobs(number))
            print(f"Model {number} passed, {count} validation trials, replay={args.replay}")
        return
    rows = verify_pairs(args.replay, args.device)
    print(f"Models 15 and 17 passed, {sum(r['validation_trials'] for r in rows)} paired validation trials")
    if args.paper:
        step3_fit_history_choice.run(verify_only=True)
        step4_fit_history_stop.run(verify_only=True)
        step5_fit_belief_without_stop.verify_fits(step5_fit_belief_without_stop.tasks_for("all"))
        print("All 42 paper fits passed")
    if args.write_summary:
        write_summary(rows)


if __name__ == "__main__":
    main()
