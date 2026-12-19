"""Recompute validation scores from saved weights and observed fixation histories."""

import json

if not __package__:
    import _bootstrap  # noqa: F401

from scripts._replay import arguments
from uncertainty.evaluation.metrics import condition_scores
from uncertainty.evaluation.prediction import replay_scores
from uncertainty.experiments.records import load_job


def main():
    args, tasks = arguments(__doc__)
    for job in tasks:
        model, record = load_job(job, args.device, args.input)
        rows = replay_scores(job, model, record, args.device, args.limit)
        for dataset, row in rows.items():
            print(
                json.dumps(
                    dict(model_id=job.number, dataset=dataset, limit=args.limit, **condition_scores(row))
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
