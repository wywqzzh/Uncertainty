"""Collect archived validation scores without loading any held-out prediction files."""

from uncertainty.data.datasets import DATASETS
from uncertainty.evaluation.metrics import condition_scores, macro_average
from uncertainty.evaluation.prediction import stored_scores
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.records import load_job


def comparison(numbers):
    for number in numbers:
        rows = {}
        for job in jobs(number):
            if job.spec['family'] == "baseline" and job.group not in DATASETS:
                continue
            _, record = load_job(job)
            for name, row in stored_scores(job, record).items():
                if name in rows:
                    raise ValueError(f"Duplicate dataset {name}")
                rows[name] = condition_scores(row)
        yield dict(model_id=number, **macro_average(rows))
