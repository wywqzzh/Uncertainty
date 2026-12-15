"""Assemble model and fit provenance from frozen trial IDs."""

from uncertainty.config import settings
from uncertainty.data.datasets import baseline_record, restrict_partition
from uncertainty.models.factory import path_confidence_schema


def initial_record(group, forgetting=True, *, partition):
    if partition not in ('mask', 'no_mask'):
        raise ValueError('Expected mask or no_mask partition.')
    record = baseline_record(group, forgetting)
    config = record['config']
    restrict_partition(record, partition)
    config['model'].update(
        kind='path_confidence',
        path_confidence=dict(mechanism='posterior_confirmation', include_confidence=False),
    )
    config['training']['gamma_lambda'] = settings('training/confirmation')['gamma_lambda']
    record.update(
        schema_version=path_confidence_schema(config),
        partition=partition,
        variant='posterior_two_confirmation',
        reference_train_subsample=False,
        experiment_label='Posterior choice; bias + policy-node + max-path certainty STOP',
    )
    from uncertainty.experiments.artifacts import source_hashes

    record["source_sha256"] = source_hashes()
    return record
