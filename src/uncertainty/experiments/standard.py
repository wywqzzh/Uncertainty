"""Assemble model and fit provenance from frozen trial IDs."""

from uncertainty.config import settings
from uncertainty.data.datasets import baseline_record, restrict_partition
from uncertainty.models.factory import choice_observation_schema

from .registry import VARIANTS

LABELS = ('Path mean-entropy', 'Six depth weights', 'Node weights')


def initial_record(group, forgetting=True, *, partition, variant):
    if partition not in ('mask', 'no_mask') or variant not in VARIANTS or not forgetting:
        raise ValueError(
            'Expected a retained choice variant and a valid condition partition, with forgetting.'
        )
    # Read original full TRAIN indices, including all No mask TRAIN trials.
    record = baseline_record(group, forgetting)
    config = record['config']
    restrict_partition(record, partition)
    config['model']['observation_mode'] = 'standard'
    if variant == 'path_entropy':
        config['model'].update(
            kind='path_entropy_choice',
            path_entropy_choice=dict(entropy_weight=1.0 / 7.5, choice_temperature=1.0 / 7.5),
        )
    else:
        count = 3 if variant == 'depth_weights' else 14
        config['model'].update(
            kind='node_path_choice',
            node_path_choice=dict(
                weight_scope='depth' if count == 3 else 'node',
                value_weights=[2.5] * count,
                entropy_weights=[1.0] * count,
            ),
        )
    options = config['model'][config['model']['kind']]
    options.update(normalize_values=True, stop_confirmation=settings('models/confirmation'))
    config['training'].update(
        gamma_lambda=settings('training/confirmation')['gamma_lambda'],
        objective='fixation_ce_normalized + stopping_time_nll + choice_ce',
        selection='equal-condition fixation_nll_per_event + stopping_time_nll_per_trial + choice_nll_per_trial',
    )
    record.update(
        schema_version=choice_observation_schema(config),
        variant=variant,
        partition=partition,
        normalize_values=True,
        stop_enabled=True,
        stop_terms=['policy_node', 'path_max'],
        experiment_label=LABELS[VARIANTS.index(variant)],
        reference_train_subsample=False,
    )
    from uncertainty.experiments.artifacts import source_hashes

    record["source_sha256"] = source_hashes()
    return record
