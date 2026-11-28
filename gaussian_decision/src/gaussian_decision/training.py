"""Equal-condition training, validation-only selection, atomic epoch checkpoints."""

import math
import random
import time
from pathlib import Path
import numpy as np
import torch
from . import checkpoint
from .data import prepare, atomic_json
from .loss import objective
from .metrics import evaluate
from .model import GaussianDecision


class Sampler:
    def __init__(self, count, seed):
        self.count = count
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(count)
        self.position = 0

    def take(self, count):
        pieces = []
        while count:
            size = min(count, self.count-self.position)
            pieces.append(self.order[self.position:self.position+size])
            self.position += size
            count -= size
            if self.position == self.count:
                self.order = self.rng.permutation(self.count)
                self.position = 0
        return np.concatenate(pieces)

    def state(self):
        return dict(order=self.order, position=self.position, rng=self.rng.bit_generator.state)

    def restore(self, state):
        self.order, self.position = state['order'], state['position']
        self.rng.bit_generator.state = state['rng']


def fit(config, folder, split_root, device='cpu', resume=False, limit=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/'last.pt').exists() and not resume:
        raise ValueError(f'Existing run; use --resume: {folder}')
    if not resume:
        random.seed(config['seed'])
        np.random.seed(config['seed'])
        torch.manual_seed(config['seed'])
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config['seed'])
    prepared = prepare(config, split_root, device, limit=limit)
    model = GaussianDecision(config['variant'], len(prepared), config['integration_points']).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    samplers = [Sampler(len(p['train']['batch']), config['seed']+c) for c, p in enumerate(prepared)]
    means = [float(p['train']['batch'].lengths.double().mean()) for p in prepared]
    updates = math.ceil(max(len(p['train']['batch']) for p in prepared)/config['batch_size'])
    history, start, best_score, best_epoch = [], 0, float('inf'), 0
    source = checkpoint.source_hashes()
    if resume:
        model, record = checkpoint.load(folder/'last.pt', device)
        for key, value in record['config'].items():
            if key != 'epochs' and config[key] != value:
                raise ValueError(f'Resume config mismatch: {key}')
        if record['source_hashes'] != source:
            raise ValueError('Source changed since checkpoint; explicit new run required.')
        optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
        optimizer.load_state_dict(record['optimizer'])
        history, start = record['history'], record['epoch']
        best_score, best_epoch = record['best_score'], record['best_epoch']
        for sampler, state in zip(samplers, record['samplers']):
            sampler.restore(state)
        checkpoint.restore_rng(record['rng'])
    atomic_json(folder/'config.json', config)
    atomic_json(folder/'data_summary.json', {p['name']: dict(train=len(p['train']['batch']),
        validation=len(p['validation']['batch']), train_mean_length=means[c],
        source_sha256=p['manifest']['source_sha256']) for c, p in enumerate(prepared)})
    atomic_json(folder/'status.json', dict(stage='training', epoch=start, target=config['epochs']))
    for epoch in range(start+1, config['epochs']+1):
        begin = time.perf_counter()
        model.train()
        training_loss = 0.
        for _ in range(updates):
            optimizer.zero_grad(set_to_none=True)
            current = 0.
            for c, p in enumerate(prepared):
                batch = p['train']['batch'].select(samplers[c].take(config['batch_size']))
                prediction = model(batch.values, batch.fixations, batch.lengths, c)
                loss = objective(prediction, batch.fixations, batch.lengths, batch.choices, means[c])/len(prepared)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Nonfinite loss at epoch {epoch}, condition {c}')
                loss.backward()
                current += float(loss.detach())
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip'], error_if_nonfinite=True)
            optimizer.step()
            model.project()
            training_loss += current
        row = dict(epoch=epoch, train_loss=training_loss/updates,
                   train_seconds=time.perf_counter()-begin)
        improved = False
        if epoch == 1 or epoch % config['validation_interval'] == 0 or epoch == config['epochs']:
            validation = evaluate(model, prepared)
            row['validation'] = validation
            row['parameters'] = model.parameter_summary()
            if validation['mean']['selection_score'] < best_score:
                best_score, best_epoch, improved = validation['mean']['selection_score'], epoch, True
            print(dict(epoch=epoch, seconds=round(row['train_seconds'], 2),
                       best_epoch=best_epoch, **validation['mean']), flush=True)
        row['total_seconds'] = time.perf_counter()-begin
        history.append(row)
        record = dict(config=config, source_hashes=source, epoch=epoch, best_epoch=best_epoch,
            best_score=best_score, state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
            rng=checkpoint.rng_state(), samplers=[s.state() for s in samplers], history=history)
        checkpoint.save(folder/'last.pt', record)
        if improved:
            checkpoint.save(folder/'best.pt', record)
        atomic_json(folder/'history.json', history)
        atomic_json(folder/'status.json', dict(stage='training' if epoch < config['epochs'] else 'fit_complete',
            epoch=epoch, target=config['epochs'], best_epoch=best_epoch, best_score=best_score,
            epoch_seconds=row['total_seconds']))
        if (folder/'STOP_AFTER_EPOCH').exists():
            atomic_json(folder/'status.json', dict(stage='paused', epoch=epoch, best_epoch=best_epoch,
                                                  best_score=best_score))
            break
    return folder/'best.pt'
