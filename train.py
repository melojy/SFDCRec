from __future__ import annotations

from pathlib import Path
from time import perf_counter
import argparse
import csv
import math
import numpy as np
import random
import torch
from data import SplitData, atomic_path, read_json, write_json
from model import FeatureData, SFDCRec

CONFIG = {
    'seed': 2026,
    'dim': 64,
    'layers': 3,
    'feature_gain': 2.0,
    'temperature': 0.20,
    'positive_balance_power': 0.50,
    'negatives': 64,
    'lr': 1e-3,
    'batch_size': 2048,
    'reg_l2': 1e-5,
    'grad_clip': 5.0,
    'max_epochs': 55,
    'save_every': 3,
    'max_steps_per_epoch': 0,
    'graph_layout': 'csr',
    'feature_item_batch': 8192,
    'feature_stat_user_block': 2048,
    'risk_user_block': 128,
    'rank_user_batch': 256,
    'rank_item_batch': 16384,
    'num_cpu_threads': 8,
}


INTEGER_FIELDS = (
    'dim', 'layers', 'negatives', 'batch_size', 'max_epochs', 'save_every',
    'feature_item_batch', 'feature_stat_user_block', 'risk_user_block',
    'rank_user_batch', 'rank_item_batch', 'num_cpu_threads',
)

TRAINING_FIELDS = (
    'seed', 'dim', 'layers', 'feature_gain', 'temperature',
    'positive_balance_power', 'negatives', 'lr', 'batch_size', 'reg_l2',
    'grad_clip', 'max_steps_per_epoch', 'graph_layout', 'feature_item_batch',
    'feature_stat_user_block', 'risk_user_block',
)


def validate_config(config):
    if set(config) != set(CONFIG):
        missing = set(CONFIG) - set(config)
        unknown = set(config) - set(CONFIG)
        raise ValueError(f'Invalid configuration keys: missing={sorted(missing)}, unknown={sorted(unknown)}')
    for key in INTEGER_FIELDS:
        value = config[key]
        if type(value) is not int or value < 1:
            raise ValueError(f'{key} must be a positive integer')
    for key in ('seed', 'max_steps_per_epoch'):
        value = config[key]
        if type(value) is not int or value < 0:
            raise ValueError(f'{key} must be a nonnegative integer')
    if config['negatives'] < 2 or config['negatives'] % 2:
        raise ValueError('The mixed candidate count must be positive and even')
    if config['batch_size'] < 2:
        raise ValueError('Batch size must be at least two')
    for key in ('temperature', 'lr', 'grad_clip'):
        value = config[key]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'{key} must be finite and positive')
    for key in ('feature_gain', 'reg_l2'):
        value = config[key]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f'{key} must be finite and nonnegative')
    if not 0 <= config['positive_balance_power'] <= 1:
        raise ValueError('Positive balancing exponent must be in [0, 1]')
    if config['graph_layout'] not in ('csr', 'coo'):
        raise ValueError('Invalid sparse graph layout')
    return dict(config)


def full_config(**settings):
    config = CONFIG.copy()
    config.update(settings)
    return validate_config(config)


def check_resume_config(saved, requested):
    for key in TRAINING_FIELDS:
        if saved[key] != requested[key]:
            raise ValueError(f'Checkpoint configuration differs: {key}')


def resolve_device(name):
    if name == 'auto':
        name = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    device = torch.device(name)
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('Use a CPU or CUDA device')
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable')
        index = torch.cuda.current_device() if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise ValueError(f'Invalid CUDA device: {index}')
        device = torch.device('cuda', index)
        torch.cuda.set_device(device)
    return device


def initialize_random(seed):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return np.random.default_rng(seed)


def configure_runtime(config, device):
    torch.set_num_threads(config['num_cpu_threads'])
    if device.type == 'cuda':
        torch.cuda.set_device(device)


class ModelRuntime:
    def __init__(self, directory, cache, config, device):
        self.directory = directory
        self.cache = cache
        self.config = config
        self.device = device
        self.data = SplitData(directory, cache / 'splits')
        self.features = FeatureData(
            self.data,
            directory / 'items.jsonl',
            cache / 'features',
            config['feature_stat_user_block'],
        )

    def model(self):
        return SFDCRec(self.data, self.features, self.config, self.device)

    def data_identity(self):
        return {
            'splits': self.data.fingerprint,
            'features': self.features.fingerprint,
            'users': self.data.n_users,
            'items': self.data.n_items,
            'vocabulary': self.features.n_features,
        }

    def check_identity(self, identity):
        current = self.data_identity()
        for key, value in current.items():
            if identity.get(key) != value:
                raise ValueError(f'Checkpoint and data do not match: {key}')


FORMAT = 1


def random_state(rng):
    np_state = np.random.get_state()
    return {
        'generator': rng.bit_generator.state,
        'python': random.getstate(),
        'numpy': {
            'algorithm': np_state[0],
            'keys': np_state[1].tolist(),
            'position': np_state[2],
            'has_gauss': np_state[3],
            'gauss': np_state[4],
        },
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_random_state(state, rng, device):
    rng.bit_generator.state = state['generator']
    random.setstate(state['python'])
    ns = state['numpy']
    np.random.set_state((
        ns['algorithm'],
        np.asarray(ns['keys'], dtype=np.uint32),
        ns['position'],
        ns['has_gauss'],
        ns['gauss'],
    ))
    torch.set_rng_state(state['torch'].cpu())
    if device.type == 'cuda' and state['cuda']:
        if len(state['cuda']) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])


def resolve_checkpoint(path):
    path = Path(path)
    if path.is_dir():
        pointer = read_json(path / 'latest.json')
        name = pointer['checkpoint']
        if Path(name).name != name:
            raise ValueError('Invalid checkpoint filename')
        path = path / name
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def read_checkpoint(path):
    path = resolve_checkpoint(path)
    obj = torch.load(path, map_location='cpu', weights_only=True)
    required = {'format', 'config', 'data', 'epoch', 'model', 'optimizer', 'random'}
    if not isinstance(obj, dict) or not required <= obj.keys():
        raise ValueError('Invalid SFDCRec checkpoint')
    if obj['format'] != FORMAT:
        raise ValueError('Unsupported checkpoint format')
    validate_config(obj['config'])
    if type(obj['epoch']) is not int or obj['epoch'] < 1:
        raise ValueError('Invalid checkpoint epoch')
    return obj


class CheckpointStore:
    def __init__(self, directory, runtime):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.runtime = runtime

    def save(self, epoch, model, optimizer, rng):
        name = f'epoch_{epoch:03d}.pt'
        path = self.directory / name
        record = {
            'format': FORMAT,
            'config': self.runtime.config,
            'data': self.runtime.data_identity(),
            'epoch': epoch,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'random': random_state(rng),
        }
        with atomic_path(path) as temporary:
            torch.save(record, temporary)
        write_json(self.directory / 'latest.json', {
            'checkpoint': name,
            'epoch': epoch,
        })
        return path

    def resume(self, checkpoint, model, optimizer, rng):
        self.runtime.check_identity(checkpoint['data'])
        check_resume_config(checkpoint['config'], self.runtime.config)
        model.load_state_dict(checkpoint['model'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer'])
        restore_random_state(checkpoint['random'], rng, self.runtime.device)
        return checkpoint['epoch'] + 1


def restore_model(runtime, checkpoint):
    runtime.check_identity(checkpoint['data'])
    model = runtime.model()
    model.load_state_dict(checkpoint['model'], strict=True)
    model.eval()
    return model


class EpochRecord:
    def __init__(self):
        self.total = 0.0
        self.samples = 0
        self.steps = 0
        self.started = perf_counter()

    def update(self, loss, batch_size):
        self.total += loss * batch_size
        self.samples += batch_size
        self.steps += 1

    @property
    def loss(self):
        if not self.samples:
            raise RuntimeError('No training batches')
        return self.total / self.samples

    def values(self, epoch):
        return {
            'epoch': epoch,
            'loss': self.loss,
            'steps': self.steps,
            'interactions': self.samples,
            'seconds': round(perf_counter() - self.started, 3),
        }


class TrainingLog:
    FIELDS = ('epoch', 'loss', 'steps', 'interactions', 'seconds')

    def __init__(self, path, start_epoch):
        self.path = Path(path)
        records = []
        if self.path.exists() and start_epoch > 1:
            with self.path.open(encoding='utf-8', newline='') as stream:
                records = [row for row in csv.DictReader(stream) if int(row['epoch']) < start_epoch]
        with self.path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=self.FIELDS)
            writer.writeheader()
            writer.writerows(records)

    def append(self, record):
        with self.path.open('a', encoding='utf-8', newline='') as stream:
            csv.DictWriter(stream, fieldnames=self.FIELDS).writerow(record)


class Trainer:
    def __init__(self, runtime, output, resume=None):
        self.runtime = runtime
        self.config = runtime.config
        self.data = runtime.data
        self.features = runtime.features
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.rng = initialize_random(self.config['seed'])
        self.model = runtime.model()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config['lr'])
        self.checkpoints = CheckpointStore(self.output / 'checkpoints', runtime)
        self.start_epoch = 1
        if resume is not None:
            self.start_epoch = self.checkpoints.resume(resume, self.model, self.optimizer, self.rng)
        if self.start_epoch > self.config['max_epochs']:
            raise ValueError('Training budget has already been reached')
        self.log = TrainingLog(self.output / 'training.csv', self.start_epoch)
        write_json(self.output / 'config.json', self.config)
        write_json(self.output / 'data.json', runtime.data_identity())

    def step(self, users, positives):
        config = self.config
        candidates = self.features.sample(users, config['negatives'], self.rng)
        risk = self.features.risk(users, candidates, positives, config['risk_user_block'])
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.model(users, positives, candidates, risk)
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite training loss')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), config['grad_clip'])
        if not torch.isfinite(norm):
            raise FloatingPointError('Non-finite gradient')
        self.optimizer.step()
        return float(loss.detach())

    def epoch(self, epoch):
        self.model.train()
        record = EpochRecord()
        batches = self.data.batches(
            self.config['batch_size'],
            self.rng,
            self.config['max_steps_per_epoch'],
        )
        for users, positives in batches:
            loss = self.step(users, positives)
            record.update(loss, len(users))
            if record.steps % 50 == 0:
                print(f'Epoch {epoch} | step {record.steps} | loss {record.loss:.6f}', flush=True)
        values = record.values(epoch)
        self.log.append(values)
        print(f'Epoch {epoch}: loss={values["loss"]:.6f}', flush=True)
        return values

    def should_save(self, epoch):
        return epoch == 1 or epoch % self.config['save_every'] == 0 or epoch == self.config['max_epochs']

    def fit(self):
        path = None
        for epoch in range(self.start_epoch, self.config['max_epochs'] + 1):
            self.epoch(epoch)
            if self.should_save(epoch):
                path = self.checkpoints.save(epoch, self.model, self.optimizer, self.rng)
        return path


def arguments():
    parser = argparse.ArgumentParser(description='SFDCRec training')
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--cache', type=Path, default=Path('cache'))
    parser.add_argument('--device', default='auto')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--max-steps-per-epoch', type=int)
    parser.add_argument('--save-every', type=int)
    parser.add_argument('--cpu-threads', type=int)
    parser.add_argument('--graph-layout', choices=['csr', 'coo'])
    return parser.parse_args()


def training_config(args, checkpoint):
    config = checkpoint['config'].copy() if checkpoint is not None else CONFIG.copy()
    for arg, key in (
        ('epochs', 'max_epochs'),
        ('max_steps_per_epoch', 'max_steps_per_epoch'),
        ('save_every', 'save_every'),
        ('cpu_threads', 'num_cpu_threads'),
        ('graph_layout', 'graph_layout'),
    ):
        value = getattr(args, arg)
        if value is not None:
            config[key] = value
    return full_config(**config)


def main():
    args = arguments()
    checkpoint = read_checkpoint(args.resume) if args.resume is not None else None
    config = training_config(args, checkpoint)
    device = resolve_device(args.device)
    configure_runtime(config, device)
    runtime = ModelRuntime(args.data, args.cache, config, device)
    trainer = Trainer(runtime, args.output, checkpoint)
    path = trainer.fit()
    print(f'Checkpoint: {path}')


if __name__ == '__main__':
    main()
