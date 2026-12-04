from __future__ import annotations

from pathlib import Path
import argparse
import csv
import math
import numpy as np
import torch
from data import (
    atomic_path,
    file_digest,
    json_line,
    read_id_list,
    read_json,
    row_slices,
    write_json,
)
from train import (
    ModelRuntime,
    configure_runtime,
    read_checkpoint,
    resolve_checkpoint,
    resolve_device,
    restore_model,
)

def id_tensor(indices, device):
    return torch.as_tensor(indices, dtype=torch.long, device=device)


def validate_embeddings(users, items):
    if users.ndim != 2 or items.ndim != 2:
        raise ValueError('Expected two-dimensional embedding matrices')
    if users.shape[1] != items.shape[1]:
        raise ValueError('User and item embedding dimensions differ')
    if not len(users) or not len(items):
        raise ValueError('Empty embedding matrix')
    if users.dtype != items.dtype:
        raise ValueError('Embedding dtypes differ')


class CandidateCatalog:
    def __init__(self, count, candidates=None):
        self.count = count
        self.ids = None if candidates is None else np.asarray(candidates, dtype=np.int64)
        if self.ids is not None:
            if self.ids.ndim != 1 or not len(self.ids):
                raise ValueError('Empty candidate set')
            if self.ids.min() < 0 or self.ids.max() >= count:
                raise ValueError('Candidate index outside catalog')
            if len(np.unique(self.ids)) != len(self.ids):
                raise ValueError('Duplicate candidate index')

    def __len__(self):
        return self.count if self.ids is None else len(self.ids)

    def indices(self, block):
        if self.ids is None:
            return np.arange(block.start, block.stop, dtype=np.int64)
        return self.ids[block]

    def observed(self, seen, users):
        matrix = seen[users]
        if self.ids is not None:
            matrix = matrix[:, self.ids]
        blocked = matrix.tocoo()
        return np.asarray(blocked.row), np.asarray(blocked.col)


class TopKBuffer:
    def __init__(self, batch_size, k, device, dtype):
        self.k = k
        self.scores = torch.full((batch_size, k), -torch.inf, device=device, dtype=dtype)
        self.items = torch.full((batch_size, k), -1, device=device, dtype=torch.long)

    def merge(self, scores, indices):
        values, positions = torch.topk(scores, min(self.k, scores.shape[1]), dim=1)
        ids = indices[positions]
        merged_scores = torch.cat((self.scores, values), dim=1)
        merged_items = torch.cat((self.items, ids), dim=1)
        self.scores, picks = torch.topk(merged_scores, self.k, dim=1)
        self.items = torch.gather(merged_items, 1, picks)

    def result(self):
        valid = torch.isfinite(self.scores)
        items = self.items.masked_fill(~valid, -1)
        return items.cpu().numpy(), self.scores.cpu().numpy()


class CatalogRanker:
    def __init__(self, user_embeddings, item_embeddings, seen, topk,
                 user_batch=256, item_batch=16384, candidates=None, device=None):
        validate_embeddings(user_embeddings, item_embeddings)
        if seen.shape != (len(user_embeddings), len(item_embeddings)):
            raise ValueError('History shape does not match embeddings')
        if min(topk, user_batch, item_batch) < 1:
            raise ValueError('Ranking sizes must be positive')
        self.users = user_embeddings
        self.items = item_embeddings
        self.seen = seen.tocsr()
        self.catalog = CandidateCatalog(len(item_embeddings), candidates)
        self.topk = min(topk, len(self.catalog))
        self.user_batch = user_batch
        self.item_batch = item_batch
        self.device = torch.device(device) if device is not None else self.users.device

    def item_block(self, block):
        indices = self.catalog.indices(block)
        if self.catalog.ids is None:
            embeddings = self.items[block]
        else:
            embeddings = self.items[id_tensor(indices, self.items.device)]
        return id_tensor(indices, self.device), embeddings.to(self.device)

    def score_block(self, query, embeddings, block, rows, cols):
        scores = query @ embeddings.T
        mask = (cols >= block.start) & (cols < block.stop)
        if mask.any():
            rr = id_tensor(rows[mask], self.device)
            cc = id_tensor(cols[mask] - block.start, self.device)
            scores[rr, cc] = -torch.inf
        return scores

    @torch.no_grad()
    def rank(self, users):
        users = np.asarray(users, dtype=np.int64)
        if users.ndim != 1 or not len(users):
            raise ValueError('Empty user selection')
        if users.min() < 0 or users.max() >= len(self.users):
            raise ValueError('User index outside catalog')
        for block in row_slices(len(users), self.user_batch):
            uid = users[block]
            query = self.users[id_tensor(uid, self.users.device)].to(self.device)
            rows, cols = self.catalog.observed(self.seen, uid)
            buffer = TopKBuffer(len(uid), self.topk, self.device, query.dtype)
            for item_block in row_slices(len(self.catalog), self.item_batch):
                indices, embeddings = self.item_block(item_block)
                scores = self.score_block(query, embeddings, item_block, rows, cols)
                buffer.merge(scores, indices)
            ids, scores = buffer.result()
            yield uid, ids, scores


def ranked_batches(user_embeddings, item_embeddings, users, seen, topk, user_batch, item_batch):
    ranker = CatalogRanker(user_embeddings, item_embeddings, seen, topk, user_batch, item_batch)
    yield from ranker.rank(users)


def recommendation_records(catalog, batches):
    for users, items, scores in batches:
        for row, user in enumerate(users):
            recommendations = []
            for i, score in zip(items[row], scores[row]):
                if i < 0 or not math.isfinite(float(score)):
                    continue
                recommendations.append({
                    'item_id': catalog.items.names[int(i)],
                    'score': float(score),
                })
            yield {
                'user_id': catalog.decode_user(user),
                'recommendations': recommendations,
            }


def write_jsonl(path, records):
    n_users = 0
    n_recommendations = 0
    with atomic_path(path) as temp:
        with temp.open('wb', buffering=1024 * 1024) as stream:
            for record in records:
                stream.write(json_line(record))
                n_users += 1
                n_recommendations += len(record['recommendations'])
    return n_users, n_recommendations


def write_tsv(path, records):
    n_users = 0
    n_recommendations = 0
    with atomic_path(path) as temp:
        with temp.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream, delimiter='\t')
            writer.writerow(('user_id', 'item_id', 'rank', 'score'))
            for record in records:
                for rank, recommendation in enumerate(record['recommendations'], 1):
                    writer.writerow((record['user_id'], recommendation['item_id'], rank, recommendation['score']))
                    n_recommendations += 1
                n_users += 1
    return n_users, n_recommendations


def export_recommendations(path, catalog, batches):
    path = Path(path)
    records = recommendation_records(catalog, batches)
    if path.suffix.lower() == '.jsonl':
        return write_jsonl(path, records)
    if path.suffix.lower() == '.tsv':
        return write_tsv(path, records)
    raise ValueError('Output must be a JSONL or TSV file')


class EmbeddingStore:
    def __init__(self, directory, runtime, checkpoint_id):
        self.directory = Path(directory)
        self.runtime = runtime
        self.checkpoint_id = checkpoint_id
        self.directory.mkdir(parents=True, exist_ok=True)
        self.manifest = self.directory / 'embeddings.json'
        self.user_path = self.directory / 'users.npy'
        self.item_path = self.directory / 'items.npy'

    def identity(self):
        return {
            'checkpoint': self.checkpoint_id,
            'data': self.runtime.data_identity(),
            'dim': self.runtime.config['dim'],
        }

    def load(self):
        if not self.manifest.is_file():
            return None
        try:
            record = read_json(self.manifest)
            if record != self.identity():
                return None
            users = np.load(self.user_path, mmap_mode='c', allow_pickle=False)
            items = np.load(self.item_path, mmap_mode='c', allow_pickle=False)
            dim = self.runtime.config['dim']
            if users.shape != (self.runtime.data.n_users, dim):
                return None
            if items.shape != (self.runtime.data.n_items, dim):
                return None
            if users.dtype != np.float32 or items.dtype != np.float32:
                return None
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return torch.from_numpy(users), torch.from_numpy(items)

    @staticmethod
    def write_blocks(path, shape, blocks):
        with atomic_path(path) as temporary:
            matrix = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float32, shape=shape)
            offset = 0
            for start, vectors in blocks:
                vectors = vectors.detach().cpu().numpy()
                if start != offset:
                    raise RuntimeError('Non-contiguous embedding blocks')
                if vectors.ndim != 2 or vectors.shape[1] != shape[1]:
                    raise ValueError('Invalid embedding block shape')
                if not np.isfinite(vectors).all():
                    raise FloatingPointError('Non-finite inference embeddings')
                matrix[start:start + len(vectors)] = vectors
                offset += len(vectors)
            if offset != shape[0]:
                raise RuntimeError('Incomplete embedding matrix')
            matrix.flush()
            del matrix

    @torch.no_grad()
    def build(self, model):
        self.manifest.unlink(missing_ok=True)
        raw_u, raw_i = model.encode()
        dim = self.runtime.config['dim']
        self.write_blocks(self.item_path, (len(raw_i), dim), model.item_blocks(raw_i))
        self.write_blocks(self.user_path, (len(raw_u), dim), model.user_blocks(raw_u))
        write_json(self.manifest, self.identity())


def checkpoint_digest(path):
    return file_digest(resolve_checkpoint(path))


class Recommender:
    def __init__(self, runtime, checkpoint, checkpoint_id, embedding_cache=None):
        self.runtime = runtime
        self.checkpoint = checkpoint
        runtime.check_identity(checkpoint['data'])
        self.store = None
        if embedding_cache is not None:
            self.store = EmbeddingStore(embedding_cache, runtime, checkpoint_id)

    @torch.no_grad()
    def embeddings(self):
        if self.store is None:
            model = restore_model(self.runtime, self.checkpoint)
            return model.embeddings()
        embeddings = self.store.load()
        if embeddings is None:
            model = restore_model(self.runtime, self.checkpoint)
            self.store.build(model)
            embeddings = self.store.load()
            if embeddings is None:
                raise RuntimeError('Embedding export failed')
        return embeddings

    def recommend(self, output, topk, scope, user_file=None, item_file=None,
                  user_batch=None, item_batch=None):
        data = self.runtime.data
        config = self.runtime.config
        users = data.catalog.users.select(read_id_list(user_file) if user_file is not None else None)
        candidates = None
        if item_file is not None:
            candidates = data.catalog.items.select(read_id_list(item_file))
        user_embeddings, item_embeddings = self.embeddings()
        ranker = CatalogRanker(
            user_embeddings, item_embeddings, data.seen(scope), topk,
            user_batch or config['rank_user_batch'],
            item_batch or config['rank_item_batch'],
            candidates=candidates, device=self.runtime.device,
        )
        batches = ranker.rank(users)
        return export_recommendations(output, data.catalog, batches)


def arguments():
    parser = argparse.ArgumentParser(description='SFDCRec recommendation')
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', type=Path, default=Path('results/recommendations.jsonl'))
    parser.add_argument('--cache', type=Path, default=Path('cache'))
    parser.add_argument('--embedding-cache', type=Path)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--topk', type=int, default=30)
    parser.add_argument('--seen', choices=('train', 'train-val', 'all'), default='train-val')
    parser.add_argument('--users', type=Path)
    parser.add_argument('--items', type=Path)
    parser.add_argument('--user-batch', type=int)
    parser.add_argument('--item-batch', type=int)
    args = parser.parse_args()
    if args.topk < 1 or any(value is not None and value < 1 for value in (args.user_batch, args.item_batch)):
        parser.error('Ranking sizes must be positive')
    return args


def main():
    args = arguments()
    path = resolve_checkpoint(args.checkpoint)
    checkpoint = read_checkpoint(path)
    config = checkpoint['config']
    device = resolve_device(args.device)
    configure_runtime(config, device)
    runtime = ModelRuntime(args.data, args.cache, config, device)
    digest = checkpoint_digest(path) if args.embedding_cache is not None else None
    recommender = Recommender(runtime, checkpoint, digest, args.embedding_cache)
    users, recommendations = recommender.recommend(
        args.output, args.topk, args.seen, args.users, args.items,
        args.user_batch, args.item_batch,
    )
    print(f'Users: {users:,} | Recommendations: {recommendations:,} | {args.output}')


if __name__ == '__main__':
    main()
