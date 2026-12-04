from __future__ import annotations

from pathlib import Path
from torch import nn
from torch.nn import functional as F
import hashlib
import math
import numpy as np
import scipy.sparse as sp
import torch
from data import (
    CSRWriter,
    CacheDirectory,
    finite_nonnegative,
    gather_pairs,
    iter_records,
    matrix_files,
    packed_rows,
    read_csr,
    read_json,
    row_slices,
    save_arrays,
    signature,
    weighted_bags,
    write_csr,
    write_json,
)

VERSION = 3
MATRICES = ('binary', 'weights', 'user_counts', 'user_weight_sums')
FILES = [name for matrix in MATRICES for name in matrix_files(matrix)]
FILES += ['statistics.npz', 'feature_names.json']


def read_item_features(path, data):
    lists = [None] * data.n_items
    vocabulary = set()
    for _, row in iter_records(path):
        iid = str(row.get('item_id', ''))
        if iid not in data.imap:
            continue
        idx = data.imap[iid]
        if lists[idx] is not None:
            raise ValueError(f'Duplicate item metadata: {iid}')
        features = row.get('semantic_features')
        if not isinstance(features, list) or any(not isinstance(f, str) for f in features):
            raise ValueError(f'{iid}: semantic_features must be a list of strings')
        features = sorted({f.strip() for f in features if f.strip()})
        lists[idx] = features
        vocabulary.update(features)
    if any(features is None for features in lists):
        raise ValueError('Missing item metadata')
    return lists, sorted(vocabulary)


def shared_incidence(lists, names):
    fmap = {f: k for k, f in enumerate(names)}
    ptr = np.r_[0, np.cumsum([len(fs) for fs in lists])]
    ids = np.fromiter(
        (fmap[f] for fs in lists for f in fs),
        np.int64,
        count=int(ptr[-1]),
    )
    matrix = sp.csr_matrix(
        (np.ones(len(ids), np.float32), ids, ptr),
        shape=(len(lists), len(names)),
    )
    df = np.asarray(matrix.sum(axis=0)).ravel()
    keep = np.flatnonzero(df >= 2)
    if len(keep) == 0:
        raise ValueError('No shared feature (df>=2); check semantic_features metadata')
    return matrix[:, keep].tocsr(), df[keep], [names[k] for k in keep]


def feature_weights(binary, df, item_degree):
    support = np.asarray(binary.T @ item_degree.astype(np.float64)).ravel()
    importance = np.log1p(support) * np.log1p(binary.shape[0] / df)
    weighted = binary.multiply(importance.astype(np.float32)).tocsr()
    row_sums = np.asarray(weighted.sum(axis=1)).ravel()
    weighted = sp.diags(1 / np.maximum(row_sums, 1e-20)) @ weighted
    return weighted.astype(np.float32).tocsr(), support, importance


def write_history_statistics(cache, train, binary, weights, block_users):
    shape = (train.shape[0], binary.shape[1])
    with CSRWriter(cache / 'user_counts', shape) as counts, \
            CSRWriter(cache / 'user_weight_sums', shape) as sums:
        for block in row_slices(train.shape[0], block_users):
            history = train[block]
            counts.append((history @ binary).astype(np.float32).tocsr())
            sums.append((history @ weights).astype(np.float32).tocsr())


class FeatureStore:
    def __init__(self, data, items_file, cache_root, block_users):
        self.data = data
        self.items_file = Path(items_file)
        paths = [self.items_file, data.directory / 'train.jsonl',
                 data.directory / 'user2id.json', data.directory / 'item2id.json']
        fingerprint = signature(paths) + f':sfdcrec-shared-v{VERSION}'
        self.fingerprint = hashlib.sha256(fingerprint.encode()).hexdigest()
        self.cache = CacheDirectory(cache_root, 'shared', self.fingerprint, VERSION, FILES)
        if not self.cache.ready():
            self.build(block_users)
        self.load()
        self.validate()

    def build(self, block_users):
        lists, names = read_item_features(self.items_file, self.data)
        binary, df, names = shared_incidence(lists, names)
        weights, support, importance = feature_weights(binary, df, self.data.item_degree)
        write_csr(self.cache.path / 'binary', binary)
        write_csr(self.cache.path / 'weights', weights)
        write_history_statistics(self.cache.path, self.data.train, binary, weights, block_users)
        save_arrays(self.cache.path / 'statistics.npz', df=df, support=support, importance=importance)
        write_json(self.cache.path / 'feature_names.json', names)
        self.cache.commit()

    def load(self):
        cache = self.cache.path
        self.names = read_json(cache / 'feature_names.json')
        self.binary = read_csr(cache / 'binary')
        self.weights = read_csr(cache / 'weights')
        self.counts = read_csr(cache / 'user_counts')
        self.sums = read_csr(cache / 'user_weight_sums')
        with np.load(cache / 'statistics.npz', allow_pickle=False) as arrays:
            self.df = arrays['df']
            self.support = arrays['support']
            self.importance = arrays['importance']
        for matrix in (self.binary, self.weights, self.counts, self.sums):
            matrix.sort_indices()

    def validate(self):
        n_features = len(self.names)
        item_shape = (self.data.n_items, n_features)
        user_shape = (self.data.n_users, n_features)
        for matrix, shape in ((self.binary, item_shape), (self.weights, item_shape),
                              (self.counts, user_shape), (self.sums, user_shape)):
            if matrix.shape != shape:
                raise ValueError('Invalid cached feature matrix shape')
            if not finite_nonnegative(matrix.data):
                raise ValueError('Invalid cached feature statistics')
        if not n_features or len(set(self.names)) != n_features:
            raise ValueError('Invalid shared vocabulary')
        for values in (self.df, self.support, self.importance):
            if values.shape != (n_features,) or not np.isfinite(values).all():
                raise ValueError('Invalid cached feature vector')
        if (self.df < 2).any() or (self.df > self.data.n_items).any():
            raise ValueError('Invalid shared feature coverage')
        active = np.diff(self.binary.indptr) > 0
        sums = np.asarray(self.weights.sum(axis=1)).ravel()
        if not np.allclose(sums[active], 1.0, atol=1e-5) or np.any(sums[~active]):
            raise ValueError('Invalid item feature normalization')


class RelatedSampler:
    def __init__(self, data, binary, counts, df):
        self.data = data
        self.binary = binary
        self.counts = counts
        self.feature_items = binary.T.tocsr()
        degree_weights = df[counts.indices].astype(np.float64)
        self.proposal_cdf = np.cumsum(degree_weights)
        boundaries = np.r_[0., self.proposal_cdf]
        self.proposal_start = boundaries[counts.indptr[:-1]]
        self.proposal_total = boundaries[counts.indptr[1:]] - self.proposal_start
        available = (df[counts.indices] > counts.data).astype(np.float32)
        support = sp.csr_matrix((available, counts.indices, counts.indptr), shape=counts.shape)
        self.has_related = np.asarray(support.sum(axis=1)).ravel() > 0
        self._related_cache = {}

    def shared_count(self, users, items, block_size=65536):
        users = np.asarray(users, np.int64).ravel()
        items = np.asarray(items, np.int64).ravel()
        if len(users) != len(items):
            raise ValueError('Candidate and user counts differ')
        out = np.zeros(len(items), np.int32)
        for block in row_slices(len(items), block_size):
            ii, uu = items[block], users[block]
            fs, ptr, _ = packed_rows(self.binary, ii)
            if not len(fs):
                continue
            pair = np.repeat(np.arange(len(ii)), np.diff(ptr))
            found = gather_pairs(self.counts, uu[pair], fs) > 0
            out[block] = np.bincount(pair, weights=found, minlength=len(ii)).astype(np.int32)
        return out

    def is_unseen(self, users, items):
        return gather_pairs(self.data.train, users, items) == 0

    def related_pool(self, user):
        user = int(user)
        if user not in self._related_cache:
            start = self.counts.indptr[user]
            stop = self.counts.indptr[user + 1]
            features = self.counts.indices[start:stop]
            ids, _, _ = packed_rows(self.feature_items, features)
            union = np.unique(ids)
            pool = np.setdiff1d(union, self.data.pos_lists[user], assume_unique=True)
            if len(self._related_cache) > 256:
                self._related_cache.clear()
            self._related_cache[user] = pool
        return self._related_cache[user]

    def uniform_proposal(self, users, rng):
        proposal = rng.integers(0, self.data.n_items, len(users))
        valid = self.is_unseen(users, proposal) & (self.shared_count(users, proposal) > 0)
        return proposal, valid

    def feature_proposal(self, users, rng):
        x = self.proposal_start[users] + rng.random(len(users)) * self.proposal_total[users]
        where = np.searchsorted(self.proposal_cdf, x, side='right')
        where = np.minimum(where, self.counts.indptr[users + 1] - 1)
        fs = self.counts.indices[where]
        begins = self.feature_items.indptr[fs]
        lengths = self.feature_items.indptr[fs + 1] - self.feature_items.indptr[fs]
        pp = begins + (rng.random(len(fs)) * lengths).astype(np.int64)
        proposal = self.feature_items.indices[pp]
        overlap = self.shared_count(users, proposal)
        unseen = self.is_unseen(users, proposal)
        # Correct the proposal probability for items with multiple shared features.
        accepted = unseen & (overlap > 0) & (rng.random(len(fs)) < 1 / np.maximum(overlap, 1))
        return proposal, accepted

    def sample(self, users, count, rng):
        users = np.asarray(users, np.int64)
        out = self.data.negative(users, count, rng)
        related_count = count // 2
        if not related_count:
            return out
        start = count - related_count
        rows = np.repeat(np.arange(len(users)), related_count)
        uu = users[rows]
        values = out[:, start:].ravel().copy()
        eligible = self.has_related[uu]
        accepted = (self.shared_count(uu, values) > 0) | ~eligible
        for _ in range(3):
            remaining = np.flatnonzero(~accepted)
            if not len(remaining):
                break
            proposal, ok = self.uniform_proposal(uu[remaining], rng)
            values[remaining[ok]] = proposal[ok]
            accepted[remaining[ok]] = True
        for _ in range(24):
            remaining = np.flatnonzero(~accepted)
            if not len(remaining):
                break
            proposal, ok = self.feature_proposal(uu[remaining], rng)
            values[remaining[ok]] = proposal[ok]
            accepted[remaining[ok]] = True
        remaining = np.flatnonzero(~accepted)
        for u in np.unique(uu[remaining]):
            slots = remaining[uu[remaining] == u]
            available = self.related_pool(u)
            if not len(available):
                raise RuntimeError('Related candidate pool is empty')
            values[slots] = rng.choice(available, len(slots), replace=True)
        out[:, start:] = values.reshape(len(users), related_count)
        return out


class CandidateRisk:
    def __init__(self, data, binary, weights, counts, df):
        self.degree = data.user_degree
        self.binary = binary
        self.weights = weights
        self.counts = counts
        self.p0 = df.astype(np.float64) / data.n_items

    def enrichment(self, users, targets, feature_ids):
        present = gather_pairs(self.counts, users, feature_ids).astype(np.float64)
        excluded = gather_pairs(self.binary, targets, feature_ids)
        degree = self.degree[users] - 1
        frequency = np.maximum(present - excluded, 0) / np.maximum(degree, 1)
        risk = np.maximum(frequency - self.p0[feature_ids], 0) / (frequency + 1e-8)
        risk[degree <= 0] = 0
        return risk

    def block_risk(self, users, candidates, targets):
        n = candidates.shape[1]
        ids, offsets, weights = packed_rows(self.weights, candidates.ravel())
        if not len(ids):
            return np.zeros(candidates.shape, np.float32)
        pair = np.repeat(np.arange(candidates.size), np.diff(offsets))
        ur = np.repeat(users, n)[pair]
        tr = np.repeat(targets, n)[pair]
        feature_risk = self.enrichment(ur, tr, ids)
        result = np.bincount(pair, weights=weights * feature_risk, minlength=candidates.size)
        return result.reshape(candidates.shape)

    def __call__(self, users, candidates, targets, block_size=128):
        users = np.asarray(users, np.int64)
        candidates = np.asarray(candidates, np.int64)
        targets = np.asarray(targets, np.int64)
        if candidates.ndim != 2 or len(users) != len(targets) or len(users) != len(candidates):
            raise ValueError('Incompatible risk inputs')
        out = np.zeros(candidates.shape, np.float32)
        for block in row_slices(len(users), block_size):
            out[block] = self.block_risk(users[block], candidates[block], targets[block])
        return np.clip(out, 0, 1)


class FeatureData:
    def __init__(self, data, items_file, cache_root, block_users=2048):
        self.data = data
        store = FeatureStore(data, items_file, cache_root, block_users)
        self.fingerprint = store.fingerprint
        self.cache_dir = store.cache.path
        self.names = store.names
        self.n_features = len(self.names)
        self.a = store.binary
        self.w = store.weights
        self.counts = store.counts
        self.user_sum_weights = store.sums
        self.df = store.df
        self.support = store.support
        self.importance = store.importance
        self.sampler = RelatedSampler(data, self.a, self.counts, self.df)
        self.risk_model = CandidateRisk(data, self.a, self.w, self.counts, self.df)

    def item_vectors(self, ids, embedding):
        return weighted_bags(self.w, ids, embedding)

    def user_sums(self, users, embedding):
        return weighted_bags(self.user_sum_weights, users, embedding)

    def risk(self, users, candidates, targets, block_size=128):
        return self.risk_model(users, candidates, targets, block_size)

    def shared_count(self, users, items, block_size=65536):
        return self.sampler.shared_count(users, items, block_size)

    def sample(self, users, count, rng):
        return self.sampler.sample(users, count, rng)


# Graph propagation follows LightGCN (He et al., SIGIR 2020).


class GraphEncoder(nn.Module):
    def __init__(self, adjacency, layers):
        super().__init__()
        self.layers = layers
        self.register_buffer('adjacency', adjacency, persistent=False)

    def forward(self, users, items):
        h = torch.cat((users, items), dim=0)
        propagated = []
        for _ in range(self.layers):
            h = torch.sparse.mm(self.adjacency, h)
            propagated.append(h)
        h = torch.stack(propagated, dim=1).mean(dim=1)
        return h[:len(users)], h[len(users):]


def normalize(x):
    return F.normalize(x, dim=-1, eps=1e-8)


def frequency_gates(user_degree, item_degree):
    nu = np.asarray(user_degree, dtype=np.float64)
    ni = np.asarray(item_degree, dtype=np.float64)
    kappa_u = float(np.median(nu))
    kappa_i = float(np.median(ni))
    beta_u = nu / (nu + kappa_u)
    beta_i = np.sqrt(kappa_i / (ni + kappa_i))
    return kappa_u, kappa_i, beta_u, beta_i


def residual_fusion(collaborative, shared, coefficient, gain):
    collaborative = normalize(collaborative)
    shared = normalize(shared)
    return normalize(collaborative + gain * coefficient * shared)


class SharedRepresentation:
    def __init__(self, data, features):
        self.data = data
        self.features = features

    def items(self, ids, embedding):
        return self.features.item_vectors(ids, embedding)

    def history(self, users, embedding):
        users = np.asarray(users, dtype=np.int64)
        unique, inverse = np.unique(users, return_inverse=True)
        index = torch.as_tensor(inverse, dtype=torch.long, device=embedding.device)
        sums = self.features.user_sums(unique, embedding)[index]
        degree = torch.as_tensor(
            self.data.user_degree[users],
            device=sums.device,
            dtype=sums.dtype,
        )
        return sums, degree

    def users(self, users, embedding, targets=None, target_vectors=None):
        sums, degree = self.history(users, embedding)
        if targets is None:
            return sums / degree.clamp_min(1)[:, None]
        if target_vectors is None:
            target_vectors = self.items(targets, embedding)
        sums = sums - target_vectors
        result = sums / (degree - 1).clamp_min(1)[:, None]
        return result * (degree > 1)[:, None]


def positive_weights(item_degree, power):
    frequency = np.asarray(item_degree, dtype=np.float64)
    if not len(frequency) or np.any(frequency <= 0):
        raise ValueError('Positive training frequencies are required')
    if not 0 <= power <= 1:
        raise ValueError('Frequency balancing exponent must be in [0, 1]')
    scale = frequency ** (-power)
    return scale / (np.sum(frequency * scale) / frequency.sum())


def negative_weights(risk):
    if risk.ndim != 2 or risk.shape[1] == 0:
        raise ValueError('Expected nonempty candidate risks')
    w = 1 / (1 + risk.detach().clamp(0, 1))
    return w / w.mean(dim=-1, keepdim=True)


def contrastive_scores(user, positive, candidates):
    if user.shape != positive.shape or user.ndim != 2:
        raise ValueError('Incompatible positive embeddings')
    if candidates.ndim != 3 or candidates.shape[0] != len(user) or candidates.shape[2] != user.shape[1]:
        raise ValueError('Incompatible candidate embeddings')
    s_pos = (user * positive).sum(dim=-1)
    s_neg = torch.einsum('bd,bnd->bn', user, candidates)
    return s_pos, s_neg


def weighted_interaction_loss(s_pos, s_neg, risk, temperature):
    if temperature <= 0:
        raise ValueError('Temperature must be positive')
    if s_neg.shape != risk.shape:
        raise ValueError('Risk and score shapes differ')
    w = negative_weights(risk)
    logits = (s_neg - s_pos[:, None]) / temperature + w.log()
    return F.softplus(torch.logsumexp(logits, dim=-1))


def contrastive_loss(user, positive, candidates, risk, positive_scale, temperature):
    s_pos, s_neg = contrastive_scores(user, positive, candidates)
    per_interaction = weighted_interaction_loss(s_pos, s_neg, risk, temperature)
    if positive_scale.shape != per_interaction.shape:
        raise ValueError('Positive weight shape differs from batch')
    return (positive_scale.detach() * per_interaction).mean()


class SFDCRec(nn.Module):
    def __init__(self, data, features, cfg, device):
        super().__init__()
        self.data = data
        self.features = features
        self.cfg = cfg
        dim = cfg['dim']
        self.user_embedding = nn.Parameter(torch.empty(data.n_users, dim))
        self.item_embedding = nn.Parameter(torch.empty(data.n_items, dim))
        nn.init.xavier_uniform_(self.user_embedding)
        nn.init.xavier_uniform_(self.item_embedding)
        self.feature_embedding = nn.Embedding(features.n_features, dim)
        nn.init.normal_(self.feature_embedding.weight, std=1 / math.sqrt(dim))
        self.encoder = GraphEncoder(data.graph(device, cfg['graph_layout']), cfg['layers'])
        self.shared = SharedRepresentation(data, features)
        self.register_frequency_coefficients()
        self.to(device)

    def register_frequency_coefficients(self):
        ku, ki, beta_u, beta_i = frequency_gates(self.data.user_degree, self.data.item_degree)
        self.kappa_user = ku
        self.kappa_item = ki
        self.register_buffer('beta_user', torch.tensor(beta_u, dtype=torch.float32), persistent=False)
        self.register_buffer('beta_item', torch.tensor(beta_i, dtype=torch.float32), persistent=False)
        positive_scale = positive_weights(self.data.item_degree, self.cfg['positive_balance_power'])
        self.register_buffer('positive_scale', torch.tensor(positive_scale, dtype=torch.float32), persistent=False)

    def tensor(self, ids):
        return torch.as_tensor(np.asarray(ids), dtype=torch.long, device=self.user_embedding.device)

    def encode(self):
        return self.encoder(self.user_embedding, self.item_embedding)

    def item_shared(self, ids):
        return self.shared.items(ids, self.feature_embedding.weight)

    def user_shared(self, users, targets=None, target_vectors=None):
        return self.shared.users(users, self.feature_embedding.weight, targets, target_vectors)

    def fuse_users(self, raw, ids, shared):
        ids = self.tensor(ids)
        return residual_fusion(raw[ids], shared, self.beta_user[ids, None], self.cfg['feature_gain'])

    def fuse_items(self, raw, ids, shared):
        ids = self.tensor(ids)
        return residual_fusion(raw[ids], shared, self.beta_item[ids, None], self.cfg['feature_gain'])

    def regularizer(self):
        values = (self.user_embedding, self.item_embedding, self.feature_embedding.weight)
        return sum(v.square().sum() for v in values) / sum(v.shape[0] for v in values)

    def training_embeddings(self, users, positives, candidates):
        raw_u, raw_i = self.encode()
        ids, inv = np.unique(np.r_[positives, candidates.ravel()], return_inverse=True)
        z = self.item_shared(ids)
        v = self.fuse_items(raw_i, ids, z)
        inv = self.tensor(inv)
        batch_size = len(users)
        target_positions = inv[:batch_size]
        user_z = self.user_shared(users, positives, z[target_positions])
        user = self.fuse_users(raw_u, users, user_z)
        positive = v[target_positions]
        negatives = v[inv[batch_size:]].reshape(batch_size, candidates.shape[1], -1)
        return user, positive, negatives

    def forward(self, users, positives, candidates, risks):
        users = np.asarray(users, dtype=np.int64)
        positives = np.asarray(positives, dtype=np.int64)
        candidates = np.asarray(candidates, dtype=np.int64)
        if users.ndim != 1 or positives.shape != users.shape:
            raise ValueError('Invalid positive interaction batch')
        if candidates.ndim != 2 or candidates.shape[0] != len(users):
            raise ValueError('Invalid candidate batch')
        if np.shape(risks) != candidates.shape:
            raise ValueError('Candidate risks do not match candidates')
        user, positive, negatives = self.training_embeddings(users, positives, candidates)
        scale = self.positive_scale[self.tensor(positives)]
        risks = torch.as_tensor(risks, device=user.device)
        loss = contrastive_loss(user, positive, negatives, risks, scale, self.cfg['temperature'])
        return loss + self.cfg['reg_l2'] * self.regularizer()

    @torch.no_grad()
    def item_blocks(self, raw):
        for block in row_slices(self.data.n_items, self.cfg['feature_item_batch']):
            ids = np.arange(block.start, block.stop)
            shared = self.item_shared(ids)
            yield block.start, self.fuse_items(raw, ids, shared)

    @torch.no_grad()
    def user_blocks(self, raw):
        for block in row_slices(self.data.n_users, self.cfg['feature_item_batch']):
            ids = np.arange(block.start, block.stop)
            shared = self.user_shared(ids)
            yield block.start, self.fuse_users(raw, ids, shared)

    @torch.no_grad()
    def embeddings(self):
        raw_u, raw_i = self.encode()
        user = torch.empty_like(raw_u)
        item = torch.empty_like(raw_i)
        for start, vectors in self.item_blocks(raw_i):
            item[start:start + len(vectors)] = vectors
        for start, vectors in self.user_blocks(raw_u):
            user[start:start + len(vectors)] = vectors
        return user, item
