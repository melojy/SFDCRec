from __future__ import annotations

from array import array
from contextlib import ExitStack, contextmanager
from pathlib import Path
from torch.nn import functional as F
import hashlib
import json
import numpy as np
import os
import scipy.sparse as sp
import tempfile
import torch

try:
    import orjson
except ImportError:
    orjson = None


def read_json(path):
    raw = Path(path).read_bytes()
    return orjson.loads(raw) if orjson else json.loads(raw)


def json_line(obj):
    if orjson:
        return orjson.dumps(obj, option=orjson.OPT_APPEND_NEWLINE)
    return (json.dumps(obj, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8')


def iter_records(path):
    path = Path(path)
    with path.open('rb', buffering=4 * 1024 * 1024) as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = orjson.loads(line) if orjson else json.loads(line)
            except ValueError as exc:
                raise ValueError(f'{path}:{line_number}: invalid JSON') from exc
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_number}: expected an object')
            yield line_number, row


@contextmanager
def atomic_path(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.' + path.stem + '-', suffix=path.suffix, dir=path.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, obj):
    with atomic_path(path) as temp:
        temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def save_array(path, array):
    with atomic_path(path) as temp:
        with temp.open('wb') as stream:
            np.save(stream, array, allow_pickle=False)


def save_arrays(path, **arrays):
    with atomic_path(path) as temp:
        with temp.open('wb') as stream:
            np.savez(stream, **arrays)


def save_sparse(path, matrix):
    with atomic_path(path) as temp:
        sp.save_npz(temp, matrix, compressed=False)


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def signature(paths):
    records = [(Path(p).name, file_digest(p)) for p in paths]
    return hashlib.sha256(json.dumps(records).encode('utf-8')).hexdigest()


class CacheDirectory:
    def __init__(self, root, prefix, fingerprint, version, files):
        self.path = Path(root) / (prefix + '_' + fingerprint[:24])
        self.fingerprint = fingerprint
        self.version = version
        self.files = tuple(files)
        self.path.mkdir(parents=True, exist_ok=True)

    @property
    def marker(self):
        return self.path / 'READY.json'

    def ready(self):
        if not self.marker.is_file():
            return False
        try:
            record = read_json(self.marker)
            if record['version'] != self.version:
                return False
            if record['fingerprint'] != self.fingerprint:
                return False
            for name in self.files:
                path = self.path / name
                if path.stat().st_size != record['sizes'][name]:
                    return False
        except (OSError, ValueError, KeyError, TypeError):
            return False
        return True

    def commit(self):
        sizes = {}
        for name in self.files:
            sizes[name] = (self.path / name).stat().st_size
        write_json(self.marker, {
            'version': self.version,
            'fingerprint': self.fingerprint,
            'sizes': sizes,
        })


def packed_rows(matrix, rows):
    rows = np.asarray(rows, dtype=np.int64).reshape(-1)
    lengths = matrix.indptr[rows + 1] - matrix.indptr[rows]
    lengths = lengths.astype(np.int64, copy=False)
    offsets = np.r_[0, np.cumsum(lengths)].astype(np.int64, copy=False)
    starts = matrix.indptr[rows].astype(np.int64) - offsets[:-1]
    positions = np.arange(int(offsets[-1]), dtype=np.int64)
    positions += np.repeat(starts, lengths)
    return matrix.indices[positions], offsets, matrix.data[positions]


def weighted_bags(matrix, rows, embedding):
    ids, offsets, weights = packed_rows(matrix, rows)
    device = embedding.device
    indices = torch.as_tensor(ids, dtype=torch.long, device=device)
    boundaries = torch.as_tensor(offsets, dtype=torch.long, device=device)
    values = torch.as_tensor(weights, dtype=embedding.dtype, device=device)
    return F.embedding_bag(
        indices,
        embedding,
        boundaries,
        mode='sum',
        per_sample_weights=values,
        include_last_offset=True,
    )


def gather_pairs(matrix, rows, cols):
    if not len(rows):
        return np.empty(0, dtype=matrix.dtype)
    return np.asarray(matrix[rows, cols]).ravel()


def row_slices(length, batch):
    if batch < 1:
        raise ValueError('Batch size must be positive')
    for start in range(0, length, batch):
        yield slice(start, min(start + batch, length))


CSR_FILES = ('indptr.npy', 'indices.npy', 'values.npy', 'matrix.json')
COPY_BLOCK = 1 << 20


def matrix_files(name):
    return [f'{name}/{filename}' for filename in CSR_FILES]


def index_dtype(rows, cols, nnz):
    return np.int32 if max(rows, cols, nnz) <= np.iinfo(np.int32).max else np.int64


def convert_raw(source, target, length, source_dtype, target_dtype):
    source_dtype = np.dtype(source_dtype)
    target_dtype = np.dtype(target_dtype)
    if source.stat().st_size != length * source_dtype.itemsize:
        raise ValueError(f'Invalid sparse component size: {source}')
    with atomic_path(target) as temporary:
        result = np.lib.format.open_memmap(
            temporary,
            mode='w+',
            dtype=target_dtype,
            shape=(length,),
        )
        with source.open('rb') as stream:
            for block in row_slices(length, COPY_BLOCK):
                count = block.stop - block.start
                values = np.fromfile(stream, dtype=source_dtype, count=count)
                if len(values) != count:
                    raise ValueError(f'Incomplete sparse component: {source}')
                result[block] = values
        result.flush()
        del result


def checked_component(directory, name, length, dtype):
    path = directory / name
    values = np.load(path, mmap_mode='c', allow_pickle=False)
    if values.shape != (length,) or values.dtype != np.dtype(dtype):
        raise ValueError(f'Invalid sparse component: {path}')
    return values


def finite_nonnegative(values):
    for block in row_slices(len(values), COPY_BLOCK):
        part = values[block]
        if not np.isfinite(part).all() or np.any(part < 0):
            return False
    return True


class CSRWriter:
    def __init__(self, directory, shape, dtype=np.float32):
        self.directory = Path(directory)
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        if len(self.shape) != 2 or min(self.shape) < 1:
            raise ValueError('Invalid sparse matrix shape')
        self.rows = 0
        self.nnz = 0
        self.directory.mkdir(parents=True, exist_ok=True)
        self.stack = None
        self.work = None
        self.finished = False

    def __enter__(self):
        if self.stack is not None:
            raise RuntimeError('Sparse writer is already open')
        self.stack = ExitStack()
        self.work = Path(self.stack.enter_context(tempfile.TemporaryDirectory(dir=self.directory)))
        self.pointer_path = self.work / 'ptr.bin'
        self.index_path = self.work / 'idx.bin'
        self.value_path = self.work / 'val.bin'
        try:
            self.pointers = self.stack.enter_context(self.pointer_path.open('wb'))
            self.indices = self.stack.enter_context(self.index_path.open('wb'))
            self.values = self.stack.enter_context(self.value_path.open('wb'))
            self.pointers.write(np.zeros(1, dtype=np.int64).tobytes())
        except BaseException:
            self.stack.close()
            self.stack = None
            raise
        return self

    def append(self, matrix):
        if self.stack is None or self.finished:
            raise RuntimeError('Sparse writer is closed')
        matrix = matrix.tocsr()
        if matrix.shape[1] != self.shape[1]:
            raise ValueError('Sparse block width differs')
        if self.rows + matrix.shape[0] > self.shape[0]:
            raise ValueError('Too many sparse matrix rows')
        if not matrix.has_canonical_format:
            matrix = matrix.copy()
            matrix.sum_duplicates()
            matrix.sort_indices()
        pointers = matrix.indptr[1:].astype(np.int64) + self.nnz
        indices = matrix.indices.astype(np.int64, copy=False)
        values = matrix.data.astype(self.dtype, copy=False)
        self.pointers.write(pointers.tobytes())
        self.indices.write(indices.tobytes())
        self.values.write(values.tobytes())
        self.rows += matrix.shape[0]
        self.nnz += matrix.nnz

    def finish(self):
        if self.finished:
            return
        if self.rows != self.shape[0]:
            raise ValueError('Incomplete sparse matrix rows')
        for stream in (self.pointers, self.indices, self.values):
            stream.close()
        dtype = index_dtype(*self.shape, self.nnz)
        convert_raw(self.pointer_path, self.directory / 'indptr.npy',
                    self.rows + 1, np.int64, dtype)
        convert_raw(self.index_path, self.directory / 'indices.npy',
                    self.nnz, np.int64, dtype)
        convert_raw(self.value_path, self.directory / 'values.npy',
                    self.nnz, self.dtype, self.dtype)
        write_json(self.directory / 'matrix.json', {
            'shape': list(self.shape),
            'nnz': self.nnz,
            'index_dtype': np.dtype(dtype).name,
            'value_dtype': self.dtype.name,
        })
        self.finished = True

    def __exit__(self, exc_type, exc, traceback):
        try:
            if exc_type is None:
                self.finish()
        finally:
            self.stack.close()
            self.stack = None
        return False


def write_csr(directory, matrix, block_rows=8192):
    matrix = matrix.tocsr()
    with CSRWriter(directory, matrix.shape, matrix.dtype) as writer:
        for block in row_slices(matrix.shape[0], block_rows):
            writer.append(matrix[block])


def read_csr(directory):
    directory = Path(directory)
    manifest = read_json(directory / 'matrix.json')
    shape = tuple(manifest['shape'])
    nnz = manifest['nnz']
    if len(shape) != 2 or min(shape) < 1 or type(nnz) is not int or nnz < 0:
        raise ValueError(f'Invalid sparse matrix manifest: {directory}')
    idx_dtype = np.dtype(manifest['index_dtype'])
    val_dtype = np.dtype(manifest['value_dtype'])
    if idx_dtype not in (np.dtype(np.int32), np.dtype(np.int64)):
        raise ValueError('Invalid sparse index dtype')
    if val_dtype != np.dtype(np.float32):
        raise ValueError('Invalid sparse value dtype')
    ptr = checked_component(directory, 'indptr.npy', shape[0] + 1, idx_dtype)
    indices = checked_component(directory, 'indices.npy', nnz, idx_dtype)
    values = checked_component(directory, 'values.npy', nnz, val_dtype)
    if ptr[0] != 0 or ptr[-1] != nnz:
        raise ValueError('Invalid sparse row pointers')
    for block in row_slices(len(ptr) - 1, COPY_BLOCK):
        if np.any(ptr[block.start + 1:block.stop + 1] < ptr[block]):
            raise ValueError('Invalid sparse row pointers')
    for block in row_slices(nnz, COPY_BLOCK):
        columns = indices[block]
        if columns.min() < 0 or columns.max() >= shape[1]:
            raise ValueError('Sparse column index outside matrix')
    matrix = sp.csr_matrix((values, indices, ptr), shape=shape, copy=False)
    if not matrix.has_canonical_format:
        raise ValueError('Unsorted or duplicate sparse indices')
    return matrix


class IDMap:
    def __init__(self, mapping):
        if not isinstance(mapping, dict):
            raise ValueError('ID map must be a JSON object')
        if not mapping:
            raise ValueError('Empty ID map')
        if any(type(value) is not int for value in mapping.values()):
            raise ValueError('ID map values must be integers')
        names = [None] * len(mapping)
        for name, idx in mapping.items():
            if not 0 <= idx < len(names) or names[idx] is not None:
                raise ValueError('IDs must be unique contiguous indices')
            names[idx] = name
        self.mapping = mapping
        self.names = names

    @classmethod
    def load(cls, path):
        try:
            return cls(read_json(path))
        except ValueError as exc:
            raise ValueError(f'{path}: {exc}') from exc

    def __len__(self):
        return len(self.names)

    def encode(self, name):
        key = str(name)
        if key not in self.mapping:
            raise ValueError(f'Unknown ID: {key}')
        return self.mapping[key]

    def select(self, names):
        if names is None:
            return np.arange(len(self), dtype=np.int64)
        selected = []
        seen = set()
        for name in names:
            idx = self.encode(name)
            if idx not in seen:
                selected.append(idx)
                seen.add(idx)
        if not selected:
            raise ValueError('Empty ID selection')
        return np.asarray(selected, dtype=np.int64)


class Catalog:
    def __init__(self, directory):
        directory = Path(directory)
        self.users = IDMap.load(directory / 'user2id.json')
        self.items = IDMap.load(directory / 'item2id.json')
        self.shape = (len(self.users), len(self.items))

    def decode_items(self, indices):
        return [self.items.names[int(i)] for i in indices]

    def decode_user(self, index):
        return self.users.names[int(index)]


def read_id_list(path):
    path = Path(path)
    if path.suffix.lower() == '.json':
        values = read_json(path)
        if not isinstance(values, list) or any(isinstance(x, (list, dict)) for x in values):
            raise ValueError(f'{path}: expected a JSON array of IDs')
        return [str(x) for x in values]
    with path.open(encoding='utf-8-sig') as stream:
        return [line.strip() for line in stream if line.strip()]


def interaction_matrix(edges, shape):
    values = np.ones(len(edges), dtype=np.float32)
    matrix = sp.csr_matrix((values, (edges[:, 0], edges[:, 1])), shape=shape)
    matrix.sort_indices()
    return matrix


def normalized_adjacency(edges, user_degree, item_degree):
    n_users = len(user_degree)
    n_nodes = n_users + len(item_degree)
    u, i = edges[:, 0], edges[:, 1]
    degree_product = user_degree[u].astype(np.float64) * item_degree[i]
    weight = (1.0 / np.sqrt(degree_product)).astype(np.float32)
    rows = np.concatenate((u, i + n_users))
    cols = np.concatenate((i + n_users, u))
    values = np.concatenate((weight, weight))
    adjacency = sp.csr_matrix((values, (rows, cols)), shape=(n_nodes, n_nodes))
    adjacency.sort_indices()
    return adjacency


def torch_graph(matrix, device, layout='csr'):
    if layout == 'csr':
        csr = matrix.tocsr()
        indptr = torch.from_numpy(csr.indptr.astype(np.int64))
        indices = torch.from_numpy(csr.indices.astype(np.int64))
        values = torch.from_numpy(csr.data.astype(np.float32))
        return torch.sparse_csr_tensor(
            indptr, indices, values, size=csr.shape, device=device
        )
    if layout == 'coo':
        coo = matrix.tocoo()
        indices = torch.from_numpy(np.vstack((coo.row, coo.col)).astype(np.int64))
        values = torch.from_numpy(coo.data.astype(np.float32))
        return torch.sparse_coo_tensor(
            indices, values, coo.shape, device=device
        ).coalesce()
    raise ValueError(f'Unsupported graph layout: {layout}')


class InteractionGraph:
    def __init__(self, edges, user_degree, item_degree, cache):
        self.edges = edges
        self.user_degree = user_degree
        self.item_degree = item_degree
        self.path = cache / 'norm_adj.npz'
        self._matrix = None

    @property
    def matrix(self):
        if self._matrix is None:
            self._matrix = self._load()
            if self._matrix is None:
                self._matrix = normalized_adjacency(
                    self.edges, self.user_degree, self.item_degree
                )
                save_sparse(self.path, self._matrix)
        return self._matrix

    def _load(self):
        if not self.path.is_file():
            return None
        try:
            matrix = sp.load_npz(self.path).tocsr()
            n_nodes = len(self.user_degree) + len(self.item_degree)
            if matrix.shape != (n_nodes, n_nodes) or matrix.nnz != 2 * len(self.edges):
                return None
            if not np.isfinite(matrix.data).all() or np.any(matrix.data <= 0):
                return None
            return matrix
        except (ValueError, OSError, KeyError):
            return None

    def tensor(self, device, layout):
        return torch_graph(self.matrix, device, layout)


SPLITS = ('train', 'val', 'test')
CACHE_VERSION = 2


def load_idmap(path):
    ids = IDMap.load(path)
    return ids.mapping, ids.names


def load_edges(path, umap, imap):
    uu, ii, rr = array('q'), array('q'), array('f')
    for n, row in iter_records(path):
        try:
            u = umap[str(row['user_id'])]
            i = imap[str(row['item_id'])]
        except KeyError as exc:
            raise ValueError(f'{path}:{n}: missing or unmapped user/item ID') from exc
        rating = row.get('rating')
        rating = float(rating) if rating is not None else 1.0
        if not np.isfinite(rating):
            raise ValueError(f'{path}:{n}: non-finite rating')
        uu.append(u)
        ii.append(i)
        rr.append(rating)
    edges = np.column_stack((np.frombuffer(uu, dtype=np.int64), np.frombuffer(ii, dtype=np.int64)))
    return edges, np.frombuffer(rr, dtype=np.float32).copy()


class EdgeStore:
    def __init__(self, directory, catalog, cache_root):
        self.directory = directory
        self.catalog = catalog
        names = ['train.jsonl', 'val.jsonl', 'test.jsonl', 'user2id.json', 'item2id.json']
        required = [directory / name for name in names]
        for path in required:
            if not path.is_file():
                raise FileNotFoundError(path)
        self.fingerprint = signature(required)
        files = ['train.npy', 'val.npy', 'test.npy', 'train_ratings.npy']
        self.cache = CacheDirectory(cache_root, 'splits', self.fingerprint, CACHE_VERSION, files)
        if not self.cache.ready():
            self.build()
        self.edges = {}
        for split in SPLITS:
            edges = np.load(self.cache.path / f'{split}.npy', mmap_mode='r', allow_pickle=False)
            self.validate(edges, split)
            self.edges[split] = edges

    def validate(self, edges, split):
        n_users, n_items = self.catalog.shape
        if edges.ndim != 2 or edges.shape[1] != 2 or not len(edges):
            raise ValueError(f'Invalid {split} interaction array')
        if edges.dtype != np.int64:
            raise ValueError(f'Invalid {split} index dtype')
        if edges[:, 0].min() < 0 or edges[:, 0].max() >= n_users:
            raise ValueError(f'{split}: user index outside catalog')
        if edges[:, 1].min() < 0 or edges[:, 1].max() >= n_items:
            raise ValueError(f'{split}: item index outside catalog')

    def build(self):
        keys = {}
        for split in SPLITS:
            edges, rates = load_edges(
                self.directory / f'{split}.jsonl',
                self.catalog.users.mapping,
                self.catalog.items.mapping,
            )
            self.validate(edges, split)
            kk = np.sort(edges[:, 0] * self.catalog.shape[1] + edges[:, 1])
            if np.any(kk[1:] == kk[:-1]):
                raise ValueError(f'Duplicate user-item pairs in {split}')
            for other, other_keys in keys.items():
                if np.intersect1d(kk, other_keys, assume_unique=True).size:
                    raise ValueError(f'Overlapping {other}/{split} interactions')
            keys[split] = kk
            save_array(self.cache.path / f'{split}.npy', edges)
            if split == 'train':
                save_array(self.cache.path / 'train_ratings.npy', rates)
        self.cache.commit()


class SplitData:
    def __init__(self, directory, cache_root):
        self.directory = Path(directory)
        self.catalog = Catalog(self.directory)
        self.n_users, self.n_items = self.catalog.shape
        self.umap, self.user_ids = self.catalog.users.mapping, self.catalog.users.names
        self.imap, self.item_ids = self.catalog.items.mapping, self.catalog.items.names
        store = EdgeStore(self.directory, self.catalog, cache_root)
        self.fingerprint = store.fingerprint
        self.cache_dir = store.cache.path
        self.train_edges = store.edges['train']
        self.val_edges = store.edges['val']
        self.test_edges = store.edges['test']
        self.train = self._csr(self.train_edges)
        self.val = self._csr(self.val_edges)
        self.test = self._csr(self.test_edges)
        self.user_degree = np.diff(self.train.indptr).astype(np.int64)
        self.item_degree = np.bincount(self.train_edges[:, 1], minlength=self.n_items)
        self.validate_training()
        self._graph = InteractionGraph(self.train_edges, self.user_degree, self.item_degree, self.cache_dir)
        self.pos_lists = [self.train.indices[self.train.indptr[u]:self.train.indptr[u+1]] for u in range(self.n_users)]

    def validate_training(self):
        if self.user_degree.min() < 1 or self.item_degree.min() < 1:
            raise ValueError('Users and items must have at least one training interaction')
        if self.user_degree.max() >= self.n_items:
            raise ValueError('Empty unobserved item set')

    def _csr(self, edges):
        return interaction_matrix(edges, self.catalog.shape)

    @property
    def norm_adj(self):
        return self._graph.matrix

    def graph(self, device, layout='csr'):
        return self._graph.tensor(device, layout)

    def seen(self, scope):
        if scope == 'train':
            return self.train
        if scope == 'train-val':
            result = self.train + self.val
        elif scope == 'all':
            result = self.train + self.val + self.test
        else:
            raise ValueError(f'Unknown history scope: {scope}')
        result.data.fill(1.0)
        result.sort_indices()
        return result

    def negative(self, users, count, rng):
        users = np.asarray(users, dtype=np.int64)
        out = rng.integers(0, self.n_items, size=(len(users), count), dtype=np.int64)
        rows = np.repeat(users, count)
        for _ in range(1000):
            bad = np.asarray(self.train[rows, out.ravel()]).reshape(out.shape) != 0
            if not bad.any():
                return out
            out[bad] = rng.integers(0, self.n_items, size=int(bad.sum()))
        for row, u in enumerate(users):
            complement = np.setdiff1d(np.arange(self.n_items), self.pos_lists[u], assume_unique=True)
            out[row] = rng.choice(complement, count, replace=True)
        return out

    def batches(self, batch_size, rng, max_batches=0):
        n_edges = len(self.train_edges)
        n = min(n_edges, max_batches * batch_size) if max_batches else n_edges
        order = (rng.choice(n_edges, size=n, replace=False)
                 if n < n_edges else rng.permutation(n_edges))
        for start in range(0, n, batch_size):
            if n-start == 1 and start > 0:
                break
            stop = min(start+batch_size, n)
            if n-stop == 1:
                stop = n
            edges = self.train_edges[order[start:stop]]
            yield np.asarray(edges[:, 0]), np.asarray(edges[:, 1])
