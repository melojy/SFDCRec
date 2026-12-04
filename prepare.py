from __future__ import annotations

from array import array
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import argparse
import ast
import csv
import gzip
import html
import json
import math
import numpy as np
import re
import shutil
import sqlite3
import tempfile

try:
    import orjson
except ImportError:
    orjson = None


def safe_float(x):
    try:
        val = float(x)
        return val if math.isfinite(val) else None
    except (TypeError, ValueError):
        return None


def to_unix_ms(x):
    if x is None:
        return None
    if isinstance(x, (int, float)):
        if not math.isfinite(x) or x <= 0:
            return None
        if x > 1e14:
            return int(x / 1000)
        if x > 1e11:
            return int(x)
        return int(x * 1000)
    if isinstance(x, str):
        s = x.strip()
        if not s:
            return None
        try:
            return to_unix_ms(float(s))
        except (ValueError, TypeError):
            pass
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return int(dt.timestamp() * 1000)
        except ValueError:
            return None
    return None


def canonical_id(x):
    if x is None:
        return ""
    return str(x).strip()


def read_delimited(stream, path, delimiter):
    reader = csv.DictReader(stream, delimiter=delimiter)
    if reader.fieldnames is None:
        raise ValueError(f'{path}: missing header')
    if len(set(reader.fieldnames)) != len(reader.fieldnames):
        raise ValueError(f'{path}: duplicate column names')
    for row in reader:
        if None in row:
            raise ValueError(f'{path}:{reader.line_num}: too many columns')
        if all(value is None or value == '' for value in row.values()):
            continue
        yield row


def read_line_records(lines, path):
    for line_no, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            try:
                row = ast.literal_eval(line)
            except (ValueError, SyntaxError) as exc:
                raise ValueError(f'{path}:{line_no}: invalid record') from exc
        if not isinstance(row, dict):
            raise ValueError(f'{path}:{line_no}: expected an object')
        yield row


class JSONArrayReader:
    def __init__(self, stream, prefix, path, chunk_size=65536):
        self.stream = stream
        self.path = path
        self.chunk_size = chunk_size
        self.decoder = json.JSONDecoder()
        self.buffer = prefix
        self.offset = 0
        self.eof = False

    def read_more(self):
        self.buffer = self.buffer[self.offset:]
        self.offset = 0
        chunk = self.stream.read(self.chunk_size)
        self.buffer += chunk
        self.eof = not chunk

    def peek(self):
        while True:
            while self.offset < len(self.buffer) and self.buffer[self.offset].isspace():
                self.offset += 1
            if self.offset < len(self.buffer):
                return self.buffer[self.offset]
            if self.eof:
                return ''
            self.read_more()

    def consume(self, char):
        if self.peek() != char:
            raise ValueError(f'{self.path}: expected {char!r}')
        self.offset += 1

    def value(self):
        self.peek()
        while True:
            try:
                value, end = self.decoder.raw_decode(self.buffer, self.offset)
            except json.JSONDecodeError as exc:
                if self.eof:
                    raise ValueError(f'{self.path}: invalid JSON array') from exc
                self.read_more()
                continue
            if end == len(self.buffer) and not self.eof:
                self.read_more()
                continue
            self.offset = end
            return value

    def __iter__(self):
        self.consume('[')
        if self.peek() == ']':
            self.consume(']')
        else:
            while True:
                value = self.value()
                if not isinstance(value, dict):
                    raise ValueError(f'{self.path}: expected an object')
                yield value
                if self.peek() == ']':
                    self.consume(']')
                    break
                self.consume(',')
        if self.peek():
            raise ValueError(f'{self.path}: unexpected trailing data')


def read_rows(path):
    path = Path(path)
    compressed = path.suffix.lower() == '.gz'
    suffix = path.name.lower().removesuffix('.gz')
    opening = gzip.open if compressed else open
    with opening(path, 'rt', encoding='utf-8-sig', newline='') as stream:
        if suffix.endswith(('.csv', '.tsv')):
            delimiter = '\t' if suffix.endswith('.tsv') else ','
            yield from read_delimited(stream, path, delimiter)
            return
        prefix = stream.read(65536)
        while prefix and not prefix.strip():
            prefix = stream.read(65536)
        if not prefix:
            return
        if prefix.lstrip().startswith('['):
            yield from JSONArrayReader(stream, prefix, path)
        else:
            stream.seek(0)
            yield from read_line_records(stream, path)


def dump_line(obj):
    if orjson:
        return orjson.dumps(obj, option=orjson.OPT_APPEND_NEWLINE)
    return (json.dumps(obj, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8')


EMPTY_STRINGS = {"", "none", "null", "nan", "n/a", "not available", "unknown"}
HTML_TAG = re.compile(r"<[^>]*>")
SPACE = re.compile(r"\s+")


def clean_text(value, limit=2000):
    if isinstance(value, (dict, list, tuple, set)):
        return ""
    if value is None:
        return ""
    s = html.unescape(str(value))
    s = HTML_TAG.sub(" ", s)
    s = SPACE.sub(" ", s).strip()
    if s.casefold() in EMPTY_STRINGS:
        return ""
    return s[:limit]


def parse_maybe_dict(value):
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        s = value.strip()
        if len(s) < 50000 and s.startswith("{"):
            for parser in (json.loads, ast.literal_eval):
                try:
                    obj = parser(s)
                    if isinstance(obj, dict):
                        return obj
                except (ValueError, SyntaxError, TypeError, json.JSONDecodeError):
                    pass
    return {}


def scalar_features(prefix, data, max_features=80, max_depth=4):
    features = []

    def visit(path, value, depth):
        if len(features) >= max_features:
            return
        if isinstance(value, str):
            maybe = parse_maybe_dict(value)
            if maybe and depth < max_depth:
                visit(path, maybe, depth + 1)
                return
        if isinstance(value, dict):
            if depth >= max_depth:
                return
            for key, v in value.items():
                k = clean_text(key, 70).casefold()
                if k:
                    visit(f"{path}.{k}" if path else k, v, depth + 1)
        elif isinstance(value, (list, tuple)):
            for v in value[:30]:
                visit(path, v, depth + 1)
        elif isinstance(value, (str, bool, int, float)):
            raw = clean_text(value, 100)
            if not raw or len(raw) > 70:
                return
            normalized = raw.casefold()
            if normalized in ("false", "true", "yes", "no"):
                normalized = "true" if normalized in ("true", "yes") else "false"
            if len(path) <= 100:
                features.append(f"{prefix}:{path}={normalized}")

    visit("", data, 0)
    return list(dict.fromkeys(features))[:max_features]


def parse_value(value, separator):
    if isinstance(value, str):
        value = value.strip()
        if value.startswith(('[', '{', '(')):
            for parser in (json.loads, ast.literal_eval):
                try:
                    parsed = parser(value)
                except (ValueError, SyntaxError, TypeError):
                    continue
                if isinstance(parsed, (dict, list, tuple)):
                    return parsed
        if separator and separator in value:
            return value.split(separator)
    return value


def feature_tokens(field, value, separator='|'):
    value = parse_value(value, separator)
    name = clean_text(field, 70).casefold()
    if isinstance(value, dict):
        return scalar_features(name, value)
    if isinstance(value, (list, tuple)):
        result = []
        for entry in value:
            result.extend(feature_tokens(name, entry, None))
        return result
    token = clean_text(value, 110).casefold()
    return [f'{name}:{token}'] if name and token else []


def build_item(row, id_field, fields, features_field='semantic_features', separator='|'):
    if id_field not in row:
        raise ValueError(f'Missing metadata ID field: {id_field}')
    iid = canonical_id(row[id_field])
    if not iid:
        return None
    features = []
    raw = parse_value(row.get(features_field), separator)
    if isinstance(raw, str):
        raw = [raw]
    if raw is not None:
        if not isinstance(raw, (list, tuple)) or any(not isinstance(x, str) for x in raw):
            raise ValueError(f'{iid}: {features_field} must contain feature strings')
        features.extend(x.strip() for x in raw if x.strip())
    for field in fields:
        features.extend(feature_tokens(field, row.get(field), separator))
    return {'item_id': iid, 'semantic_features': list(dict.fromkeys(features))}


@dataclass(frozen=True)
class InteractionFields:
    user: str = 'user_id'
    item: str = 'item_id'
    rating: str = 'rating'
    timestamp: str = 'timestamp'

    def parse(self, row):
        if self.user not in row or self.item not in row:
            raise ValueError('Missing user or item ID field')
        uid = canonical_id(row[self.user])
        iid = canonical_id(row[self.item])
        if not uid or not iid:
            return None
        rating = safe_float(row.get(self.rating))
        timestamp = to_unix_ms(row.get(self.timestamp))
        return {
            'user_id': uid,
            'item_id': iid,
            'rating': rating,
            'timestamp': timestamp,
        }


@dataclass(frozen=True)
class MetadataFields:
    item: str = 'item_id'
    fields: tuple = ()
    features: str = 'semantic_features'
    separator: str = '|'

    def parse(self, row):
        return build_item(row, self.item, self.fields, self.features, self.separator)


class InteractionDB:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=NORMAL')
        self.db.execute('PRAGMA cache_size=-131072')
        self.db.executescript("""
            CREATE TABLE metadata(item_id TEXT PRIMARY KEY, payload BLOB NOT NULL) WITHOUT ROWID;
            CREATE TABLE interactions(user_id TEXT NOT NULL, item_id TEXT NOT NULL,
                rating REAL, timestamp INTEGER, PRIMARY KEY(user_id,item_id)) WITHOUT ROWID;
        """)
        self.pending = []

    def add_metadata(self, items):
        self.db.executemany('INSERT OR REPLACE INTO metadata VALUES (?,?)', items)
        self.db.commit()

    def add_interaction(self, uid, iid, rating, timestamp):
        if uid and iid:
            self.pending.append((uid, iid, rating, timestamp))
        if len(self.pending) >= 30000:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        self.db.executemany("""
            INSERT INTO interactions(user_id,item_id,rating,timestamp)
            SELECT ?,?,?,? WHERE EXISTS (SELECT 1 FROM metadata WHERE item_id=?)
            ON CONFLICT(user_id,item_id) DO UPDATE SET rating=excluded.rating,
                timestamp=excluded.timestamp
            WHERE COALESCE(excluded.timestamp,-1)>=COALESCE(interactions.timestamp,-1)
        """, (row + (row[1],) for row in self.pending))
        self.db.commit()
        self.pending.clear()

    def filter(self, min_user, min_item):
        self.flush()
        self.db.execute('CREATE INDEX idx_item ON interactions(item_id)')
        while True:
            u = self.db.execute("""
                DELETE FROM interactions WHERE user_id IN (
                    SELECT user_id FROM interactions
                    GROUP BY user_id HAVING COUNT(*) < ?
                )
            """, (min_user,)).rowcount
            i = self.db.execute("""
                DELETE FROM interactions WHERE item_id IN (
                    SELECT item_id FROM interactions
                    GROUP BY item_id HAVING COUNT(*) < ?
                )
            """, (min_item,)).rowcount
            self.db.commit()
            print(f'Filter: removed {u:,} user edges and {i:,} item edges', flush=True)
            if u+i == 0:
                break
        if not self.db.execute('SELECT 1 FROM interactions LIMIT 1').fetchone():
            raise ValueError('No interactions retained')

    def export(self, directory):
        items = self.db.execute("""
            SELECT m.payload, c.n FROM metadata m
            JOIN (SELECT item_id, COUNT(*) n FROM interactions GROUP BY item_id) c
                ON m.item_id=c.item_id
            ORDER BY m.item_id
        """)
        with (directory/'items.jsonl').open('wb') as stream:
            for payload, count in items:
                item = json.loads(payload)
                item['interaction_count'] = count
                stream.write(dump_line(item))
        interactions = self.db.execute("""
            SELECT user_id,item_id,rating,timestamp FROM interactions
            ORDER BY user_id,item_id
        """)
        with (directory/'interactions.jsonl').open('wb') as stream:
            for u, i, rating, ts in interactions:
                stream.write(dump_line({'user_id': u, 'item_id': i, 'rating': rating, 'timestamp': ts}))

    def close(self):
        self.db.close()


SPLIT_NAMES = ('train', 'val', 'test')
DATA_FILES = tuple(name + '.jsonl' for name in SPLIT_NAMES) + (
    'items.jsonl', 'user2id.json', 'item2id.json',
)


@contextmanager
def dataset_output(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as temporary:
        stage = Path(temporary)
        yield stage
        for name in DATA_FILES:
            if not (stage / name).is_file():
                raise RuntimeError(f'Incomplete prepared dataset: {name}')
        for name in DATA_FILES:
            (stage / name).replace(directory / name)


def write_idmaps(directory, users, items):
    for name, mapping in (('user2id', users), ('item2id', items)):
        path = directory / (name + '.json')
        with path.open('w', encoding='utf-8') as stream:
            json.dump(mapping, stream, ensure_ascii=False, separators=(',', ':'))


def ensure_unique_ids(names, label):
    mapping = {}
    for name in names:
        if name in mapping:
            raise ValueError(f'Duplicate {label} ID: {name}')
        mapping[name] = len(mapping)
    if not mapping:
        raise ValueError(f'Empty {label} catalog')
    return mapping


def check_paths(inputs, output, files):
    output = Path(output)
    targets = {(output / name).resolve() for name in files}
    for path in inputs:
        if Path(path).resolve() in targets:
            raise ValueError('Input and output files must be different')


def stage_metadata(stage, path, fields):
    pending = []
    for n, row in enumerate(read_rows(path), 1):
        try:
            item = fields.parse(row)
        except ValueError as exc:
            raise ValueError(f'{path}: record {n}: {exc}') from exc
        if item is not None:
            pending.append((item['item_id'], dump_line(item)))
        if len(pending) >= 10000:
            stage.add_metadata(pending)
            pending.clear()
        if n % 1000000 == 0:
            print(f'Metadata: {n:,}', flush=True)
    stage.add_metadata(pending)


def stage_interactions(stage, path, fields, min_rating):
    for n, row in enumerate(read_rows(path), 1):
        try:
            interaction = fields.parse(row)
        except ValueError as exc:
            raise ValueError(f'{path}: record {n}: {exc}') from exc
        if interaction is None:
            continue
        rating = interaction['rating']
        if min_rating is not None and (rating is None or rating < min_rating):
            continue
        stage.add_interaction(
            interaction['user_id'],
            interaction['item_id'],
            rating,
            interaction['timestamp'],
        )
        if n % 1000000 == 0:
            print(f'Interactions: {n:,}', flush=True)
    stage.flush()


def prepare_raw(metadata, interactions, output, metadata_fields, interaction_fields,
                min_rating=None, min_user=10, min_item=5):
    output = Path(output)
    if min_user < 1 or min_item < 1:
        raise ValueError('Minimum interaction counts must be positive')
    check_paths((metadata, interactions), output, ('items.jsonl', 'interactions.jsonl'))
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as work:
        stage = InteractionDB(Path(work) / 'interactions.sqlite3')
        try:
            stage_metadata(stage, metadata, metadata_fields)
            stage_interactions(stage, interactions, interaction_fields, min_rating)
            stage.filter(min_user, min_item)
            stage.export(Path(work))
            for name in ('items.jsonl', 'interactions.jsonl'):
                (Path(work) / name).replace(output / name)
        finally:
            stage.close()


def preprocess(metadata, interactions, output, metadata_id='item_id', user_field='user_id',
               item_field='item_id', rating_field='rating', timestamp_field='timestamp',
               feature_fields=(), features_field='semantic_features', feature_separator='|',
               min_rating=None, min_user=10, min_item=5):
    metadata_fields = MetadataFields(metadata_id, tuple(feature_fields), features_field, feature_separator)
    interaction_fields = InteractionFields(user_field, item_field, rating_field, timestamp_field)
    prepare_raw(metadata, interactions, output, metadata_fields, interaction_fields,
                min_rating, min_user, min_item)


def load_catalog(processed):
    ids = []
    for row in read_rows(processed / 'items.jsonl'):
        if 'item_id' not in row:
            raise ValueError('Missing item ID in metadata')
        ids.append(str(row['item_id']))
    return ensure_unique_ids(sorted(ids), 'item')


def load_interactions(processed, item_map):
    user_map = {}
    uu, ii = array('q'), array('q')
    for n, row in enumerate(read_rows(processed / 'interactions.jsonl'), 1):
        try:
            user = str(row['user_id'])
            item = str(row['item_id'])
            index = item_map[item]
        except KeyError as exc:
            raise ValueError(f'Interaction {n}: invalid user or item') from exc
        uu.append(user_map.setdefault(user, len(user_map)))
        ii.append(index)
    users = np.asarray(uu, dtype=np.int64)
    items = np.asarray(ii, dtype=np.int64)
    if not len(users):
        raise ValueError('No retained interactions')
    keys = users * len(item_map) + items
    if len(np.unique(keys)) != len(keys):
        raise ValueError('Duplicate user-item interactions')
    return users, items, user_map


def split_sizes(n):
    if n < 3:
        return 1, 0
    n_train = min(n - 2, max(1, round(0.7 * n)))
    n_val = min(max(1, round(0.1 * n)), n - n_train - 1)
    return n_train, n_val


def assign_splits(users, n_users, rng):
    assignments = np.zeros(len(users), dtype=np.uint8)
    order = np.argsort(users, kind='stable')
    counts = np.bincount(users, minlength=n_users)
    offsets = np.r_[0, np.cumsum(counts)]
    for u, n in enumerate(counts):
        if n == 0:
            raise ValueError('Empty user history')
        edges = rng.permutation(order[offsets[u]:offsets[u + 1]])
        n_train, n_val = split_sizes(n)
        assignments[edges[n_train:n_train + n_val]] = 1
        assignments[edges[n_train + n_val:]] = 2
    return assignments


def ensure_train_coverage(items, assignments, n_items, rng):
    train_degree = np.bincount(items[assignments == 0], minlength=n_items)
    missing = train_degree == 0
    eligible = rng.permutation(np.flatnonzero(missing[items] & (assignments != 0)))
    moved = 0
    for edge in eligible:
        item = items[edge]
        if missing[item]:
            assignments[edge] = 0
            missing[item] = False
            moved += 1
    if missing.any():
        raise ValueError('Items without retained training interactions')
    return moved


def verify_assignments(users, items, assignments, n_users, n_items):
    counts = np.bincount(assignments, minlength=3)
    if (counts == 0).any():
        raise ValueError('An interaction split is empty')
    train = assignments == 0
    user_degree = np.bincount(users[train], minlength=n_users)
    item_degree = np.bincount(items[train], minlength=n_items)
    if user_degree.min() < 1 or item_degree.min() < 1:
        raise ValueError('Training coverage is incomplete')
    if user_degree.max() >= n_items:
        raise ValueError('A user has no unobserved items')
    return counts


def export_assignments(processed, output, assignments):
    with ExitStack() as stack:
        files = [stack.enter_context((output / (name + '.jsonl')).open('wb')) for name in SPLIT_NAMES]
        count = 0
        for i, row in enumerate(read_rows(processed / 'interactions.jsonl')):
            if i >= len(assignments):
                raise ValueError('Interaction file changed during splitting')
            files[int(assignments[i])].write(dump_line(row))
            count += 1
        if count != len(assignments):
            raise ValueError('Interaction file changed during splitting')


def make_splits(processed, output, seed=2026):
    processed, output = Path(processed), Path(output)
    if processed.resolve() == output.resolve():
        raise ValueError('Use separate processed and split directories')
    imap = load_catalog(processed)
    users, items, umap = load_interactions(processed, imap)
    rng = np.random.default_rng(seed)
    assignments = assign_splits(users, len(umap), rng)
    moved = ensure_train_coverage(items, assignments, len(imap), rng)
    counts = verify_assignments(users, items, assignments, len(umap), len(imap))
    with dataset_output(output) as directory:
        export_assignments(processed, directory, assignments)
        write_idmaps(directory, umap, imap)
        shutil.copyfile(processed / 'items.jsonl', directory / 'items.jsonl')
    print(f'Users: {len(umap):,}, items: {len(imap):,}, train/val/test: {counts.tolist()}')
    print(f'Warm-start moves: {moved:,}')


class FixedSplitDB:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=NORMAL')
        self.db.execute('PRAGMA foreign_keys=ON')
        self.db.executescript('''
            CREATE TABLE metadata (
                item_id TEXT PRIMARY KEY,
                payload BLOB NOT NULL
            ) WITHOUT ROWID;
            CREATE TABLE edges (
                user_id TEXT NOT NULL,
                item_id TEXT NOT NULL REFERENCES metadata(item_id),
                split INTEGER NOT NULL CHECK(split BETWEEN 0 AND 2),
                rating REAL,
                timestamp INTEGER,
                PRIMARY KEY(user_id, item_id)
            ) WITHOUT ROWID;
        ''')

    def close(self):
        self.db.close()

    def add_metadata(self, pending):
        self.db.executemany('INSERT OR REPLACE INTO metadata VALUES (?,?)', pending)
        self.db.commit()

    def add_edges(self, rows):
        try:
            self.db.executemany('INSERT INTO edges VALUES (?,?,?,?,?)', rows)
            self.db.commit()
        except sqlite3.IntegrityError as exc:
            self.db.rollback()
            raise ValueError('Fixed splits contain duplicate pairs or missing item metadata') from exc

    def load_split(self, path, split, fields):
        pending = []
        for n, row in enumerate(read_rows(path), 1):
            try:
                interaction = fields.parse(row)
                if interaction is None:
                    raise ValueError('Empty user or item ID')
            except ValueError as exc:
                raise ValueError(f'{path}: record {n}: {exc}') from exc
            pending.append((
                interaction['user_id'],
                interaction['item_id'],
                split,
                interaction['rating'],
                interaction['timestamp'],
            ))
            if len(pending) >= 30000:
                self.add_edges(pending)
                pending.clear()
        if pending:
            self.add_edges(pending)

    def counts(self):
        rows = self.db.execute('SELECT split, COUNT(*) FROM edges GROUP BY split')
        counts = dict(rows)
        if len(counts) != 3:
            raise ValueError('An interaction split is empty')
        return [counts[j] for j in range(3)]

    def validate(self):
        counts = self.counts()
        self.db.execute('CREATE INDEX idx_split ON edges(split)')
        self.db.execute('CREATE INDEX idx_item ON edges(item_id)')
        user = self.db.execute('''
            SELECT user_id FROM edges
            GROUP BY user_id
            HAVING SUM(split=0)=0
            LIMIT 1
        ''').fetchone()
        if user is not None:
            raise ValueError(f'User {user[0]} is absent from training')
        item = self.db.execute('''
            SELECT item_id FROM edges
            GROUP BY item_id
            HAVING SUM(split=0)=0
            LIMIT 1
        ''').fetchone()
        if item is not None:
            raise ValueError(f'Item {item[0]} is absent from training')
        n_items = self.db.execute('SELECT COUNT(DISTINCT item_id) FROM edges').fetchone()[0]
        full = self.db.execute('''
            SELECT user_id FROM edges WHERE split=0
            GROUP BY user_id HAVING COUNT(*)>=? LIMIT 1
        ''', (n_items,)).fetchone()
        if full is not None:
            raise ValueError(f'User {full[0]} has no unobserved items')
        return counts

    def idmaps(self):
        users = self.db.execute('SELECT DISTINCT user_id FROM edges ORDER BY user_id')
        items = self.db.execute('SELECT DISTINCT item_id FROM edges ORDER BY item_id')
        return ({u: j for j, (u,) in enumerate(users)},
                {i: j for j, (i,) in enumerate(items)})

    def export_metadata(self, directory):
        rows = self.db.execute('''
            SELECT m.payload, c.n
            FROM metadata m
            JOIN (SELECT item_id, COUNT(*) n FROM edges GROUP BY item_id) c
            ON m.item_id=c.item_id
            ORDER BY m.item_id
        ''')
        with (directory / 'items.jsonl').open('wb') as stream:
            for payload, count in rows:
                row = json.loads(payload)
                row['interaction_count'] = count
                stream.write(dump_line(row))

    def export_split(self, directory, split, name):
        rows = self.db.execute('''
            SELECT user_id, item_id, rating, timestamp
            FROM edges WHERE split=? ORDER BY user_id,item_id
        ''', (split,))
        with (directory / (name + '.jsonl')).open('wb') as stream:
            for user, item, rating, timestamp in rows:
                row = {
                    'user_id': user,
                    'item_id': item,
                    'rating': rating,
                    'timestamp': timestamp,
                }
                stream.write(dump_line(row))

    def export(self, directory):
        users, items = self.idmaps()
        write_idmaps(directory, users, items)
        self.export_metadata(directory)
        for split, name in enumerate(SPLIT_NAMES):
            self.export_split(directory, split, name)
        return len(users), len(items)


def import_splits(metadata, train, val, test, output, metadata_fields, interaction_fields):
    output = Path(output)
    check_paths((metadata, train, val, test), output, DATA_FILES)
    with dataset_output(output) as directory:
        stage = FixedSplitDB(directory / 'splits.sqlite3')
        try:
            stage_metadata(stage, metadata, metadata_fields)
            for split, path in enumerate((train, val, test)):
                stage.load_split(path, split, interaction_fields)
            counts = stage.validate()
            users, items = stage.export(directory)
        finally:
            stage.close()
    print(f'Users: {users:,}, items: {items:,}, train/val/test: {counts}')


def field_arguments(parser):
    parser.add_argument('--metadata-id', default='item_id')
    parser.add_argument('--user-field', default='user_id')
    parser.add_argument('--item-field', default='item_id')
    parser.add_argument('--rating-field', default='rating')
    parser.add_argument('--timestamp-field', default='timestamp')
    parser.add_argument('--feature-fields', nargs='+', default=[])
    parser.add_argument('--features-field', default='semantic_features')
    parser.add_argument('--feature-separator', default='|')


def schemas(args):
    metadata = MetadataFields(
        item=args.metadata_id,
        fields=tuple(args.feature_fields),
        features=args.features_field,
        separator=args.feature_separator,
    )
    interactions = InteractionFields(
        user=args.user_field,
        item=args.item_field,
        rating=args.rating_field,
        timestamp=args.timestamp_field,
    )
    return metadata, interactions


def arguments():
    parser = argparse.ArgumentParser(description='SFDCRec data preparation')
    sub = parser.add_subparsers(dest='command', required=True)

    raw = sub.add_parser('raw')
    raw.add_argument('--metadata', required=True, type=Path)
    raw.add_argument('--interactions', required=True, type=Path)
    raw.add_argument('--output', required=True, type=Path)
    field_arguments(raw)
    raw.add_argument('--min-rating', type=float)
    raw.add_argument('--min-user', type=int, default=10)
    raw.add_argument('--min-item', type=int, default=5)

    split = sub.add_parser('split')
    split.add_argument('--processed', required=True, type=Path)
    split.add_argument('--output', required=True, type=Path)

    fixed = sub.add_parser('fixed')
    fixed.add_argument('--metadata', required=True, type=Path)
    fixed.add_argument('--train', required=True, type=Path)
    fixed.add_argument('--val', required=True, type=Path)
    fixed.add_argument('--test', required=True, type=Path)
    fixed.add_argument('--output', required=True, type=Path)
    field_arguments(fixed)
    return parser.parse_args()


def main():
    args = arguments()
    if args.command == 'split':
        make_splits(args.processed, args.output)
        return
    metadata, interactions = schemas(args)
    if args.command == 'raw':
        prepare_raw(
            args.metadata,
            args.interactions,
            args.output,
            metadata,
            interactions,
            min_rating=args.min_rating,
            min_user=args.min_user,
            min_item=args.min_item,
        )
    else:
        import_splits(args.metadata, args.train, args.val, args.test,
                      args.output, metadata, interactions)


if __name__ == '__main__':
    main()
