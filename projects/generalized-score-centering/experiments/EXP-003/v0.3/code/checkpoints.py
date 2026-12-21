"""Atomic paired checkpoints for new EXP-003 runs. Only the coordinator mutates history."""
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import stat
import uuid

from policy_storage import PARAMETERS, Policy


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def file_hash(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def sync_dir(path):
    if os.name == 'posix':
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def read(path):
    return json.loads(path.read_bytes())


def publish(path, data):
    """Publish under the coordinator lock, allowing exact retries only."""
    raw = encoded(data)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f'Conflicting receipt: {path}')
        return
    tmp = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    with tmp.open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.rename(path)
    sync_dir(path.parent)


@contextmanager
def writer(root):
    # Serialize reservations across all seeds sharing this storage root, including I/O.
    with (root / 'writer.lock').open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def regular(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(f'Expected an independent regular file: {path}')
    return info.st_size


def verify(file, record):
    if regular(file) != record['bytes'] or file_hash(file) != record['sha256']:
        raise ValueError(f'Corrupt file: {file}')


def shard_layout(folder, policy):
    from learner_state import layout_rank
    layouts = {}
    for arm in ('A', 'B'):
        seen = set()
        layout = []
        count = 0
        for rank in range(policy.ranks):
            path = folder / f'{arm}_{rank:03d}.pt'
            regular(path)
            tensors = layout_rank(path, arm, rank)
            if not tensors or seen.intersection(tensors):
                raise ValueError('Empty or overlapping parameter partition')
            layout.append(list(tensors.items()))
            seen.update(tensors)
            count += sum(math.prod(shape) for shape in tensors.values())
        if count != policy.parameters:
            raise ValueError(f'Incomplete parameters for {arm}: {count} != {policy.parameters}')
        layouts[arm] = layout
    if layouts['A'] != layouts['B']:
        raise ValueError('A/B parameter partitions disagree')
    return digest(layouts['A'])


def binding(policy, step, previous, trace_sha256):
    return digest([policy.identity(), step, previous, trace_sha256])


class Checkpoints:
    def __init__(self, root, policy: Policy, *, hash_workers=1):
        if type(hash_workers) is not int or not 1 <= hash_workers <= 8:
            raise ValueError('Expected 1 to 8 checkpoint hash workers')
        self.hash_workers = hash_workers
        self.root = Path(root).resolve()
        self.policy = policy
        self.case = self.root / policy.model / policy.run_id / 'seeds' / str(policy.seed)
        self.steps = self.case / 'steps'
        self.shards = [f'{arm}_{r:03d}.pt' for arm in ('A', 'B') for r in range(policy.ranks)]

    def folder(self, step):
        return self.steps / f'{step:06d}'

    def _require_training_root(self):
        if (self.case.resolve() != self.case or (self.case / 'archive_verified.json').exists()
                or any(self.steps.glob('*/archive_receipt.json')) or (self.root / 'archive_root.json').exists()):
            raise ValueError('Archive or redirected path cannot be used for training')

    def _init(self):
        self.steps.mkdir(parents=True, exist_ok=True)
        if self.steps.resolve() != self.steps:
            raise ValueError('Expected a dedicated storage directory')
        config = self.case / 'policy.json'
        if not config.exists() and any(self.steps.iterdir()):
            raise ValueError('Lost policy for existing checkpoints')
        publish(config, self.policy.identity())

    def _history(self, *, repair=True):
        """Every trace remains readable. Only explicitly retired payloads may be absent."""
        if self.steps.resolve() != self.steps or read(self.case / 'policy.json') != self.policy.identity():
            raise ValueError('Changed checkpoint policy')
        previous = digest(self.policy.identity())
        rows = []
        for step, folder in enumerate(sorted(self.steps.iterdir()), 1):
            if folder != self.folder(step) or folder.resolve() != folder:
                raise ValueError('Gap or redirected checkpoint directory')
            manifest = read(folder / 'manifest.json')
            if (manifest['step'] != step or manifest['previous'] != previous
                    or any(manifest[k] != v for k, v in self.policy.identity().items())
                    or (rows and rows[0]['layout_sha256'] != manifest['layout_sha256'])
                    or [item['path'] for item in manifest['files']] != ['trace.json', *self.shards]):
                raise ValueError('Broken paired history')
            expected = binding(self.policy, step, previous, manifest['files'][0]['sha256'])
            if manifest['binding'] != expected or read(folder / 'binding.json') != expected:
                raise ValueError('Checkpoint does not match its trace, execution or parent')
            previous = digest(manifest)
            if read(folder / 'seal.json') != previous or file_hash(folder / 'manifest.json') != previous:
                raise ValueError('Invalid step seal')
            verify(folder / 'trace.json', manifest['files'][0])
            rows.append(manifest)
        if len(rows) > self.policy.milestones[-1]:
            raise ValueError('Step exceeds configured terminal step')
        # A second per-step receipt catches a missing suffix after publication.
        heads = sorted(self.case.glob('head_*.json'))
        for i, head in enumerate(heads, 1):
            if i > len(rows) or head.name != f'head_{i:06d}.json' or read(head) != digest(rows[i-1]):
                raise ValueError('Lost or changed committed step')
        if len(heads) < len(rows):
            if not repair or len(heads) + 1 != len(rows):
                raise ValueError('Missing checkpoint receipts')
            self._check_weights(rows[-1])
            publish(self.case / f'head_{len(rows):06d}.json', previous)
        return rows

    def _hashes(self, folder, names):
        def describe(name):
            path = folder / name
            return dict(path=name, bytes=regular(path), sha256=file_hash(path))

        if self.hash_workers == 1:
            return [describe(name) for name in names]
        # map retains the manifest order. Only the coordinator publishes the seal.
        with ThreadPoolExecutor(self.hash_workers) as readers:
            return list(readers.map(describe, names))

    def _check_weights(self, row):
        folder = self.folder(row['step'])
        entries = row['files'][1:]
        if self.hash_workers == 1:
            for entry in entries:
                verify(folder / entry['path'], entry)
        else:
            actual = self._hashes(folder, self.shards)
            for item, entry in zip(actual, entries, strict=True):
                if item != entry:
                    raise ValueError(f"Corrupt file: {folder / item['path']}")
        return folder

    def _collect(self, rows):
        closed = self.case / 'closed.json'
        done = closed.exists()
        if done:
            record = read(closed)
            if (record.get('action') != 'close_after_archive' or record.get('receipt_sha256') != digest(record.get('proof'))):
                raise ValueError('Invalid training closure record')
            self._validate_closure(rows, record['proof'])
        if not done and len(rows) >= 3:
            old_step = len(rows) - 2
            if old_step not in self.policy.milestones and not (self.folder(old_step) / 'retired.json').exists():
                # Confirm the other rolling fallback before releasing the oldest pair.
                self._check_weights(rows[-2])
        for row in rows:
            step = row['step']
            folder = self.folder(step)
            keep = step == len(rows) if done else (step >= len(rows)-1 or step in self.policy.milestones)
            retirement = folder / 'retired.json'
            if keep:
                if retirement.exists():
                    raise ValueError('Protected pair was retired')
                for entry in row['files'][1:]:
                    if regular(folder / entry['path']) != entry['bytes']:
                        raise ValueError('Invalid active shard')
            else:
                if retirement.exists():
                    if read(retirement) != {'manifest_sha256': digest(row)}:
                        raise ValueError('Changed retirement receipt')
                    if not any(folder.glob('*.pt')):
                        continue
                # Journal before unlink. A restart can finish interrupted retirement safely.
                if not retirement.exists():
                    # The new head has just been hashed in stage or recover.
                    # Preserve any evidence of an already missing payload.
                    for entry in row['files'][1:]:
                        if regular(folder / entry['path']) != entry['bytes']:
                            raise ValueError('Incomplete pair before retirement')
                publish(retirement, {'manifest_sha256': digest(row)})
                for name in self.shards:
                    (folder / name).unlink(missing_ok=True)
                sync_dir(folder)

    def _pending(self):
        # A process may die half-way through torch.save. Only discard our own
        # unpublished shards, under the lock; keep unrelated files untouched.
        for pending in self.case.glob('pending_*'):
            if len(pending.name) != 40 or not all(c in '0123456789abcdef' for c in pending.name[8:]):
                raise ValueError('Unknown pending directory')
            if pending.resolve() != pending:
                raise ValueError('Redirected staging directory')
            for file in pending.iterdir():
                if file.name not in [*self.shards, 'manifest.json', 'seal.json', 'trace.json', 'binding.json']:
                    if not (file.name.startswith('.') and file.name.endswith('.tmp')):
                        raise ValueError(f'Unknown staging file: {file.name}')
                # A crash just after link() can leave two names for the same staged file.
                if not stat.S_ISREG(file.lstat().st_mode):
                    raise ValueError('Invalid staging file')
                file.unlink()
            pending.rmdir()
        return self.case / f'pending_{uuid.uuid4().hex}'

    @contextmanager
    def stage(self, step, trace):
        """Yield a fresh staging directory. Join all rank writers before returning."""
        if type(step) is not int or not 1 <= step <= self.policy.milestones[-1]:
            raise ValueError('Invalid step number')
        if not isinstance(trace, dict) or trace.get('step') != step or not trace.get('groups'):
            raise ValueError('Expected the current step and shared group records')
        if not isinstance(trace['groups'], list):
            raise ValueError('Expected a shared rollout and RNG record')
        self._require_training_root()
        self.root.mkdir(parents=True, exist_ok=True)
        with writer(self.root):
            self._init()
            rows = self._history()
            if len(rows) + 1 != step:
                raise ValueError('Expected the next uncommitted step')
            if rows and any(not (self.folder(row['step']) / 'retired.json').exists()
                            for row in rows[:-2] if row['step'] not in self.policy.milestones):
                self._check_weights(rows[-1])
            self._collect(rows)
            pending = self._pending()
            required = self.policy.write_budget + self.policy.reserve_bytes
            if shutil.disk_usage(self.root).free < required:
                raise OSError(f'Checkpoint and reserve require {required} free bytes')
            pending.mkdir()
            previous = digest(rows[-1] if rows else self.policy.identity())
            context = binding(self.policy, step, previous, digest(trace))
            publish(pending / 'trace.json', trace)
            publish(pending / 'binding.json', context)
            yield pending
            if set(p.name for p in pending.iterdir()) != {'trace.json', 'binding.json', *self.shards}:
                raise ValueError('Missing or unexpected rank files')
            if (read(pending / 'binding.json') != context
                    or binding(self.policy, step, previous, file_hash(pending / 'trace.json')) != context):
                raise ValueError('Rollout changed during commit')
            layout = shard_layout(pending, self.policy)
            if rows:
                if rows[0]['layout_sha256'] != layout:
                    raise ValueError('Changed partition layout')
            elif self.policy.parameters == PARAMETERS[self.policy.model]:
                from model_layout import inspect_layout
                expected = inspect_layout(self.policy.model, self.policy.ranks)
                if layout != expected['layout_sha256']:
                    raise ValueError('Partition differs from the unique Qwen3 named parameters')
            files = self._hashes(pending, ['trace.json', *self.shards])
            if sum(item['bytes'] for item in files) > self.policy.write_budget:
                raise ValueError('Exceeded checkpoint budget')
            if shutil.disk_usage(self.root).free < self.policy.reserve_bytes:
                raise OSError('Disk reserve reached during save')
            row = dict(self.policy.identity(), step=step, previous=previous, files=files,
                       layout_sha256=layout, binding=context)
            publish(pending / 'manifest.json', row)
            publish(pending / 'seal.json', digest(row))
            pending.rename(self.folder(step))
            sync_dir(self.steps)
            sync_dir(self.case)
            publish(self.case / f'head_{step:06d}.json', digest(row))
            self._collect(rows + [row])

    def recover(self):
        """Return the latest verified step directory, or None on a fresh run."""
        self._require_training_root()
        self.root.mkdir(parents=True, exist_ok=True)
        with writer(self.root):
            self._init()
            rows = self._history()
            self._pending()
            if not rows:
                return None
            folder = self._check_weights(rows[-1])
            self._collect(rows)
            return folder

    def _proof(self, rows):
        if len(rows) != self.policy.milestones[-1]:
            raise ValueError('Only completed seed histories may be archived')
        return dict(policy=self.policy.identity(), final_sha256=digest(rows[-1]),
                    archived=[digest(rows[s-1]) for s in self.policy.milestones])

    def verify_archive(self):
        """Read the entire Windows history and all retained weights, without modifying them."""
        rows = self._history(repair=False)
        proof = self._proof(rows)
        for step in self.policy.milestones:
            row = rows[step-1]
            folder = self._check_weights(row)
            receipt = read(folder / 'archive_receipt.json')
            if (receipt['manifest_sha256'] != digest(row)
                    or any(receipt[k] != row[k] for k in ('model', 'run_id', 'seed', 'step', 'files'))):
                raise ValueError('Archive receipt does not belong to this step')
        return proof

    def attest_archive(self):
        proof = self.verify_archive()
        marker = self.case / 'archive_verified.json'
        if marker.exists():
            self._validate_closure(self._history(repair=False), read(marker))
        else:
            publish(marker, dict(proof, verified_utc=datetime.now(timezone.utc).isoformat(),
                                 destination=str(self.case)))
        return marker

    def _validate_closure(self, rows, proof):
        if (any(proof.get(k) != value for k, value in self._proof(rows).items())
                or not proof.get('destination') or not proof.get('verified_utc')):
            raise ValueError('Expected a complete Windows verification for this exact seed')

    def close_after_archive(self, receipt, trusted_sha256):
        """Explicit offload after diagnostics. Supply the digest from the trusted Windows run."""
        self._require_training_root()
        raw = Path(receipt).read_bytes()
        if hashlib.sha256(raw).hexdigest() != trusted_sha256:
            raise ValueError('Mismatch with the Windows verification digest')
        with writer(self.root):
            rows = self._history()
            proof = json.loads(raw)
            self._validate_closure(rows, proof)
            self._check_weights(rows[-1])
            if digest(proof) != trusted_sha256 or Path(proof['destination']).resolve() == self.case:
                raise ValueError('Expected a distinct verified Windows archive')
            publish(self.case / 'closed.json', dict(action='close_after_archive',
                                                    proof=proof, receipt_sha256=trusted_sha256))
            self._collect(rows)
