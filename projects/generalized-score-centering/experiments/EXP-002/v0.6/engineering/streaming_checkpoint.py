"""Write the original torch.save archive once, digest the exact emitted bytes, and publish atomically."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import shutil
import time


class DigestWriter:
    """Serialize SHA-256 updates in write order, overlapping only the blocking file write."""
    def __init__(self, stream, pool=None):
        self.stream = stream
        self.pool = pool
        self.digest = hashlib.sha256()
        self.size = 0
        self.calls = 0
        self.write_s = 0.
        self.wait_s = 0.
        self.failed = False

    def write(self, data):
        if self.failed:
            raise OSError('Archive writer has already failed')
        view = memoryview(data).cast('B')
        self.failed = True
        future = None
        # PyTorch owns the backing storage. Do not let a hash task outlive this
        # write callback, even if a short write or filesystem failure occurs.
        if self.pool is not None and len(view) >= 1 << 20:
            future = self.pool.submit(self.digest.update, view)
        start = time.monotonic()
        offset = 0
        try:
            while offset < len(view):
                written = self.stream.write(view[offset:])
                if not written or not 0 < written <= len(view)-offset:
                    raise OSError('Incomplete checkpoint write')
                offset += written
        finally:
            self.write_s += time.monotonic()-start
            start = time.monotonic()
            if future is not None:
                future.result()
            else:
                self.digest.update(view)
            self.wait_s += time.monotonic()-start
        self.calls += 1
        self.size += offset
        self.failed = False
        return offset

    def flush(self):
        self.stream.flush()


def publish_exclusive(pending, path):
    """Atomic no-clobber publication with a same-directory pending file."""
    if os.name == 'nt':
        pending.rename(path)
        return 'windows_rename'
    import ctypes
    import errno
    libc = ctypes.CDLL(None, use_errno=True)
    if hasattr(libc, 'renameat2'):
        # AT_FDCWD=-100, RENAME_NOREPLACE=1. A competitor cannot be overwritten.
        if libc.renameat2(-100, os.fsencode(pending), -100, os.fsencode(path), 1) == 0:
            return 'renameat2_noreplace'
        error = ctypes.get_errno()
        if error not in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP):
            raise OSError(error, os.strerror(error), str(path))
    # Publish a second name for the same completed inode. Only the scratch
    # name created by this invocation is removed, after successful publication.
    os.link(pending, path)
    pending.unlink()
    return 'hard_link_noreplace'


def save_state(path, state, *, parallel=True, metrics=None):
    """Same torch.save file-object format. Keep any failed .pending evidence intact."""
    import torch
    path = Path(path)
    pending = path.with_suffix('.pt.pending')
    if os.path.lexists(path):
        raise FileExistsError(path)
    required = sum(p.numel()*p.element_size() for p in state['master'].values())
    if shutil.disk_usage(path.parent).free < required + 2**26:
        raise RuntimeError('Insufficient checkpoint space')
    started = time.monotonic()
    with pending.open('xb') as stream, ThreadPoolExecutor(max_workers=1) as pool:
        writer = DigestWriter(stream, pool if parallel else None)
        torch.save(state, writer)
        writer.flush()
        serialized = time.monotonic()
        os.fsync(stream.fileno())
        if writer.failed or writer.size != os.fstat(stream.fileno()).st_size:
            raise OSError('Checkpoint byte count mismatch')
        checksum = writer.digest.hexdigest()
    closed = time.monotonic()
    publication = publish_exclusive(pending, path)
    ended = time.monotonic()
    if metrics is not None:
        metrics.update(bytes=writer.size, calls=writer.calls, parallel=parallel, write_s=writer.write_s,
                       hash_nonoverlap_s=writer.wait_s, serialization_write_and_hash_s=serialized-started,
                       fsync_and_close_s=closed-serialized, publish_s=ended-closed, save_s=ended-started,
                       publication=publication, sha256=checksum)
    return checksum


def save(learner, path, metadata, *, parallel=True, metrics=None):
    state = dict(master={key: parameter.detach() for key, parameter in learner.master.items()},
                 optimizer=learner.optimizer.state_dict(), metadata=metadata)
    return save_state(path, state, parallel=parallel, metrics=metrics)
