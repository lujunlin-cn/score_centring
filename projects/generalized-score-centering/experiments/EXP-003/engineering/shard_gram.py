"""Stream EXP-002 v1.1 score Gram matrices over disjoint parameter shards.

The caller supplies a canonical, unpadded layout of unique parameters and a
shared group_id binding layout, checkpoint and ordered response identities.
Each block is (global_offset, centered, raw). Arrays contain eight ordered
rows and one column per coordinate. For ordinary groups pass raw=None.
Only CPU tiles and a small FP64 matrix are needed on each rank.
"""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np


BLOCK = 262144  # Same upper bound per dot product as gram11.gram_matrix.


@dataclass(frozen=True)
class GramShard:
    start: int
    stop: int
    identity: bytes
    matrix: np.ndarray


def _check_block(values):
    if (not isinstance(values, np.ndarray) or values.ndim != 2
            or values.shape[0] != 8 or values.shape[1] == 0
            or values.dtype not in (np.float32, np.float64)):
        raise ValueError('Expected 8 nonempty FP32 or FP64 gradient rows')


def gram_shard(blocks, *, start, stop, group_id, detailed=False):
    """Reduce a contiguous, single-pass stream in ascending parameter order."""
    if type(start) is not int or type(stop) is not int or not 0 <= start < stop:
        raise ValueError('Expected a nonempty half-open parameter range')
    if not isinstance(group_id, str) or not group_id or type(detailed) is not bool:
        raise ValueError('Missing group identity or invalid diagnostic mode')
    rows = 16 if detailed else 8
    matrix = np.zeros((rows, rows), dtype=np.float64)
    cursor = start
    for offset, centered, raw in blocks:
        _check_block(centered)
        width = centered.shape[1]
        if type(offset) is not int or offset != cursor or offset + width > stop:
            raise ValueError('Unexpected parameter block offset or width')
        if detailed:
            _check_block(raw)
            if raw.shape != centered.shape:
                raise ValueError('Raw and SC layouts differ')
        elif raw is not None:
            raise ValueError('Raw scores require detailed mode')
        for begin in range(0, width, BLOCK):
            tile = slice(begin, begin + BLOCK)
            sc = np.ascontiguousarray(centered[:, tile], dtype=np.float64)
            if not np.isfinite(sc).all():
                raise ValueError('Nonfinite SC gradient')
            # Keep the SC GEMM identical for ordinary and detailed groups.
            matrix[:8, :8] += sc @ sc.T
            if detailed:
                ordinary = np.ascontiguousarray(raw[:, tile], dtype=np.float64)
                if not np.isfinite(ordinary).all():
                    raise ValueError('Nonfinite raw gradient')
                matrix[:8, 8:] += sc @ ordinary.T
                matrix[8:, 8:] += ordinary @ ordinary.T
        cursor += width
    if cursor != stop or not np.isfinite(matrix).all():
        raise ValueError('Incomplete or nonfinite Gram shard')
    if detailed:
        matrix[8:, :8] = matrix[:8, 8:].T
    return GramShard(start, stop, sha256(group_id.encode()).digest(), matrix)


def merge_grams(shards, *, numel):
    """Merge in coordinate order, independent of arrival order or rank numbering."""
    parts = sorted(shards, key=lambda part: part.start)
    if not parts or type(numel) is not int or numel <= 0:
        raise ValueError('Expected the full parameter count and at least one shard')
    shape = parts[0].matrix.shape
    if shape not in ((8, 8), (16, 16)):
        raise ValueError('Unexpected Gram dimensions')
    joint = np.zeros(shape, dtype=np.float64)
    cursor = 0
    for part in parts:
        if (part.start != cursor or part.stop <= cursor or part.stop > numel
                or part.identity != parts[0].identity):
            raise ValueError('Overlapping, missing or mismatched parameter shards')
        matrix = part.matrix
        if (matrix.shape != shape or matrix.dtype != np.float64
                or not np.isfinite(matrix).all() or not np.array_equal(matrix, matrix.T)):
            raise ValueError('Invalid partial Gram')
        joint += matrix
        cursor = part.stop
    if cursor != numel or not np.isfinite(joint).all() or (joint.diagonal() <= 0).any():
        raise ValueError('Incomplete parameter coverage or invalid sequence gradient')
    # Use the normalized joint PSD check from stats11.check_gram. Raw/SC
    # pairs can be nearly collinear even when both matrices alone look valid.
    norms = np.sqrt(joint.diagonal())
    corr = joint / np.outer(norms, norms)
    if not np.isfinite(corr).all() or np.linalg.eigvalsh(corr)[0] < -1e-11 * shape[0]:
        raise ValueError('Inconsistent joint Gram matrix')
    detailed = shape == (16, 16)
    return dict(gram=joint[:8, :8].tolist(),
                raw_gram=joint[8:, 8:].tolist() if detailed else None,
                cross_gram=joint[:8, 8:].tolist() if detailed else None)


# A fixed wire size lets all ranks report errors even if local modes differ.
_PACKET = np.dtype([('start', '<i8'), ('stop', '<i8'), ('numel', '<i8'), ('rows', '<i8'),
                    ('identity', 'u1', 32), ('matrix', '<f8', (16, 16))])


def distributed_gram(blocks, *, start, stop, numel, group_id, detailed=False, group=None):
    """One shard per rank. Pass a CPU Gloo group alongside the NPU training group."""
    import torch
    import torch.distributed as dist

    if dist.get_backend(group) != 'gloo':
        raise ValueError('Expected a Gloo process group for host Gram reduction')
    packet = np.zeros(1, dtype=_PACKET)
    failure = None
    try:
        if type(numel) is not int or not 0 < numel <= 2**63 - 1:
            raise ValueError('Expected a positive parameter count')
        local = gram_shard(blocks, start=start, stop=stop, group_id=group_id, detailed=detailed)
        rows = local.matrix.shape[0]
        packet['start'], packet['stop'], packet['numel'] = start, stop, numel
        packet['identity'][0] = np.frombuffer(local.identity, dtype=np.uint8)
        packet['matrix'][0, :rows, :rows] = local.matrix
        packet['rows'] = rows
    except Exception as exc:
        # Send the zero-row failure flag so the other ranks can leave all_gather.
        failure = exc
    message = torch.from_numpy(packet.view(np.uint8))
    received = [torch.empty_like(message) for _ in range(dist.get_world_size(group))]
    dist.all_gather(received, message, group=group)
    shards = []
    for rank, tensor in enumerate(received):
        item = tensor.numpy().view(_PACKET)[0]
        count = int(item['rows'])
        if count not in (8, 16) or item['numel'] != numel:
            raise ValueError(f'Failed Gram or mismatched parameter count at rank {rank}') from failure
        shards.append(GramShard(int(item['start']), int(item['stop']), item['identity'].tobytes(),
                                item['matrix'][:count, :count]))
    return merge_grams(shards, numel=numel)
