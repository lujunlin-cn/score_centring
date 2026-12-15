"""Real Gloo workers with injected rank failure, identity mismatch and retry."""
from datetime import timedelta
from pathlib import Path
import tempfile
import unittest

import torch
import torch.distributed as dist

from checkpoints import Checkpoints
from paired_io import PairedIO
from policy_storage import Policy


def _state(rank, value):
    arms = {}
    for arm in ('A', 'B'):
        weight = torch.nn.Parameter(torch.full((rank + 2,), float(value)))
        arms[arm] = ({f'part{rank}': weight}, torch.optim.SGD([weight], lr=.01))
    return arms


def _run(rank, folder):
    dist.init_process_group('gloo', store=dist.FileStore(str(Path(folder) / 'rendezvous'), 2),
                            rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        test = unittest.TestCase()
        policy = Policy('14B', 'smoke-distributed', 1, 'f'*64, (2,), 2, 5, 0)
        store = Checkpoints(Path(folder) / 'shared', policy)
        io = PairedIO(store, dist.group.WORLD)
        arms = _state(rank, rank+1)
        test.assertIsNone(io.restore(arms))
        state = torch.get_rng_state()
        io.save(1, dict(step=1, groups=[1]), arms, state)
        with test.assertRaisesRegex(RuntimeError, 'Rank 1'):
            io.save(2, dict(step=2, groups=[2]), arms if rank == 0 else {'A': arms['A']}, state)
        with test.assertRaisesRegex(RuntimeError, 'identity mismatch'):
            io.save(2, dict(step=2, groups=[rank]), arms, state)
        test.assertFalse(store.folder(2).exists())
        fresh = _state(rank, 0)
        loaded = io.restore(fresh)
        test.assertEqual(loaded['step'], 1)
        for arm in fresh:
            test.assertTrue(torch.equal(loaded['rng_states'][arm], state))
            test.assertTrue(torch.all(fresh[arm][0][f'part{rank}'] == rank + 1))
        io.save(2, dict(step=2, groups=[2]), fresh, state)
        test.assertEqual(io.restore(fresh)['step'], 2)
        with test.assertRaisesRegex(RuntimeError, 'Invalid step number'):
            io.save(3, dict(step=3, groups=[3]), arms, state)
    finally:
        dist.destroy_process_group()


class DistributedCheckpointTest(unittest.TestCase):
    def test_local(self):
        with tempfile.TemporaryDirectory() as root:
            policy = Policy('1.7B', 'smoke-local', 1, 'e'*64, (1,), 1, 2, 0)
            io = PairedIO(Checkpoints(root, policy))
            io.save(1, dict(step=1, groups=[1]), _state(0, 1), torch.get_rng_state())
            self.assertEqual(io.restore(_state(0, 0))['step'], 1)

    def test_two_workers(self):
        with tempfile.TemporaryDirectory() as root:
            torch.multiprocessing.spawn(_run, args=(root,), nprocs=2, join=True)
