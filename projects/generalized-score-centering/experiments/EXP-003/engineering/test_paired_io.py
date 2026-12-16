"""Real Gloo workers with injected rank failure, identity mismatch and retry."""
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist

from checkpoints import Checkpoints
from paired_io import PairedIO
from policy_storage import Policy


def _state(rank, value, names=('A', 'B')):
    arms = {}
    for arm in names:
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


def _run_split(rank, folder):
    torch.set_num_threads(1)
    size = 8
    dist.init_process_group('gloo', store=dist.FileStore(str(Path(folder) / 'split'), size),
                            rank=rank, world_size=size, timeout=timedelta(seconds=90))
    try:
        test = unittest.TestCase()
        root = Path(folder) / 'shared'
        policy = Policy('14B', 'smoke-split', 1, 'd'*64, (2,), 4, 14, 0)
        group = dist.group.WORLD
        store = Checkpoints(root, policy)
        with test.assertRaisesRegex(RuntimeError, 'identity mismatch'):
            PairedIO(store, group, split_arms=rank != 7)
        io = PairedIO(store, group, split_arms=True)
        arm = 'A' if rank < 4 else 'B'
        shard = rank % 4
        test.assertEqual((io.local_arms, io.shard_rank), ((arm,), shard))
        arms = _state(shard, rank+1, [arm])
        state = torch.Generator().manual_seed(rank+31).get_state()
        first = dict(step=1, groups=[dict(q='same', rewards=[0, 1])])
        second = dict(step=2, groups=[dict(q='next', rewards=[1, 0])])

        # A configuration mismatch must also fail on an empty checkpoint root.
        other = replace(policy, seed=2) if rank == 7 else policy
        with test.assertRaisesRegex(RuntimeError, 'identity mismatch'):
            PairedIO(Checkpoints(root, other), group, split_arms=True).restore(arms)
        test.assertIsNone(io.restore(arms))
        with test.assertRaisesRegex(RuntimeError, 'identity mismatch'):
            if rank == 2:
                io.restore(arms)
            else:
                io.save(1, first, arms, state)
        test.assertFalse(store.folder(1).exists())
        committed = io.save(1, first, arms, state)
        test.assertEqual(sorted(p.name for p in committed.glob('*.pt')), store.shards)

        with test.assertRaisesRegex(RuntimeError, 'identity mismatch'):
            io.save(2, dict(step=2, groups=['different']) if rank == 4 else second, arms, state)
        with test.assertRaisesRegex(RuntimeError, 'Rank 5'):
            io.save(2, second, {'A': arms[arm]} if rank == 5 else arms, state)
        # A real writer rejection after staging must leave no partial commit.
        with test.assertRaisesRegex(RuntimeError, 'Rank 7'):
            io.save(2, second, arms, None if rank == 7 else state)
        test.assertFalse(store.folder(2).exists())

        with patch('paired_io.read', return_value=second if rank == 3 else first):
            with test.assertRaisesRegex(RuntimeError, 'identity mismatch'):
                io.restore(arms)
        invalid = _state(shard, 0, [arm])
        if rank == 6:
            invalid[arm][1].param_groups[0]['lr'] = .02
        with test.assertRaisesRegex(RuntimeError, 'Rank 6'):
            io.restore(invalid)
        fresh = _state(shard, 0, [arm])
        restored = io.restore(fresh)
        test.assertEqual(restored['trace'], first)
        test.assertEqual(set(restored['rng_states']), {arm})
        test.assertTrue(torch.equal(restored['rng_states'][arm], state))
        test.assertTrue(torch.all(fresh[arm][0][f'part{shard}'] == rank+1))
        io.save(2, second, fresh, state)
        test.assertEqual(io.restore(fresh)['trace'], second)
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

    def test_split_requires_both_arms(self):
        with tempfile.TemporaryDirectory() as root:
            policy = Policy('14B', 'smoke-single', 1, 'e'*64, (1,), 1, 2, 0)
            with self.assertRaisesRegex(ValueError, 'Process count'):
                PairedIO(Checkpoints(root, policy), split_arms=True)

    def test_split_eight_workers(self):
        with tempfile.TemporaryDirectory() as root:
            torch.multiprocessing.spawn(_run_split, args=(root,), nprocs=8, join=True)
