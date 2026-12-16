"""Disk policy, interrupted publication and recovery on a real temporary filesystem."""
from dataclasses import replace
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import torch

from checkpoints import Checkpoints, file_hash, read
from learner_state import load_rank, save_rank
from policy_storage import Policy
from prepare import archive_seed


def shard(name, value):
    parameter = torch.nn.Parameter(torch.full((3,), float(value)))
    return {name: parameter}, torch.optim.SGD([parameter], lr=.01)


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.policy = Policy('14B', 'smoke-test', 11, '1' * 64, (2, 5), 2, 6, 0)
        self.store = Checkpoints(self.base / 'remote', self.policy)
        self.local = self.base / 'windows'

    def commit(self, step, *, overlap=False, interrupt=False):
        trace = dict(step=step, groups=[dict(ids=[step])])
        with self.store.stage(step, trace) as folder:
            for arm in ('A', 'B'):
                for rank in range(2):
                    name = 'x' if overlap else f'weight_{rank}'
                    save_rank(folder, arm, rank, *shard(name, step), rng_state=torch.get_rng_state())
                    if interrupt:
                        raise InterruptedError('Stopped during first rank')

    def finish(self):
        for step in range(1, 6):
            self.commit(step)

    def test_parallel_hashes_match_serial_and_reject_corruption(self):
        serial = self.store
        self.store = Checkpoints(serial.root, self.policy, hash_workers=4)
        self.finish()
        recovered = self.store.recover()
        self.assertEqual(serial.recover(), recovered)
        manifest = read(recovered / 'manifest.json')
        self.assertEqual(manifest['files'], serial._hashes(recovered, ['trace.json', *serial.shards]))
        with (recovered / 'B_001.pt').open('r+b') as file:
            file.write(b'bad')
        with self.assertRaisesRegex(ValueError, 'Corrupt file'):
            self.store.recover()
        for count in (0, True, 9):
            with self.assertRaisesRegex(ValueError, 'hash workers'):
                Checkpoints(serial.root, self.policy, hash_workers=count)

    def test_interrupt_and_retry(self):
        self.assertIsNone(self.store.recover())
        self.commit(1)
        with self.assertRaises(InterruptedError):
            self.commit(2, interrupt=True)
        self.assertEqual(self.store.recover(), self.store.folder(1))
        self.commit(2)
        self.assertEqual(self.store.recover(), self.store.folder(2))
        with self.assertRaises(ValueError):
            self.commit(2)
        with self.assertRaises(ValueError):
            self.commit(4)

    def test_missing_rank_and_overlap(self):
        with self.assertRaisesRegex(ValueError, 'rank files'):
            with self.store.stage(1, dict(step=1, groups=[1])):
                pass
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            self.commit(1, overlap=True)
        self.assertIsNone(self.store.recover())

    def test_capacity_before_and_during_write(self):
        self.commit(1)
        disk = shutil.disk_usage(self.base)
        low = disk._replace(free=1)
        with patch('checkpoints.shutil.disk_usage', return_value=low), self.assertRaises(OSError):
            self.commit(2)
        second = Checkpoints(self.base / 'other', replace(self.policy, reserve_bytes=10))
        with patch.object(self, 'store', second), patch('checkpoints.shutil.disk_usage', side_effect=[
                disk._replace(free=10**9), low]), self.assertRaises(OSError):
            self.commit(1)
        self.assertIsNone(second.recover())
        self.assertEqual(self.store.recover(), self.store.folder(1))

    def test_rename_before_witness_and_missing_head(self):
        import checkpoints
        publish = checkpoints.publish

        def crash(path, data):
            if path.name == 'head_000002.json':
                raise InterruptedError
            publish(path, data)

        self.commit(1)
        with patch('checkpoints.publish', side_effect=crash), self.assertRaises(InterruptedError):
            self.commit(2)
        self.assertEqual(self.store.recover(), self.store.folder(2))
        self.assertTrue((self.store.case / 'head_000002.json').exists())
        self.store.folder(2).rename(self.store.case / 'lost')
        with self.assertRaisesRegex(ValueError, 'Lost or changed'):
            self.store.recover()

    def test_reject_changed_trace_or_config(self):
        self.finish()
        with self.assertRaises(ValueError):
            Checkpoints(self.store.root, replace(self.policy, execution_sha256='4'*64)).recover()
        (self.store.folder(1) / 'trace.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'Corrupt'):
            self.store.recover()

    def test_reject_wrong_step_payload(self):
        self.commit(1)
        with self.assertRaises(ValueError):
            with self.store.stage(2, dict(step=2, groups=[1])) as folder:
                for name in self.store.shards:
                    shutil.copyfile(self.store.folder(1) / name, folder / name)
        self.assertEqual(self.store.recover(), self.store.folder(1))

    def test_retirement_interruption(self):
        self.commit(1)
        self.commit(2)
        unlink = Path.unlink
        target = self.store.folder(1) / 'B_000.pt'

        def crash(path, *args, **kw):
            if path == target:
                raise InterruptedError
            return unlink(path, *args, **kw)

        with patch.object(Path, 'unlink', crash), self.assertRaises(InterruptedError):
            self.commit(3)
        self.assertEqual(self.store.recover(), self.store.folder(3))
        self.assertFalse(target.exists())
        self.assertTrue((self.store.folder(1) / 'trace.json').exists())

    def test_bit_flip_protects_fallback(self):
        self.commit(1)
        self.commit(2)
        path = self.store.folder(2) / 'A_001.pt'
        raw = path.read_bytes()
        path.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
        with self.assertRaisesRegex(ValueError, 'Corrupt'):
            self.commit(3)
        self.assertTrue((self.store.folder(1) / 'A_000.pt').exists())

    def test_archive_verify_and_close(self):
        self.finish()
        self.assertEqual([len(list(self.store.folder(i).glob('*.pt'))) for i in range(1, 6)], [0,4,0,4,4])
        marker = archive_seed(self.store.root, self.local, self.policy)
        self.assertEqual(marker, archive_seed(self.store.root, self.local, self.policy))
        with self.assertRaises(ValueError):
            self.store.close_after_archive(marker, '0' * 64)
        self.assertTrue((self.store.folder(2) / 'A_000.pt').exists())
        self.store.close_after_archive(marker, file_hash(marker))
        self.store.close_after_archive(marker, file_hash(marker))
        self.assertEqual(len(list(self.store.steps.rglob('*.pt'))), 4)
        self.assertEqual(self.store.recover(), self.store.folder(5))
        backup = Checkpoints(self.local, self.policy)
        backup.verify_archive()
        params, optim = shard('weight_0', 0)
        load_rank(backup.folder(2), 'A', 0, params, optim)
        self.assertEqual(params['weight_0'].tolist(), [2.] * 3)
        (backup.folder(2) / 'A_000.pt').write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError, 'Corrupt'):
            backup.attest_archive()

    def test_archive_is_never_a_training_root(self):
        self.finish()
        marker = archive_seed(self.store.root, self.local, self.policy)
        backup = Checkpoints(self.local, self.policy)

        def snapshot():
            return {path: file_hash(path) for path in self.local.rglob('*') if path.is_file()}

        before = snapshot()
        with self.assertRaisesRegex(ValueError, 'Archive'):
            backup.close_after_archive(marker, file_hash(marker))
        with self.assertRaisesRegex(ValueError, 'Archive'):
            backup.recover()
        with self.assertRaisesRegex(ValueError, 'Archive'):
            with backup.stage(1, dict(step=1, groups=[1])):
                self.fail('Archived step opened for writing')
        self.assertEqual(before, snapshot())
        shutil.copyfile(marker, self.store.case / 'closed.json')
        with self.assertRaisesRegex(ValueError, 'closure record'):
            self.store.recover()
        self.assertTrue((self.store.folder(2) / 'A_000.pt').exists())

    def test_decline_partial_seed_and_unrelated_proof(self):
        self.commit(1)
        with self.assertRaises(FileNotFoundError):
            archive_seed(self.store.root, self.local, self.policy)
        marker = self.base / 'bogus.json'
        marker.write_text('{}')
        with self.assertRaises(ValueError):
            self.store.close_after_archive(marker, file_hash(marker))
        self.assertEqual(read(self.store.recover() / 'trace.json')['step'], 1)


class MiniatureQwenTests(unittest.TestCase):
    def test_next_step_exact_after_recovery(self):
        from rehearsal import rehearse
        for model, ranks in [('1.7B', 1), ('14B', 6)]:
            with self.subTest(profile=model):
                result = rehearse(model)
                self.assertEqual(result['exact_next_steps'], 2)
                self.assertEqual(result['final_rank_files'], ranks*2)
                self.assertLess(result['gram_max_abs_error'], 1e-12)
