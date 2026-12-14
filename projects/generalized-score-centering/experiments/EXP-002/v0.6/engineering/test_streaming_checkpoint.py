"""CPU checks for stream hashing, no-clobber publication and the full offline probe."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

import torch

import probe_streaming_checkpoint as probe
import streaming_checkpoint as stream

LOCAL = Path(__file__).resolve().parent.parent / 'code'
sys.path.insert(0, str(LOCAL if LOCAL.exists() else probe.CODE))
from build_data import record, sha
from recovery_gate import TrialLearner, tensor_digest


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / 'A.pt'
        self.pending = self.root / 'A.pt.pending'
        self.trial = self.learner()
        self.metadata = dict(arm='A', source='smoke', step=1)

    @staticmethod
    def learner():
        return TrialLearner(torch.nn.Linear(8, 4, dtype=torch.bfloat16))

    def test_identical_archive_and_restoration(self):
        original = self.trial.save(self.root / 'reference.pt', self.metadata)
        for parallel in (True, False):
            path = self.root / f'{parallel}.pt'
            metrics = {}
            digest = stream.save(self.trial, path, self.metadata, metrics=metrics, parallel=parallel)
            self.assertEqual(original, digest)
            self.assertEqual(digest, sha(path))
            self.assertEqual(metrics['bytes'], path.stat().st_size)
            self.assertFalse(path.with_suffix('.pt.pending').exists())
            restored = self.learner()
            restored.restore(path, digest, self.metadata)
            self.assertEqual(tensor_digest(self.trial.master), tensor_digest(restored.master))
            self.assertEqual(self.trial.optimizer.state_dict(), restored.optimizer.state_dict())
            self.assertEqual(tensor_digest(dict(self.trial.model.named_parameters())),
                             tensor_digest(dict(restored.model.named_parameters())))

    def test_large_tensor_hashes_in_worker(self):
        trial = TrialLearner(torch.nn.Linear(513, 512, bias=False, dtype=torch.bfloat16))
        original = trial.save(self.root / 'reference.pt', self.metadata)
        threads = set()
        submit = ThreadPoolExecutor.submit

        def observe(pool, function, view):
            def invoke():
                threads.add(threading.get_ident())
                return function(view)
            return submit(pool, invoke)

        with patch.object(ThreadPoolExecutor, 'submit', observe):
            digest = stream.save(trial, self.path, self.metadata)
        self.assertEqual(len(threads), 1)
        self.assertNotIn(threading.get_ident(), threads)
        self.assertEqual(digest, original)
        self.assertEqual(sha(self.path), digest)

    def test_short_writes(self):
        class ShortStream(BytesIO):
            def write(self, data):
                return super().write(data[:3])

        raw = ShortStream()
        wrapped = stream.DigestWriter(raw)
        for part in [b'abcd', b'', b'efghijklmno']:
            self.assertEqual(wrapped.write(part), len(part))
        self.assertEqual(raw.getvalue(), b'abcdefghijklmno')
        self.assertEqual(wrapped.digest.hexdigest(), hashlib.sha256(raw.getvalue()).hexdigest())

    def test_zero_write_poison(self):
        wrapped = stream.DigestWriter(BytesIO())
        with patch.object(wrapped.stream, 'write', return_value=0):
            with self.assertRaisesRegex(OSError, 'Incomplete'):
                wrapped.write(b'data')
        with self.assertRaisesRegex(OSError, 'already failed'):
            wrapped.write(b'retry')

    def test_worker_hash_failure(self):
        with ThreadPoolExecutor(max_workers=1) as pool:
            writer = stream.DigestWriter(BytesIO(), pool)
            class FailedHash:
                def update(self, unused):
                    raise OSError('worker failure')
            writer.digest = FailedHash()
            with self.assertRaisesRegex(OSError, 'worker failure'):
                writer.write(bytes(1 << 20))
            self.assertTrue(writer.failed)

    def test_write_failure_preserves_evidence(self):
        def interrupt(state, writer):
            writer.write(b'partial archive')
            raise OSError('full disk')

        with patch.object(torch, 'save', interrupt):
            with self.assertRaisesRegex(OSError, 'full disk'):
                stream.save(self.trial, self.path, self.metadata)
        self.assertEqual(self.pending.read_bytes(), b'partial archive')
        self.assertFalse(self.path.exists())

    def test_fsync_failure_preserves_evidence(self):
        with patch.object(stream.os, 'fsync', side_effect=OSError('fsync failure')):
            with self.assertRaisesRegex(OSError, 'fsync failure'):
                stream.save(self.trial, self.path, self.metadata)
        self.assertTrue(self.pending.stat().st_size > 0)
        self.assertFalse(self.path.exists())

    def test_size_mismatch_preserves_evidence(self):
        with patch.object(stream.os, 'fstat') as stat:
            stat.return_value.st_size = 0
            with self.assertRaisesRegex(OSError, 'byte count'):
                stream.save(self.trial, self.path, self.metadata)
        self.assertTrue(self.pending.stat().st_size > 0)
        self.assertFalse(self.path.exists())

    def test_existing_file_refused(self):
        self.path.write_bytes(b'original')
        with self.assertRaises(FileExistsError):
            stream.save(self.trial, self.path, self.metadata)
        self.assertEqual(self.path.read_bytes(), b'original')
        self.assertFalse(self.pending.exists())

    def test_existing_pending_refused(self):
        self.pending.write_bytes(b'recovery')
        with self.assertRaises(FileExistsError):
            stream.save(self.trial, self.path, self.metadata)
        self.assertFalse(self.path.exists())
        self.assertEqual(self.pending.read_bytes(), b'recovery')

    def test_publication_race(self):
        publish = stream.publish_exclusive
        def compete(pending, destination):
            self.assertFalse(destination.exists())
            self.assertEqual(torch.load(pending, map_location='cpu', weights_only=True)['metadata'], self.metadata)
            with destination.open('xb') as f:
                f.write(b'competitor')
            publish(pending, destination)
        with patch.object(stream, 'publish_exclusive', compete):
            with self.assertRaises(FileExistsError):
                stream.save(self.trial, self.path, self.metadata)
        self.assertEqual(self.path.read_bytes(), b'competitor')
        self.assertTrue(self.pending.stat().st_size > 0)

    def test_corruption_or_wrong_metadata_refused(self):
        digest = stream.save(self.trial, self.path, self.metadata)
        trial = self.learner()
        before = tensor_digest(trial.master)
        with self.assertRaisesRegex(ValueError, 'identity'):
            trial.restore(self.path, digest, dict(self.metadata, arm='B'))
        with self.path.open('ab') as f:
            f.write(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'digest'):
            trial.restore(self.path, digest, self.metadata)
        self.assertEqual(tensor_digest(trial.master), before)

    def test_probe_against_real_small_sgd(self):
        inputs = dict(engineering_only=True, model='tiny', groups=8, group_size=8, batch=2, purpose='training')
        record(self.root/'input.json', inputs)
        for i in range(8):
            record(self.root/f'group_{i}.json', dict(group=i))
        hashes = [sha(self.root/f'group_{i}.json') for i in range(8)]
        metadata = dict(arm='A', source=sha(self.root/'input.json'), traces=hashes, step=1)
        grad = {k: torch.ones_like(v) for k, v in self.trial.master.items()}
        self.trial.step(grad, [8] * 8)
        entry = dict(save_s=1., restore_check_s=1., master=tensor_digest(self.trial.master),
                     projected=tensor_digest(dict(self.trial.model.named_parameters())),
                     checkpoint_sha256=self.trial.save(self.path, metadata))
        record(self.root/'update_A.json', entry)
        record(self.root/'summary.json', dict(inputs=inputs, hashes=hashes, arms=dict(A=entry),
               replayed=8, max_q_error=0, verified_q=8))
        output = self.root/'replica'
        output.mkdir()
        report = probe.replay(self.root, output, 'tiny', 36)
        self.assertTrue(report['verified'])
        self.assertEqual(report['reread_sha256'], sha(output/'A.pt'))
        self.assertEqual(report['source_sha256'], sha(self.path))
        self.assertEqual(report['projected'], entry['projected'])
        with (self.root/'group_0.json').open('ab') as f:
            f.write(b'tamper')
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            probe.source_identity(self.root, 'tiny')


if __name__ == '__main__':
    unittest.main()
