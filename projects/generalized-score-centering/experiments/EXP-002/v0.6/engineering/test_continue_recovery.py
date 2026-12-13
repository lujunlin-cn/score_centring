"""Exercise interruption handling with archived inputs and temporary CPU fixtures."""
from datetime import timedelta
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code'))
import continue_recovery as recovery
import run_experiment
from inspect_recovery import inspect

SNAPSHOT = ROOT/'g03_confirmation_b.tar.gz'
if not SNAPSHOT.exists():
    SNAPSHOT = ROOT/'logs'/SNAPSHOT.name


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)/recovery.GATE
        with tarfile.open(SNAPSHOT) as archive:
            for item in archive:
                if item.isfile() and item.name.startswith(recovery.GATE + '/node_'):
                    path = (cls.root.parent/item.name).resolve()
                    if not path.is_relative_to(cls.root.resolve()):
                        raise ValueError('Unsafe archive path')
                    path.parent.mkdir(exist_ok=True, parents=True)
                    path.write_bytes(archive.extractfile(item).read())
        cls.records = inspect(SNAPSHOT, cls.root)['nodes']

    def replace(self, path, data):
        if path.exists():
            self.addCleanup(path.write_bytes, path.read_bytes())
        else:
            self.addCleanup(path.unlink, missing_ok=True)
        path.write_bytes(data)

    def test_failure_before_handoff(self):
        with TemporaryDirectory() as tmp, patch.object(run_experiment.time, 'sleep'):
            folder = Path(tmp)
            lock = Mock(LOCK_SH=1, LOCK_NB=2, LOCK_UN=4)
            lock.flock.side_effect = [BlockingIOError, None, None]
            with patch.dict(sys.modules, {'fcntl': lock}):
                with self.assertRaisesRegex(RuntimeError, 'exited'):
                    run_experiment.wait_for_main(folder, {'id': 3})
                handoff = folder/'node_0_verified.json'
                freeze = {'id': 3}
                run_experiment.publish(handoff, {'freeze': recovery.digest(recovery.encode(freeze))})
                run_experiment.wait_for_main(folder, freeze)
                with self.assertRaisesRegex(ValueError, 'Stale'):
                    run_experiment.wait_for_main(folder, {'id': 4})

    def test_controller_and_orphan_recovery(self):
        with TemporaryDirectory() as tmp, patch.object(recovery, 'ORIGINAL', self.root):
            proc = Path(tmp)
            process = proc/'123'
            process.mkdir()
            for script in ('resume_gates.py', 'overlap_recovery.py'):
                args = ['python3', '-Bu', str(recovery.G03/'code'/script), '0']
                (process/'cmdline').write_bytes(b'\0'.join(arg.encode() for arg in args))
                with self.assertRaisesRegex(RuntimeError, 'live'):
                    recovery.confirm_stopped(0, proc)
            (process/'cmdline').write_bytes(b'python3\0other.py')
            self.assertEqual(recovery.confirm_stopped(0, proc)['active_original_jobs'], 0)
            self.replace(self.root/'node_0/heartbeat', b'')
            with self.assertRaisesRegex(ValueError, 'fresh'):
                recovery.confirm_stopped(0, proc)

    def test_linux_alarm_and_cleanup(self):
        with patch.object(recovery, 'signal') as signals, patch.object(recovery, 'datetime') as clock:
            clock.now.return_value = recovery.END-timedelta(minutes=2)
            with self.assertRaisesRegex(TimeoutError, 'ended'):
                with recovery.allocation_timer():
                    signals.setitimer.assert_called_once_with(signals.ITIMER_REAL, 120.)
                    handler = signals.signal.call_args.args[1]
                    handler(None, None)
            signals.setitimer.assert_called_with(signals.ITIMER_REAL, 0)
            signals.signal.assert_called_with(signals.SIGALRM, signals.signal.return_value)

    def test_window(self):
        self.assertEqual(recovery.END-recovery.START, timedelta(hours=30))
        with patch.object(recovery, 'datetime') as clock:
            clock.now.return_value = recovery.START
            recovery.check_time()
            for instant in (recovery.START-timedelta(seconds=1), recovery.END):
                clock.now.return_value = instant
                with self.assertRaises(RuntimeError):
                    recovery.check_time()

    def test_frozen_inventory_and_jobs(self):
        self.assertEqual([row['denominator'] for row in self.records], [17307, 26173])
        for node, row in enumerate(self.records):
            folder = self.root/f'node_{node}'
            state = recovery.read(folder/'run_manifest.json')
            self.assertEqual(recovery.operation(folder, row), 'replay')
            job = recovery.recovery_job(state['plan'], node)
            self.assertEqual([job], state['jobs']['recovery'])
            self.assertEqual(job['args'][0], 'overlap_recovery.py')
            self.assertEqual(row['frozen_reward_files'], 71)

    def test_empty_lock_only(self):
        lock = self.root/'node_0/reward/pair_0_1/.overlap.lock'
        self.replace(lock, b'')
        self.assertEqual(inspect(SNAPSHOT, self.root)['nodes'], self.records)
        lock.write_bytes(b'nonempty')
        with self.assertRaisesRegex(ValueError, 'file set'):
            inspect(SNAPSHOT, self.root)

    def test_changed_sample_and_identity(self):
        folder = self.root/'node_1'
        group = folder/'reward/pair_0_1/group_15.json'
        original = group.read_bytes()
        self.replace(group, original + b' ')
        with self.assertRaisesRegex(ValueError, 'Changed evidence'):
            inspect(SNAPSHOT, self.root)
        group.write_bytes(original)
        path = folder/'run_manifest.json'
        self.replace(path, recovery.encode(dict(recovery.read(path), instance='another')))
        with self.assertRaisesRegex(ValueError, 'instance'):
            inspect(SNAPSHOT, self.root)

    def test_external_interrupt_and_real_failure(self):
        folder = self.root/'node_0'
        path = folder/'run_manifest.json'
        state = dict(recovery.read(path), status='BLOCKED', error='SystemExit(143)')
        self.replace(path, recovery.encode(state))
        self.assertEqual(recovery.operation(folder, self.records[0]), 'replay')
        log = folder/'logs/recovery_pair_0_1.log'
        self.replace(log, b'Traceback (most recent call last):\nKeyboardInterrupt\n')
        self.assertEqual(recovery.operation(folder, self.records[0]), 'replay')
        state['error'] = 'RuntimeError(Invalid update)'
        path.write_bytes(recovery.encode(state))
        with self.assertRaisesRegex(ValueError, 'failure'):
            recovery.operation(folder, self.records[0])
        self.replace(folder/'logs/recovery_pair_0_1.log', b'Traceback (most recent call last)')
        with self.assertRaisesRegex(ValueError, 'exception'):
            recovery.operation(folder, self.records[0])

    def test_committed_evidence_including_paired_arms(self):
        for node, evidence in enumerate(self.records):
            folder = self.root/f'node_{node}'
            directory = folder/'recovery/pair_0_1'
            directory.mkdir(parents=True)
            info = dict(model=evidence['model'], groups=list(range(8)), arms={},
                        token_counts=evidence['replay_tokens'], replayed_after_restore=8)
            for arm in recovery.chain.arms(info['model']):
                self.replace(directory/f'{arm}.pt', arm.encode())
                step = dict(norm=1., delta_l2=.01, valid_tokens=evidence['denominator'])
                info['arms'][arm] = dict(step=step, master='b'*64, model='c'*64,
                                         sha256=recovery.sha(directory/f'{arm}.pt'))
            self.replace(directory/'summary.json', recovery.encode(info))
            partial = inspect(SNAPSHOT, self.root)['nodes'][node]
            self.assertEqual(recovery.operation(folder, partial), 'replay')
            self.replace(folder/'checkpoint_manifest.json', recovery.encode({info['model']: info}))
            times = []
            for phase in ('before_sgd', 'after_restore'):
                for i in range(8):
                    group = recovery.read(folder/f'reward/pair_0_1/group_{i:02d}.json')
                    mixed = len({r['reward'] for r in group['outcomes']}) == 2
                    arms = info['arms'] if mixed and phase == 'before_sgd' else {}
                    times.append(dict(phase=phase, index=i, sampling_s=1., backward_s={a: 1. for a in arms}))
            self.replace(directory/'timings.json', recovery.encode(times))
            row = inspect(SNAPSHOT, self.root)['nodes'][node]
            self.assertEqual(recovery.operation(folder, row), 'reuse')
            recovery.verify_replay(folder, row)
            times[8]['phase'] = 'before_sgd'
            (directory/'timings.json').write_bytes(recovery.encode(times))
            with self.assertRaisesRegex(ValueError, 'timing'):
                recovery.verify_replay(folder, row)
            checkpoint = directory/'A.pt'
            checkpoint.write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError, 'Checkpoint'):
                inspect(SNAPSHOT, self.root)
            checkpoint.write_bytes(b'A')

    def test_freeze_rejects_unreviewed_or_stale_input(self):
        inputs = dict(deployment='release', snapshot=recovery.SNAPSHOT_SHA)
        freeze = dict(inputs=inputs, run_id='exp002-v06-2x4-run001-recovery-test',
                      previous_jobs_stopped=True, reason='human_interruption', status='REVIEWED')
        with patch.object(recovery, 'inputs', return_value=inputs):
            self.assertEqual(recovery.freeze_root(freeze).name, freeze['run_id'])
            for key, value in [('inputs', dict(inputs, snapshot='other')), ('status', 'pending'),
                               ('previous_jobs_stopped', False), ('run_id', recovery.GATE)]:
                with self.assertRaises(ValueError):
                    recovery.freeze_root(dict(freeze, **{key: value}))


if __name__ == '__main__':
    unittest.main()
