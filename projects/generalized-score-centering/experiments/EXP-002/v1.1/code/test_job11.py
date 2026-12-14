"""Linux CPU tests for the real controller, durable receipts and process cleanup.

Run `python3 -B -m unittest discover -s code -p 'test_job11.py' -v` from v1.1.
All paths belong to temporary test directories. The worker and NPU inputs are synthetic.
"""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if sys.platform == 'linux':
    import job11 as job

from runtime11 import MODEL, SEEDS, publish, read


def simulated_report(data, result, folder):
    (folder / 'logs').mkdir(parents=True)
    (folder / 'figures').mkdir()
    publish(folder / 'logs/statistics.json', result)
    (folder / 'figures/primary.svg').write_text('<svg/>')
    (folder / 'report.md').write_text('Synthetic controller test\n')
    (folder / 'metrics.csv').write_text('seed\n' + ''.join(f'{seed}\n' for seed in data))


@unittest.skipIf(sys.platform != 'linux', 'job11 requires Linux flock and interval timers')
class DeviceTests(unittest.TestCase):
    def test_noncontiguous_healthy_cards(self):
        ids = ['1', '2', '3', '5', '6', '7']
        rows = [f'| {i} 910B2 | OK | 95.0 |\n| 0 | 0000:C2:00.0 | 0 0 / 0 |' for i in ids]
        info = '\n'.join(rows)
        info += '\n| NPU Chip | Process id | Process name | Process memory(MB) |\n| 1 0 | 18135 | python3 | 3100 |'
        self.assertEqual(job.physical_devices(info, 6), ids)
        self.assertEqual(job.physical_devices('\n'.join(rows[:4]), 4), ids[:4])
        for bad in (rows[:-1], rows + [rows[0]], [rows[0]] + rows[:-1],
                    [rows[0].replace('OK', 'Alarm')] + rows[1:],
                    [rows[0].replace('910B2', '910B3')] + rows[1:]):
            with self.assertRaises(ValueError):
                job.physical_devices('\n'.join(bad), 6)


@unittest.skipIf(sys.platform != 'linux', 'job11 requires Linux flock and interval timers')
class ControllerTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(folder) / 'run'
        self.release = Path(folder) / 'release'
        self.enterContext(patch.multiple(job, FORMAL=self.root, RELEASE=self.release, CORPUS=Path(folder)))
        source = self.release / 'code/worker11.py'
        source.parent.mkdir(parents=True)
        source.write_text('# synthetic worker\n')
        manifest = dict(protocol='EXP-002/v1.1', commit='a'*40, files={'code/worker11.py': job.sha(source)})
        publish(self.release / 'release.json', manifest)
        self.config = dict(commit=manifest['commit'], protocol=manifest['protocol'],
                           release_sha256=job.sha(self.release / 'release.json'), run=str(self.root),
                           model=MODEL, tier='standard', seeds=list(SEEDS), review='PASS', runtime_seconds=120)
        self.freeze = self.release / 'execution_freeze.json'
        publish(self.freeze, self.config)
        self.enterContext(patch.dict(os.environ, GSC_FREEZE=job.sha(self.freeze)))
        self.preflight = self.enterContext(patch.object(job, 'verify_inputs', return_value={'free_bytes': 1 << 40}))
        self.phases = self.enterContext(patch.object(job, 'run_phase', side_effect=self.phase))
        # Leave completion, fsync, symlinks and the lock in the real controller.
        worker = SimpleNamespace(collect=lambda root, seed: seed)
        stats = SimpleNamespace(analyze=lambda data: {'verdict': 'synthetic'}, write_report=simulated_report)
        self.enterContext(patch.dict(sys.modules, worker11=worker, stats11=stats))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.failure = None
        self.widths = [[1, 4], [2], [8]]

    def phase(self, phase, attempt, root, deadline):
        self.assertEqual(root, self.root)
        self.assertEqual(deadline, read(root/'allocation.json')['end'])
        if phase == 'gate':
            for slot, widths in enumerate(self.widths):
                publish(attempt/f'gate_{slot}.json', {'widths': widths})
        elif self.failure is not None:
            raise self.failure

    def launch(self):
        job.launch(self.root, self.config)

    def interrupt(self):
        self.failure = InterruptedError('lost worker')
        with self.assertRaises(InterruptedError):
            self.launch()
        self.failure = None
        self.assertFalse((self.root/'stop.json').exists())
        attempt, = (self.root/'attempts').iterdir()
        self.assertTrue((attempt/'interruption.json').is_file())
        return attempt

    def assert_stopped(self, status):
        path = self.root/'stop.json'
        self.assertEqual(read(path)['status'], status)
        before = path.read_bytes()
        count = self.preflight.call_count
        with self.assertRaises(RuntimeError):
            self.launch()
        self.assertEqual(count, self.preflight.call_count)
        self.assertEqual(before, path.read_bytes())
        self.assertFalse((self.root/'complete.json').exists())

    def test_release_and_freeze_reject_content_changes(self):
        checksum = job.sha(self.freeze)
        self.assertEqual(job.freeze_config(self.release, checksum), self.config)
        with self.assertRaises(ValueError):
            job.freeze_config(self.release, '0'*64)
        for change in ({'review': 'PENDING'}, {'seeds': list(reversed(SEEDS))}, {'runtime_seconds': 108001},
                       {'release_sha256': '0'*64}, {'tier': 'changed'}, {'commit': 'b'*40}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.freeze.write_text(json.dumps(dict(self.config, **change)))
                job.freeze_config(self.release, job.sha(self.freeze))
        source = self.release / 'code/worker11.py'
        (source.parent / 'extra.py').write_text('# extra\n')
        with self.assertRaises(ValueError):
            job.verify_release(self.release)
        (source.parent / 'extra.py').rename(self.release/'extra.txt')
        source.write_text('# changed\n')
        with self.assertRaises(ValueError):
            job.verify_release(self.release)

    def test_real_flock_excludes_a_second_controller(self):
        self.root.mkdir()
        owner = '''
import fcntl, signal, sys
signal.alarm(8)
with open(sys.argv[1], 'a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    print('locked', flush=True)
    sys.stdin.read(1)
'''
        with subprocess.Popen([sys.executable, '-B', '-c', owner, str(self.root/'run.lock')],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as process:
            try:
                self.assertEqual(process.stdout.readline().strip(), 'locked')
                with self.assertRaises(BlockingIOError):
                    self.launch()
                self.preflight.assert_not_called()
                self.assertFalse((self.root/'allocation.json').exists())
            finally:
                process.communicate('x', timeout=5)
        self.assertEqual(process.returncode, 0)
        self.launch()
        self.assertTrue((self.root/'complete.json').is_file())

    def test_retry_uses_original_deadline_and_publishes_once(self):
        first = self.interrupt()
        allocation = read(self.root/'allocation.json')
        with patch.object(job.time, 'time', return_value=allocation['started'] + 15):
            self.launch()
        self.assertEqual([c.args[0] for c in self.phases.call_args_list], ['gate', 'train']*2)
        self.assertEqual({c.args[3] for c in self.phases.call_args_list}, {allocation['end']})
        self.assertEqual(read(self.root/'allocation.json'), allocation)
        self.assertEqual(len(list((self.root/'attempts').iterdir())), 2)
        self.assertTrue((first/'interruption.json').is_file())
        manifest = read(self.root/'run_manifest.json')
        self.assertEqual(manifest['started'], allocation['started'])
        self.assertEqual(manifest['status'], 'COMPLETE')
        for name in ('run_manifest.json', 'metrics.csv', 'report.md', 'logs', 'figures'):
            self.assertTrue((self.root/name).samefile(self.root/'result'/name))
        for name, checksum in manifest['files'].items():
            self.assertEqual(job.sha(self.root/name), checksum)
        before = (self.root/'complete.json').read_bytes()
        self.launch()
        self.assertEqual(self.phases.call_count, 4)
        self.assertEqual(before, (self.root/'complete.json').read_bytes())

    def test_expired_retry_stops_before_preflight(self):
        self.interrupt()
        deadline = read(self.root/'allocation.json')['end']
        with patch.object(job.time, 'time', return_value=deadline), self.assertRaises(TimeoutError):
            self.launch()
        self.assertEqual(self.preflight.call_count, 1)
        self.assert_stopped('PARTIAL')

    def test_alarm_stops_inflight_work_and_disarms_timer(self):
        previous = signal.signal(signal.SIGALRM, job.interrupt)
        self.addCleanup(signal.signal, signal.SIGALRM, previous)

        def alarm(phase, attempt, root, deadline):
            self.assertGreater(signal.getitimer(signal.ITIMER_REAL)[0], 0)
            signal.raise_signal(signal.SIGALRM)

        self.phases.side_effect = alarm
        with self.assertRaises(TimeoutError):
            self.launch()
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL), (0., 0.))
        self.assert_stopped('PARTIAL')

    def test_scientific_failure_is_terminal_across_retries(self):
        self.failure = ValueError('paired trajectory mismatch')
        with self.assertRaisesRegex(ValueError, 'paired trajectory'):
            self.launch()
        self.failure = None
        self.assert_stopped('FAILED')

    def test_incomplete_gate_prevents_training(self):
        self.widths[2] = []
        with self.assertRaises(ValueError):
            self.launch()
        self.assertEqual([c.args[0] for c in self.phases.call_args_list], ['gate'])
        self.assert_stopped('FAILED')

    def test_insufficient_storage_prevents_the_first_worker(self):
        self.preflight.return_value = {'free_bytes': 20 << 30}
        with self.assertRaises(RuntimeError):
            self.launch()
        self.phases.assert_not_called()
        self.assert_stopped('FAILED')

    def test_corrupt_budget_and_missing_clock_prevent_retry(self):
        self.interrupt()
        path = self.root/'allocation.json'
        old = read(path)
        path.write_text(json.dumps(dict(old, end=old['end'] + 1)))
        with self.assertRaises(ValueError):
            self.launch()
        path.rename(self.root/'damaged.json')
        with self.assertRaises(RuntimeError):
            self.launch()
        self.assertEqual(self.preflight.call_count, 1)
        self.assertFalse(path.exists())

    def test_changed_execution_identity_rejected_before_retry(self):
        self.interrupt()
        self.config = dict(self.config, tier='large')
        with self.assertRaises(ValueError):
            self.launch()
        self.assertEqual(self.preflight.call_count, 1)
        self.assertEqual(read(self.root/'execution_freeze.json')['tier'], 'standard')

    def test_completed_files_checked_during_interrupted_publication(self):
        original = job.publish

        def fail_final_receipt(path, data):
            if path == self.root/'complete.json':
                raise InterruptedError('receipt interrupted')
            return original(path, data)

        with patch.object(job, 'publish', fail_final_receipt), self.assertRaises(InterruptedError):
            self.launch()
        self.assertFalse((self.root/'complete.json').exists())
        metrics = self.root/'result/metrics.csv'
        metrics.write_text('changed')
        with self.assertRaises(ValueError):
            self.launch()
        self.assertEqual(metrics.read_text(), 'changed')
        self.assertFalse((self.root/'complete.json').exists())

    def test_corrupt_manifest_cannot_be_reported_complete(self):
        self.launch()
        manifest = self.root/'run_manifest.json'
        manifest.write_text('{}')
        with self.assertRaises(ValueError):
            self.launch()
        self.assertEqual(manifest.read_text(), '{}')
        self.assertEqual(self.phases.call_count, 2)


def fake_child():
    """Only the middle slot fails. Peers stay alive until the controller stops them."""
    slot = int(sys.argv[sys.argv.index('--slot')+1])
    phase = sys.argv[sys.argv.index('--child')+1]
    attempt = Path(sys.argv[sys.argv.index('--attempt')+1])

    def terminated(number, frame):
        (attempt/f'stopped_{slot}').touch()
        sys.exit(0)

    signal.signal(signal.SIGTERM, terminated)
    signal.alarm(15)
    publish(attempt/f'ready_{slot}.json', dict(pid=os.getpid(), deadline=float(os.environ['GSC_DEADLINE']),
            pair=os.environ['EXP002_PAIR'], visible=os.environ['ASCEND_RT_VISIBLE_DEVICES']))
    if slot != 1:
        signal.pause()
        raise RuntimeError('Expected termination')
    while not all((attempt/f'ready_{i}.json').is_file() for i in range(3)):
        time.sleep(.01)
    if (attempt/'scientific_failure').exists():
        publish(attempt/f'{phase}_{slot}.error.json', {'error': 'synthetic scientific failure'})
    sys.exit(7)


@unittest.skipIf(sys.platform != 'linux', 'job11 requires Linux process signals')
class WorkerShutdownTests(unittest.TestCase):
    def test_worker_failure_stops_and_reaps_both_peers(self):
        real_popen = subprocess.Popen
        real_sleep = time.sleep
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(job, 'CORPUS', root))
        self.enterContext(patch.object(job.time, 'sleep', lambda delay: real_sleep(min(delay, .025))))
        self.enterContext(patch.object(job.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, '')))
        self.enterContext(redirect_stdout(io.StringIO()))

        def spawn(command, **kwargs):
            args = command[command.index('--child'):]
            worker = real_popen([sys.executable, '-Bu', str(Path(__file__).resolve()), *args], **kwargs)
            workers.append(worker)
            return worker

        self.enterContext(patch.object(job.subprocess, 'Popen', side_effect=spawn))
        for phase, exception in [('gate', InterruptedError), ('train', ValueError)]:
            with self.subTest(phase=phase):
                workers = []
                attempt = root/phase
                attempt.mkdir()
                if phase == 'train':
                    (attempt/'scientific_failure').touch()
                deadline = time.time() + 12
                with self.assertRaises(exception):
                    job.run_phase(phase, attempt, root, deadline)
                self.assertEqual(len(workers), 3)
                self.assertEqual([worker.returncode for worker in workers], [0, 7, 0])
                for slot, worker in enumerate(workers):
                    pair = f'0,{slot+1}'
                    ready = read(attempt/f'ready_{slot}.json')
                    self.assertEqual(ready, dict(pid=worker.pid, deadline=deadline, pair=pair, visible=pair))
                    self.assertTrue((attempt/f'{phase}_{slot}.log').is_file())
                    self.assertEqual((attempt/f'stopped_{slot}').exists(), slot != 1)
                    with self.assertRaises(ChildProcessError):
                        os.waitpid(worker.pid, os.WNOHANG)


if __name__ == '__main__':
    if '--child' in sys.argv:
        fake_child()
    else:
        unittest.main()
