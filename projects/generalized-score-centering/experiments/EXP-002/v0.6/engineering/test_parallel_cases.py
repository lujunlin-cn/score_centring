"""CPU-only checks for two-host start, failure propagation and restart boundaries."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
import parallel_cases as parallel
import parallel_entry as entry
from training import SEEDS, publish, read
from build_data import MODELS, sha


class ParallelCases(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / 'run'
        (self.root / 'attempts').mkdir(parents=True)
        self.enterContext(patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES='0,1,2,3', EXP002_PAIR=''))
        self.enterContext(patch.object(parallel, 'TIMEOUT', 1.0))
        self.enterContext(patch.object(parallel, 'JOIN_TIMEOUT', 1.0))
        self.freeze = dict(devices='0,1,2,3', gates=dict(hosts=[socket.gethostname()] * 2),
                           parallel_cases=parallel.plan(), code={}, models=list(MODELS), seeds=list(SEEDS))
        self.both_arms = Barrier(2, timeout=3.)
        self.started = []
        self.events = []
        self.summaries = []

    def attempt(self):
        folder = self.root / 'attempts' / uuid.uuid4().hex
        folder.mkdir()
        return folder

    def launch(self, run_parallel):
        result = []
        with patch.object(parallel.chain, 'run_parallel', side_effect=run_parallel), ThreadPoolExecutor(2) as tasks:
            for node in (1, 0):
                args = SimpleNamespace(node=node, run_id=self.root.name)
                result.append(tasks.submit(parallel.run, args, self.root, self.freeze, self.attempt()))
        return result

    def simulate(self, folder, stage, jobs, *, check_peer):
        check_peer()
        node = int(folder.name[-1])
        pin = sha(self.root / 'execution_freeze.json')
        session = folder.parent.name
        self.assertEqual(jobs, parallel.jobs(self.root.name, node, pin, session)[stage])
        self.events.append((node, stage))
        if stage == 'cases_0':
            keys = [f'B_{seed}' if node else str(seed) for seed in SEEDS]
            self.assertEqual([job['key'] for job in jobs], keys)
            self.assertTrue(all(job['args'][0] == 'paired_training_entry.py' for job in jobs))
            self.assertEqual(read(folder / 'run_manifest.json')['model'], MODELS[0])
            self.both_arms.wait()
            if node == 1:
                return
        if stage == 'verify_0':
            self.assertEqual(node, 1)
            parallel.verify_node(self.root, folder.parent / 'node_0', 0, pin, session)
            publish(folder / 'handoff.json', parallel.handoff(self.root, pin, session))
            return
        if stage == 'cases_1':
            self.assertEqual(read(folder / 'run_manifest.json')['model'], MODELS[1])
            self.assertTrue(all(job['args'][0] == 'parallel_cases.py' for job in jobs))
            self.assertEqual(read(folder.parent / 'node_1' / 'handoff.json'), parallel.handoff(self.root, pin, session))
            self.both_arms.wait()
            if node == 0:
                self.assertEqual([job['key'] for job in jobs], [f'shared0_{seed}' for seed in SEEDS])
                return
        if stage == 'summary':
            self.assertEqual(node, 0)
            for peer in (0, 1):
                parallel.verify_node(self.root, folder.parent / f'node_{peer}', peer, pin, session)
            self.summaries.append(session)
            for name in parallel.PRODUCTS:
                publish(self.root / name, dict(test=name))
            publish(folder / 'aggregate.json', parallel.summary(self.root, pin))
            return
        labels = ['shared0', 'A16', 'B16', 'A64', 'B64'] if node == 0 else ['shared0', 'A64']
        for job in jobs:
            seed = int(job['key'])
            case = self.root / MODELS[node] / job['key']
            case.mkdir(parents=True, exist_ok=True)
            if not (case / 'outcome.json').exists():
                self.started.append((node, seed))
                publish(case / 'outcome.json', dict(status='MEASURED', conditions=labels, updates=64,
                                                  responses=4096, measurements={k: 'f'*64 for k in labels}))
            publish(folder / f'case_{seed}.json', parallel.receipt(self.root, node, seed, pin, session))

    def test_concurrent_replay_with_fresh_round(self):
        for _ in range(2):
            for result in self.launch(self.simulate):
                result.result()
        self.assertEqual(len(self.started), 6)
        self.assertEqual(set(self.started), {(node, seed) for node in (0, 1) for seed in SEEDS})
        self.assertEqual(len(set(self.summaries)), 2)
        self.assertEqual(len(self.events), 12)
        for index in (0, 6):
            self.assertCountEqual(self.events[index:index+2], [(0, 'cases_0'), (1, 'cases_0')])
            self.assertEqual(self.events[index+2], (1, 'verify_0'))
            self.assertCountEqual(self.events[index+3:index+5], [(0, 'cases_1'), (1, 'cases_1')])
            self.assertEqual(self.events[index+5], (0, 'summary'))
        self.assertEqual(self.started, [(node, seed) for node in (0, 1) for seed in SEEDS])
        for session in self.summaries:
            for node in (0, 1):
                state = read(self.root / 'rounds' / session / f'node_{node}' / 'run_manifest.json')
                self.assertEqual(state['status'], 'NODE_MEASURED')
                self.assertEqual(state['passed'], ['prepared', *parallel.STAGES, 'verified', 'published'])
                self.assertEqual([j['visible'] for j in state['jobs'][f'cases_{node}']], ['0,1', '0,2', '0,3'])
        self.assertEqual(len(read(self.root / 'parallel_summary.json')['cases']), 6)

    def test_failure_stops_both_and_keeps_original_logs(self):
        def fail(folder, stage, jobs, *, check_peer):
            self.assertEqual(stage, 'cases_0')
            self.both_arms.wait()
            if folder.name == 'node_0':
                raise RuntimeError('seed failed')

        worker, main = self.launch(fail)
        with self.assertRaisesRegex(RuntimeError, 'seed failed'):
            main.result()
        with self.assertRaisesRegex(RuntimeError, 'Peer blocked'):
            worker.result()
        self.assertFalse((self.root / 'parallel_summary.json').exists())
        manifests = list((self.root / 'rounds').glob('*/node_*/run_manifest.json'))
        self.assertEqual(len(manifests), 2)
        self.assertTrue(all(read(item)['status'] == 'BLOCKED' for item in manifests))
        original = [sha(item) for item in manifests]
        for result in self.launch(self.simulate):
            result.result()
        self.assertEqual(original, [sha(item) for item in manifests])

    def test_b_failure_blocks_both_hosts_and_second_model(self):
        def fail(folder, stage, jobs, *, check_peer):
            self.assertEqual(stage, 'cases_0')
            self.both_arms.wait()
            if folder.name == 'node_1':
                raise RuntimeError('B failed')
            peer = folder.parent / 'node_1' / 'run_manifest.json'
            for _ in range(80):
                if read(peer)['status'] == 'BLOCKED':
                    check_peer()
                parallel.time.sleep(.025)
            self.fail('A continued to run after a B failure')

        worker, main = self.launch(fail)
        with self.assertRaisesRegex(RuntimeError, 'B failed'):
            worker.result()
        with self.assertRaisesRegex(RuntimeError, 'Peer blocked'):
            main.result()
        self.assertFalse((self.root / MODELS[1]).exists())
        self.assertFalse((self.root / 'parallel_summary.json').exists())

    def test_frozen_jobs_cover_every_role_and_device(self):
        frozen = self.freeze['parallel_cases']
        self.assertEqual(frozen['owners'], [[0, 1], [1], [1, 0], [0]])
        self.assertEqual(frozen['large']['diagnostics']['owners'], dict(node_0=['shared0'], node_1=['A64']))
        self.assertEqual(frozen['large']['arms'], ['A'])
        self.assertEqual(frozen['large']['training_node'], 1)
        self.assertEqual(frozen['paired']['diagnostics']['owners'],
                         dict(A=['shared0', 'A16', 'A64'], B=['B16', 'B64']))
        for node in (0, 1):
            planned = frozen['jobs'][node]
            self.assertEqual(planned, parallel.jobs('RUN_ID', node, 'FREEZE_SHA256', 'ROUND'))
            self.assertEqual([job['visible'] for job in planned['cases_0']], list(parallel.PAIRS))
            self.assertEqual([job['key'] for job in planned['cases_0']],
                             [f'B_{seed}' if node else str(seed) for seed in SEEDS])
            self.assertEqual([job['visible'] for job in planned['cases_1']], list(parallel.PAIRS))
            self.assertEqual([job['key'] for job in planned['cases_1']],
                             [str(seed) if node else f'shared0_{seed}' for seed in SEEDS])

    def test_stale_heartbeat_and_older_attempt_cannot_start_case(self):
        old = self.attempt()
        publish(old / 'join_1.json', dict(run=self.root.name, freeze='x'))
        (old / 'heartbeat').touch()
        with self.assertRaises(TimeoutError):
            parallel.handshake(self.root, self.attempt(), 0, 'x', timeout=.08)

    def test_missing_seed_receipt_rejects_aggregation(self):
        def incomplete(folder, stage, jobs, *, check_peer):
            self.simulate(folder, stage, jobs, check_peer=check_peer)
            if stage == 'cases_1' and folder.name == 'node_1':
                (folder / f'case_{SEEDS[-1]}.json').unlink()
        worker, main = self.launch(incomplete)
        self.assertIsInstance(worker.exception(), FileNotFoundError)
        self.assertIsInstance(main.exception(), RuntimeError)
        self.assertEqual(self.summaries, [])

    def test_shared0_failure_blocks_final_aggregation(self):
        def fail(folder, stage, jobs, *, check_peer):
            self.simulate(folder, stage, jobs, check_peer=check_peer)
            if stage == 'cases_1' and folder.name == 'node_0':
                raise RuntimeError('shared0 failed')
        worker, main = self.launch(fail)
        with self.assertRaisesRegex(RuntimeError, 'shared0 failed'):
            main.result()
        with self.assertRaisesRegex(RuntimeError, 'Peer blocked'):
            worker.result()
        self.assertEqual(self.summaries, [])

    def test_existing_hard_stop_prevents_any_restart(self):
        logs = self.root / MODELS[1] / str(SEEDS[1]) / 'logs'
        logs.mkdir(parents=True)
        publish(logs / 'stopped.json', dict(reason='zero_advantage'))
        for future in self.launch(self.simulate):
            self.assertIsInstance(future.exception(), RuntimeError)
        self.assertEqual(self.events, [])

    def test_failed_verification_blocks_second_model(self):
        def block(folder, stage, jobs, *, check_peer):
            if stage == 'verify_0':
                raise RuntimeError('Invalid 0.6B case')
            self.simulate(folder, stage, jobs, check_peer=check_peer)
        worker, main = self.launch(block)
        with self.assertRaisesRegex(RuntimeError, 'Invalid 0.6B case'):
            worker.result()
        with self.assertRaisesRegex(RuntimeError, 'Peer blocked'):
            main.result()
        self.assertFalse((self.root / MODELS[1]).exists())
        self.assertCountEqual(self.events, [(0, 'cases_0'), (1, 'cases_0')])

    def test_parallel_entry_calls_original_prepare_and_records_failure(self):
        argv = ['--gates', 'exp002-v06-2x4-abc', '--run-id', self.root.name,
                '--commit', 'b'*40, '--release-sha256', 'c'*64, '--node', '1',
                '--recovery-freeze-sha256', 'd'*64]
        args = entry.arguments(argv)
        attempt = self.attempt()
        self.freeze['commands'] = [[], ['launch_experiment.sh', *argv]]
        with patch.object(entry, 'prepare', return_value=(self.freeze, None)) as prepare, \
                patch.object(entry, 'run', side_effect=RuntimeError('simulation failed')) as run, \
                patch.object(entry, 'check_time'), patch.object(sys, 'argv', ['parallel_entry.py', *argv]), \
                patch.object(entry.subprocess, 'check_output', return_value='fake device info'):
            with self.assertRaisesRegex(RuntimeError, 'simulation failed'):
                entry.coordinate(args, self.root, attempt)
        prepare.assert_called_once_with(args, self.root, parallel=True)
        run.assert_called_once_with(args, self.root, self.freeze, attempt)
        self.assertTrue((attempt / 'failure.json').exists())
        self.assertFalse((attempt / 'measured.json').exists())

    @unittest.skipUnless(os.name == 'posix', 'Requires Linux flock')
    def test_duplicate_coordinator_and_new_run_rejected(self):
        second = self.root.parent / 'run2'
        second.mkdir()
        with patch.object(entry, 'WORK', self.root.parent), entry.coordinator_lock(self.root, 1):
            for path in (self.root, second):
                with self.assertRaises(BlockingIOError), entry.coordinator_lock(path, 1):
                    self.fail('Duplicate coordinator')
            with entry.coordinator_lock(second, 0):
                pass
        with patch.object(entry, 'WORK', self.root.parent), entry.coordinator_lock(second, 1):
            pass

    def test_wrong_device_parent_or_release(self):
        session = 'a'*64
        folder = self.root / 'rounds' / session / 'node_1'
        folder.mkdir(parents=True)
        publish(self.root / 'execution_freeze.json', self.freeze)
        pin = sha(self.root / 'execution_freeze.json')
        state = dict(node=1, status='RUNNING', stage='cases_1', freeze=pin, identity=session,
                     passed=['prepared', 'cases_0', 'verify_0'],
                     host=socket.gethostname(), pid=os.getppid(), jobs=parallel.jobs(self.root.name, 1, pin, session))
        publish(folder / 'run_manifest.json', state)
        args = self.root, 1, str(SEEDS[1]), pin, session
        with self.assertRaisesRegex(RuntimeError, 'device pair'):
            parallel.validate_worker(*args)
        with patch.dict(os.environ, EXP002_PAIR='0,2', ASCEND_RT_VISIBLE_DEVICES='0,2'):
            with patch('run_experiment.source_files', return_value={}):
                self.assertEqual(parallel.validate_worker(*args), (folder, self.freeze))
            with patch('run_experiment.source_files', return_value={'changed': 'e'}):
                with self.assertRaisesRegex(RuntimeError, 'release'):
                    parallel.validate_worker(*args)
            with patch('os.getppid', return_value=0):
                with self.assertRaisesRegex(RuntimeError, 'coordinator'):
                    parallel.validate_worker(*args)

    def test_paired_keys_require_paired_script_on_both_nodes(self):
        session = 'f'*64
        publish(self.root / 'execution_freeze.json', self.freeze)
        pin = sha(self.root / 'execution_freeze.json')
        for node in (0, 1):
            folder = self.root / 'rounds' / session / f'node_{node}'
            folder.mkdir(parents=True)
            state = dict(node=node, status='RUNNING', stage='cases_0', freeze=pin, identity=session,
                         passed=['prepared'], host=socket.gethostname(), pid=os.getppid(),
                         jobs=parallel.jobs(self.root.name, node, pin, session))
            publish(folder / 'run_manifest.json', state)
            args = self.root, node, state['jobs']['cases_0'][0]['key'], pin, session
            with (
                patch.dict(os.environ, EXP002_PAIR='0,1', ASCEND_RT_VISIBLE_DEVICES='0,1'),
                patch('run_experiment.source_files', return_value={}),
            ):
                with self.assertRaisesRegex(RuntimeError, 'entry'):
                    parallel.validate_worker(*args)
                self.assertEqual(parallel.validate_worker(*args, script='paired_training_entry.py'),
                                 (folder, self.freeze))

    def test_real_sibling_shutdown(self):
        code = self.root / 'code'
        code.mkdir()
        (self.root / 'logs').mkdir()
        (code / 'wait.py').write_text('import time\ntime.sleep(30)\n')
        (code / 'fail.py').write_text('raise SystemExit(23)\n')
        tasks = [dict(visible='0,1', key=kind, args=[kind + '.py']) for kind in ('wait', 'fail')]
        terminated = []
        real_cleanup = parallel.chain.stop_children
        def cleanup(children):
            real_cleanup(children)
            terminated.extend(c.poll() for c in children)
        with patch.object(parallel.chain, 'CODE', code), patch.object(parallel.chain, 'stop_children', cleanup):
            with self.assertRaisesRegex(RuntimeError, 'exited 23'):
                parallel.chain.run_parallel(self.root, 'cases', tasks)
        self.assertTrue(terminated and all(c is not None for c in terminated))


if __name__ == '__main__':
    unittest.main()
