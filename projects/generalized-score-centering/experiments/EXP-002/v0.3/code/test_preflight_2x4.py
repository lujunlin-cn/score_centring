"""Exercise shared-storage coordination with two real local processes and synthetic NPU outputs."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import json
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import preflight_2x4 as dual
import preflight_8card as chain
from build_data import record
from test_preflight_8card import TestTokenizer, fake_workers
from validate_8card_plan import validate_2x4
from verify_archive import restore_data
from verify_inputs import MODELS


def simulate(root, node, plan, failure=False):
    def prepare(out, *, models, cards):
        if models != (MODELS[node],) or cards != 4:
            raise AssertionError('Incorrect node or card count')
        restore_data(chain.ROOT, out)

    def workers(out, stage, jobs, *, check_peer):
        check_peer()
        expected = ['0,1'] if stage in ('gradient', 'recovery') else ['0,1', '2,3']
        if [job['visible'] for job in jobs] != expected or any(job['model'] != MODELS[node] for job in jobs):
            raise AssertionError('Cross-node work assignment')
        if failure and stage == 'parity' and node == 1:
            raise RuntimeError('Injected worker failure')
        if stage == 'gradient' and not (Path(jobs[0]['args'][1]) / 'summary.json').exists():
            raise AssertionError('Global parity results missing')
        fake_workers(out, stage, jobs)

    def closed_on_summary(*args, **kwargs):
        if 'GATES_PASSED' in args:
            raise BrokenPipeError('Closed terminal after global commit')

    with patch.object(chain, 'prepare', prepare), patch.object(chain, 'run_parallel', workers), \
            patch.object(chain, 'load_tokenizer', return_value=TestTokenizer()), \
            patch.object(chain, 'print', closed_on_summary, create=True):
        dual.run(root, node, plan, timeout=12)


class TestTwoContainers(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / 'trial'
        self.plan = validate_2x4(chain.ROOT / 'device_plan_2x4.json')

    def test_invalid_device_and_model(self):
        plan = deepcopy(self.plan)
        plan['local_pairs'][1]['devices'] = [4, 5]
        path = self.root.with_suffix('.json')
        record(path, plan)
        with self.assertRaises(ValueError):
            validate_2x4(path)
        plan = deepcopy(self.plan)
        plan['nodes'][1]['model'] = MODELS[0]
        path = self.root.with_suffix('.bad.json')
        record(path, plan)
        with self.assertRaises(ValueError):
            validate_2x4(path)

    def test_peer_timeout_and_retry(self):
        with self.assertRaises(TimeoutError):
            dual.run(self.root, 0, self.plan, timeout=0.2)
        manifest = self.root / 'node_0/run_manifest.json'
        first = manifest.read_bytes()
        self.assertEqual(json.loads(first)['status'], 'BLOCKED')
        with self.assertRaises(FileExistsError):
            dual.run(self.root, 0, self.plan, timeout=0.2)
        self.assertEqual(manifest.read_bytes(), first)
        with self.assertRaisesRegex(RuntimeError, 'Peer blocked'):
            dual.run(self.root, 1, self.plan, timeout=0.2)

    def test_mismatched_identity(self):
        other = self.root / 'node_1'
        other.mkdir(parents=True)
        record(other / 'run_manifest.json', dict(node=1, identity='different'))
        with self.assertRaisesRegex(ValueError, 'different node'):
            dual.run(self.root, 0, self.plan, timeout=0.2)

    def test_manifest_rename_contention(self):
        self.root.mkdir()
        target = self.root / 'run_manifest.json'
        record(target, {'status': 'RUNNING'})
        replace = Path.replace
        calls = []

        def busy_once(source, destination):
            calls.append(destination)
            if len(calls) == 1:
                self.assertEqual(json.loads(target.read_text())['status'], 'RUNNING')
                raise PermissionError('Concurrent reader')
            return replace(source, destination)

        with patch.object(Path, 'replace', busy_once):
            chain.save_manifest(self.root, dict(status='NODE_PASSED', stage='recovery'))
        self.assertEqual(calls, [target, target])
        self.assertEqual(json.loads(target.read_text())['status'], 'NODE_PASSED')

    def test_closed_stdout_after_global_commit(self):
        self.root.mkdir()
        with patch('builtins.print', side_effect=BrokenPipeError('Closed terminal')):
            chain.save_manifest(self.root, dict(status='GATES_PASSED', stage='summary'))
        summary = json.loads((self.root / 'run_manifest.json').read_text())
        self.assertEqual(summary['status'], 'GATES_PASSED')

    def test_concurrent_reader_retries_only_temporary_denial(self):
        link = dual.Rendezvous(self.root, 0, dict(identity='test', instance='a'), 5)
        peer = dict(node=1, identity='test', instance='b', status='RUNNING')
        with patch.object(Path, 'read_text', side_effect=[PermissionError(), json.dumps(peer)]):
            self.assertEqual(link.read_peer(), peer)
        with patch.object(Path, 'read_text', side_effect=PermissionError('Denied')), \
                patch.object(chain.time, 'sleep') as sleep, self.assertRaisesRegex(PermissionError, 'Denied'):
            link.read_peer()
        self.assertEqual(sleep.call_count, 5)

    def test_late_confirmation_preserves_committed_status(self):
        manifest = dict(node=1, identity='abc', run_id='trial', instance='b', peer_id='a', status='NODE_PASSED')
        link = dual.Rendezvous(self.root, 1, manifest, 0.1)
        link.out.mkdir(parents=True)
        record(link.out / 'run_manifest.json', manifest)
        with self.assertRaises(TimeoutError):
            link.confirm()
        self.assertTrue((link.out / 'confirmation_error.json').is_file())
        self.assertEqual(json.loads((link.out / 'run_manifest.json').read_text()), manifest)
        record(self.root / 'run_manifest.json', dict(identity='abc', run_id='trial', instances=['a', 'b'],
                                                     status='GATES_PASSED'))
        link.confirm()

    def test_wrong_attempt_rejected(self):
        manifest = dict(node=1, identity='abc', run_id='trial', instance='b', peer_id='a')
        link = dual.Rendezvous(self.root, 1, manifest, 0.1)
        link.out.mkdir(parents=True)
        record(self.root / 'run_manifest.json', dict(identity='abc', run_id='trial', instances=['a', 'stale'],
                                                     status='GATES_PASSED'))
        with self.assertRaisesRegex(ValueError, 'different attempt'):
            link.confirm()

    def test_two_process_success(self):
        with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context('spawn')) as pool:
            jobs = [pool.submit(simulate, self.root, node, self.plan) for node in (1, 0)]
            for job in as_completed(jobs, timeout=55):
                job.result(timeout=55)
        for node in (0, 1):
            local = json.loads((self.root / f'node_{node}/run_manifest.json').read_text())
            self.assertEqual(local['model'], MODELS[node])
            self.assertEqual(local['status'], 'NODE_PASSED')
            self.assertEqual(local['passed'], ['prepare', 'parity_files', *dual.STAGES])
        self.assertEqual(len(json.loads((self.root / 'parity/merged/summary.json').read_text())), 32)
        for filename in ('reward_summary.json', 'checkpoint_manifest.json'):
            self.assertEqual(set(json.loads((self.root / filename).read_text())), set(MODELS))
        summary = json.loads((self.root / 'run_manifest.json').read_text())
        self.assertEqual(summary['status'], 'GATES_PASSED')
        self.assertEqual(summary['training_updates'], 0)

    def test_failure_propagates_before_next_gate(self):
        with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context('spawn')) as pool:
            jobs = [pool.submit(simulate, self.root, node, self.plan, True) for node in (0, 1)]
            for job in jobs:
                with self.assertRaisesRegex(RuntimeError, 'Injected worker failure'):
                    job.result(timeout=55)
        for node in (0, 1):
            out = self.root / f'node_{node}'
            self.assertEqual(json.loads((out / 'run_manifest.json').read_text())['status'], 'BLOCKED')
            self.assertFalse((out / 'gradient').exists())
        self.assertFalse((self.root / 'run_manifest.json').exists())
