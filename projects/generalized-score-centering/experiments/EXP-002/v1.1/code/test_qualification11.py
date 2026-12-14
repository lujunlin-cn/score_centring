"""Synthetic workers with the real clock aggregation and durable qualification chain."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import qualification11 as q
from test_stats11 import fake_row
from test_gram11 import gram
from runtime11 import MODEL, SEEDS, digest, read


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream)


def portable_publish(path, data):
    if path.exists():
        if digest(read(path)) != digest(data):
            raise ValueError(f'Receipt mismatch {path}')
    else:
        write(path, data)


def smoke(case, seed, slot, steps, continuous):
    resumed = int(steps == 2 and not continuous)
    if resumed:
        first = read(case/'result_1.json')
        if first['last_index_sha256'] != digest(read(case/'checkpoints/step_01.json')):
            raise ValueError('Expected linked parent index')
        updates = first['updates']
    else:
        identity = dict(seed=seed, engineering=True, pins={'weights_sha256': 'initial'},
                        smoke={'semantic_id': 'author-smoke', 'deterministic': True, 'warn_only': False}, sources=read(case.parent/'sources.json'))
        write(case/'training_identity.json', dict(identity=identity))
        updates = []
    for step in range(resumed + 1, steps + 1):
        start = 1000 + step*20 + slot
        row = dict(step=step, seed=seed, model=MODEL, prompt_groups=8, responses=64, valid_tokens=256,
                   compute_start=start, compute_s=9, compute_end=start+9, save_s=1, save_end=start+10)
        updates.append(row)
        arms = {arm: dict(bytes=4, sha256=digest([arm, seed, step])) for arm in 'AB'}
        index = dict(step=step, save_end=start+10, arms=arms)
        write(case/f'checkpoints/step_{step:02d}.json', index)
        (case/f'checkpoints/A{step}.pt').write_bytes(b'test')
    write(case/f'result_{steps}.json', dict(seed=seed, steps=steps, resumed_from=resumed, startup_s=1,
                                           updates=updates, last_index_sha256=digest(index)))


def probe(case, seed, slot):
    rows = []
    batch = gram.BatchAccumulator(verify=True)
    for i in range(8):
        detail = i < 2
        start = 2000 + i*50 + slot
        timing = dict(index=i, detailed=detail, started=start, ended=start+(18 if detail else 8),
                      repeat_s=3 if detail else 0, sample_s=1, gram_s=4, valid_tokens=32)
        sid = digest(['engineering_probe', 'author-smoke', i])
        position = i if detail else i + 6
        row = fake_row(position, seed)
        outcomes = [dict(tokens=[1, 2, 3, 7], truncated=False, reward=r) for r in row['rewards']]
        trace = dict(semantic_id=sid, outcomes=outcomes, rewards=row['rewards'], valid_tokens=32)
        vectors = [[torch.tensor(x, dtype=torch.float32)] for x in np.linalg.cholesky(row['gram'])]
        matrix = np.asarray(row['gram'])
        proof = gram._verification(vectors, matrix, row['rewards'])
        row.update(semantic_id=sid, trace_sha256=digest(trace), verification=proof,
                   gram_s=timing['gram_s'], repeat_s=timing['repeat_s'])
        batch.add(vectors, row['rewards'], row['proxy'], 32)
        if detail:
            timing.update(initial_start=start+22, initial_end=start+32)
            initial = fake_row(position, seed, initial=True)
            initial.update(semantic_id=sid, trace_sha256=digest(trace), verification=proof)
            write(case/f'initial_{i}.json', initial)
        rows.append(timing)
        write(case/f'timing_{i}.json', timing)
        write(case/f'gram_{i}.json', row)
        write(case/f'trace_{i}.json', trace)
    write(case/'batch.json', batch.result())
    write(case/'summary.json', dict(seed=seed, rows=rows, cache_hits=32, dual_replay=True))


def evaluate(case, seed, slot, point):
    label = ('initial', 'A2', 'B2')[point]
    weight = 'initial' if point == 0 else digest([label[0], seed, 2])
    start = 3000 + 100*point + slot
    for i in range(32):
        write(case/label/f'{i:02d}.json', dict(semantic_id=digest(['engineering_eval', 'author-smoke', i])))
    write(case/f'eval_{label}.json', dict(label=label, seed=seed, count=32, seconds=[1]*32,
                                        weight=weight, started=start, ended=start+32))


class QualificationTests(unittest.TestCase):
    def setUp(self):
        parent = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.folder = parent/'engineering'
        self.release = parent/'release'
        write(self.release/'release.json', dict(commit='a'*40, protocol='EXP-002/v1.1'))
        self.deadline = time.time() + 600
        self.calls = []
        self.failure = None
        self.parity = dict(exact=True, status='COMPLETE', seeds=[dict(seed=s) for s in SEEDS])
        compare = SimpleNamespace(compare=lambda left, right: self.parity)
        self.enterContext(patch.dict(sys.modules, compare11=compare))
        if os.name == 'nt':
            self.enterContext(patch.object(q, 'publish', portable_publish))

    def dispatch(self, name, work, entry, args):
        self.calls.append((name, work, entry, args))
        self.assertTrue(all(type(arg) is str for arg in args))
        if self.failure == name:
            write(work/'interrupted.json', {'last': name})
            raise InterruptedError('interrupted during ' + name)
        for slot, seed in enumerate(SEEDS):
            case = work/str(seed)
            if entry == 'smoke11.py':
                smoke(case, seed, slot, int(args[0]), '--continuous' in args)
            else:
                source = Path(args[1])
                self.assertEqual(read(source/str(seed)/'result_2.json')['resumed_from'], 1)
                if entry == 'probe11.py':
                    self.assertEqual(args[0], '0')
                    probe(case, seed, slot)
                else:
                    self.assertEqual(entry, 'eval_probe11.py')
                    evaluate(case, seed, slot, int(args[0]))

    def qualify(self):
        return q.qualify(self.folder, self.release, self.dispatch, self.deadline)

    def test_concurrent_wall_spans_and_idempotent_reopen(self):
        result = self.qualify()
        self.assertEqual(result['timings'], dict(step=12., group=10., detailed=(2*17+12)/3,
                                                 repeat=3., evaluation=68.))
        self.assertTrue(all(type(value) is float for value in result['timings'].values()))
        self.assertEqual(result['clocks']['evaluation_points'], ['initial', 'A2', 'B2'])
        self.assertEqual(len(result['clocks']['rounds']), 15)
        self.assertNotIn('selection', result)
        self.assertNotIn('budget', result)
        self.assertEqual([args[0] for *_, args in self.calls], ['2', '1', '2', '0', '0', '1', '2'])
        self.assertEqual(self.calls[0][3], ['2', '--continuous', '--deterministic'])
        self.assertTrue(all('--deterministic' in args for *_, args in self.calls[:3]))
        self.assertEqual(set(result['error_bounds']), {'d', 'g'})
        self.assertTrue(all(0 < value <= .005 for value in result['error_bounds'].values()))
        self.assertEqual(self.qualify(), result)
        self.assertEqual(len(self.calls), 7)
        self.assertEqual(read(self.folder/'qualification.json'), result)

    def test_restart_keeps_old_attempt_and_same_first_checkpoint(self):
        self.failure = 'restarted'
        with self.assertRaises(InterruptedError):
            self.qualify()
        old = self.calls[-1][1]
        first = self.calls[1][1]
        self.assertTrue((old.parent/'failure.json').is_file())
        self.failure = None
        result = self.qualify()
        resumed = Path(result['stages']['restarted']['work'])
        self.assertNotEqual(old, resumed)
        self.assertTrue((old/'interrupted.json').is_file())
        self.assertEqual([name for name, *_ in self.calls[:4]], ['continuous', 'first', 'restarted', 'restarted'])
        for seed in SEEDS:
            path = Path(str(seed))/'checkpoints/A1.pt'
            self.assertTrue((resumed/path).samefile(first/path))
            self.assertFalse((first/str(seed)/'result_2.json').exists())

    def test_missing_evidence_cannot_be_silently_recomputed(self):
        self.failure = 'gram'
        with self.assertRaises(InterruptedError):
            self.qualify()
        checksum = self.calls[0][1] / str(SEEDS[0]) / 'checkpoints/A1.pt'
        checksum.write_bytes(b'edit')
        self.failure = None
        with self.assertRaisesRegex(ValueError, 'Changed engineering evidence'):
            self.qualify()
        self.assertEqual(len(self.calls), 4)
        self.assertFalse((self.folder/'qualification.json').exists())

    def test_failed_exact_comparison_is_durable(self):
        self.parity.update(status='PARTIAL', exact=False)
        with self.assertRaisesRegex(ValueError, 'comparison failed'):
            self.qualify()
        parity, = (self.folder/'attempts/compare').glob('*/work/parity.json')
        self.assertEqual(read(parity), self.parity)
        self.parity.update(status='COMPLETE', exact=True)
        with self.assertRaisesRegex(ValueError, 'recorded engineering failure'):
            self.qualify()
        self.assertEqual(len(self.calls), 3)

    def test_numerical_controls_reject_changed_gram_and_clipping(self):
        case = self.folder/'group'
        probe(case, SEEDS[0], 0)
        row = read(case/'gram_1.json')
        row['verification']['delta_D_error'] += 1e-6
        with self.assertRaisesRegex(ValueError, 'numerical error'):
            q._verify_moments(row)
        row = read(case/'gram_1.json')
        row['gram'][0][0] += 10
        with self.assertRaisesRegex(ValueError, 'quadratic form'):
            q._verify_moments(row)
        batch = read(case/'batch.json')
        batch['verification']['scaling'][-1]['direct_clipped'] = 123
        with self.assertRaisesRegex(ValueError, 'clipping mismatch'):
            q._check_batch(batch, 256)
        batch['verification']['scaling'].pop()
        with self.assertRaisesRegex(ValueError, 'Incomplete H5'):
            q._check_batch(batch, 256)

    def test_expired_or_changed_allocation_and_commit(self):
        with self.assertRaises(TimeoutError):
            q.qualify(self.folder, self.release, self.dispatch, time.time() - 1)
        self.assertEqual(self.calls, [])
        self.failure = 'continuous'
        with self.assertRaises(InterruptedError):
            self.qualify()
        with self.assertRaises(ValueError):
            q.qualify(self.folder, self.release, self.dispatch, self.deadline + 1)
        (self.release/'release.json').write_text(json.dumps(dict(commit='b'*40, protocol='EXP-002/v1.1')))
        with self.assertRaises(ValueError):
            self.qualify()
        self.assertEqual(len(self.calls), 1)


if __name__ == '__main__':
    unittest.main()
