"""Six-card dispatch, blind timing, qualification recovery and sealed decision tests."""
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import qualification11 as qualification
from runtime11 import MODEL, SEEDS, digest, pair_for, read
from test_qualification11 import evaluate, portable_publish, probe, smoke, write

if os.name == 'nt':
    # Linux exclusion itself is exercised by test_job11 in a separate process.
    fake_lock = SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=lambda fd, mode: None)
    with patch.dict(sys.modules, fcntl=fake_lock):
        import six11 as six
else:
    import six11 as six


class BudgetTests(unittest.TestCase):
    def test_absolute_window_and_tier_boundaries(self):
        zone = timezone(timedelta(hours=8))
        self.assertEqual(datetime.fromtimestamp(six.START, zone), datetime(2026, 12, 14, 22, 30, tzinfo=zone))
        self.assertEqual(datetime.fromtimestamp(six.END, zone), datetime(2026, 12, 15, 18, 30, tzinfo=zone))
        self.assertEqual(6*(six.END-six.START)/3600, 120)
        clocks = dict(step=1000., group=100., detailed=200., repeat=30., evaluation=400.)
        first = six.plan(clocks, six.START)
        self.assertEqual(first['tier'], 'large')
        for tier, groups, cap in [('large', 80, 66600), ('standard', 56, 72000)]:
            projection = first['projections'][tier]
            total = 5400 + 1.10*(32000 + groups*100 + 4800 + 120 + 600)
            self.assertAlmostEqual(projection['total_s'], total)
            self.assertAlmostEqual(projection['card_hours'], total/600)
            self.assertEqual(projection['limit_s'], cap)
            boundary = six.START + cap - total
            self.assertEqual(six.plan(clocks, boundary-.01)['tier'], tier)
            expected = 'standard' if tier == 'large' else 'BLOCKED'
            self.assertEqual(six.plan(clocks, boundary+.01)['tier'], expected)
        for invalid in (0., -1., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                six.plan(dict(clocks, step=invalid), six.START)
        for stamp in (six.START-1, six.END+1):
            with self.assertRaises(ValueError):
                six.plan(clocks, stamp)


class DispatchTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.folder = root/'gsc11-qualification'
        self.formal = root/'RUN-001'
        self.release = root/'release'
        self.release.mkdir()
        self.enterContext(patch.multiple(six.job, RELEASE=self.release, FORMAL=self.formal))
        self.enterContext(patch.object(six, 'PREFLIGHT', self.folder))
        self.enterContext(patch.dict(os.environ, GSC_LAYOUT='six'))
        if os.name == 'nt':
            self.enterContext(patch.object(six, 'publish', portable_publish))
            self.enterContext(patch.object(qualification, 'publish', portable_publish))
        self.clock = self.enterContext(patch.object(six.time, 'time', return_value=six.START+1200))
        self.enterContext(redirect_stdout(io.StringIO()))
        files = {}
        for name in ('implementation_audit.md', 'six_card_amendment.md'):
            path = self.release/name
            path.write_text('synthetic review')
            files[name] = six.job.sha(path)
        manifest = dict(protocol='EXP-002/v1.1', commit='a'*40, files=files)
        write(self.release/'release.json', manifest)
        self.dispatch = dict(protocol=manifest['protocol'], commit=manifest['commit'],
                             release_sha256=six.job.sha(self.release/'release.json'), review='PASS',
                             audit_sha256=files['implementation_audit.md'], layout='six',
                             pairs=['0,1', '2,3', '4,5'], seeds=list(SEEDS), model=MODEL,
                             window_start=six.START, runtime_seconds=72000, end=six.END,
                             run=str(self.formal), image='rlinfra V3', amendment_sha256=files['six_card_amendment.md'])
        write(self.release/'dispatch.json', self.dispatch)
        self.checksum = six.job.sha(self.release/'dispatch.json')
        os.environ['GSC_FREEZE'] = self.checksum
        self.enterContext(patch.object(six.job, 'verify_inputs', return_value={'free_bytes': 1 << 40}))
        self.enterContext(patch.object(six.job, 'run_phase', side_effect=self.phase))
        parity = dict(exact=True, status='COMPLETE', seeds=[dict(seed=s) for s in SEEDS])
        self.enterContext(patch.dict(sys.modules, compare11=SimpleNamespace(compare=lambda a, b: parity)))
        self.calls = []
        self.failure = None

    def phase(self, name, attempt, root, deadline, *, engineering=None):
        self.assertEqual(root, self.folder)
        self.assertEqual(deadline, six.END)
        self.assertTrue(attempt.is_relative_to(self.folder))
        self.calls.append(name)
        if name == self.failure:
            raise InterruptedError('synthetic interruption')
        if name == 'gate':
            for slot, widths in enumerate(([1, 4], [2], [8])):
                write(attempt/f'gate_{slot}.json', dict(widths=widths, gradients={'3': {}, '8': {}, '1024': {}}))
                for width in widths:
                    maxima = {str(size): [0., 0.] for size in (32, 128, 512, 1024)}
                    write(attempt/f'parity_{width}.json', dict(width=width, maxima=maxima))
            return
        entry, path, args = engineering
        work = Path(path)
        self.assertTrue(work.is_relative_to(self.folder))
        for slot, seed in enumerate(SEEDS):
            self.assertEqual(pair_for(slot), self.dispatch['pairs'][slot])
            case = work/str(seed)
            if entry == 'short_probe11.py':
                write(work/f'trace_{slot}.json', dict(valid_tokens=32))
                write(work/f'short_{slot}.json', dict(seed=seed, parameters=596049920, master_sgd_slots=310,
                      replay=dict(tokens=32, max_abs=0.), short=[dict(rel_l2=0.)]*8,
                      shift=[dict(max_error=0.)]*4, arm_delta=[dict(difference_relative_to_larger_arm=0.)]*4))
            elif entry == 'smoke11.py':
                self.assertIn('--deterministic', args)
                smoke(case, seed, slot, int(args[0]), '--continuous' in args)
            elif entry == 'probe11.py':
                probe(case, seed, slot)
            else:
                self.assertEqual(entry, 'eval_probe11.py')
                evaluate(case, seed, slot, int(args[0]))

    def test_dispatch_pins_release_and_amendment(self):
        self.assertEqual(six.verify_dispatch(self.release, self.checksum), self.dispatch)
        with self.assertRaises(ValueError):
            six.verify_dispatch(self.release, '0'*64)
        path = self.release/'dispatch.json'
        for change in ({'review': 'PENDING'}, {'runtime_seconds': 108000}, {'layout': 'four'},
                       {'pairs': ['0,1', '0,2', '0,3']}, {'amendment_sha256': '0'*64}):
            path.write_text(json.dumps(dict(self.dispatch, **change)))
            with self.subTest(change=change), self.assertRaises(ValueError):
                six.verify_dispatch(self.release, six.job.sha(path))
        (self.release/'implementation_audit.md').write_text('changed')
        with self.assertRaises(ValueError):
            six.job.verify_release(self.release)

    def test_real_qualification_tree_resume_and_decision_corruption(self):
        self.failure = 'gram'
        with self.assertRaises(InterruptedError):
            six.preflight(self.dispatch)
        old, = (self.folder/'invocations').glob('*/interruption.json')
        self.assertFalse((self.folder/'stop.json').exists())
        self.failure = None
        self.clock.return_value += 600
        result = six.preflight(self.dispatch)
        self.assertTrue(old.is_file())
        self.assertEqual(self.calls, ['gate', 'short', 'continuous', 'first', 'restarted', 'gram', 'gram',
                                      'eval_initial', 'eval_a2', 'eval_b2'])
        self.assertEqual(result['forecast']['fixed_s'], 7200)
        self.assertEqual(result['tier'], 'large')
        self.assertEqual(result['qualification_sha256'], digest(read(self.folder/'qualification.json')))
        self.assertEqual(six.validate_decision(self.release, self.checksum), result)
        self.clock.return_value += 60
        self.assertEqual(six.preflight(self.dispatch), result)
        self.assertEqual(len(self.calls), 10)
        self.assertFalse(self.formal.exists())
        for name, field, changed in [('decision', 'tier', 'standard'), ('qualification', 'timings', {}),
                                     ('sealed', 'decision', '0'*64)]:
            path = self.folder/f'{name}.json'
            original = path.read_bytes()
            path.write_text(json.dumps(dict(read(path), **{field: changed})))
            with self.subTest(name=name), self.assertRaises(ValueError):
                six.validate_decision(self.release, self.checksum)
            path.write_bytes(original)

    def test_interrupted_publication_keeps_original_timing_cutoff(self):
        original = six.publish

        def interrupt(path, data):
            if path == self.folder/'sealed.json':
                raise InterruptedError('lost controller during publication')
            original(path, data)

        with patch.object(six, 'publish', interrupt), self.assertRaises(InterruptedError):
            six.preflight(self.dispatch)
        decision = read(self.folder/'decision.json')
        self.assertFalse((self.folder/'sealed.json').exists())
        previous_calls = self.calls.copy()
        self.clock.return_value += 600
        self.assertEqual(six.preflight(self.dispatch), decision)
        self.assertEqual(self.calls, previous_calls)
        self.assertEqual(six.validate_decision(self.release, self.checksum), decision)

    def test_insufficient_time_persists_blocked_decision(self):
        self.clock.return_value = six.END - 60
        with self.assertRaisesRegex(ValueError, 'Neither frozen tier'):
            six.preflight(self.dispatch)
        self.assertEqual(read(self.folder/'stop.json')['status'], 'BLOCKED')
        self.assertEqual(read(self.folder/'decision.json')['tier'], 'BLOCKED')
        self.assertFalse((self.folder/'sealed.json').exists())
        with self.assertRaises(RuntimeError):
            six.preflight(self.dispatch)


if __name__ == '__main__':
    unittest.main()
