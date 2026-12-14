"""CPU smoke parity, including actual process boundaries and paired checkpoint files."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

import compare11
import smoke11
from runtime11 import MODEL, SEEDS, digest, read
from test_train11 import Tokenizer, accumulate, model, portable_publish, rollout, tr


def prepare(slot):
    row = dict(semantic_id='synthetic', numbers=[1, 2, 3, 4], target=10, interface='tags', mixed=True)
    return row, [4], {'source': 'author_smoke'}, model(), Tokenizer(), {1, 2, 7}


def draw(*args, legacy=False):
    trace, parts = rollout(*args)
    for i, part in enumerate(trace['normalization']):
        part.update(normalization_error=[[0., 0.]]*2, rounding_error=[[0., 0.]]*2)
        if not legacy:
            part.update(shape=[2, 2, 151936], raw_sha256=digest(['raw', i]))
    if not legacy:
        streams = [dict(device='cpu', seed=seed, draws=16, start='aa', end='bb') for seed in trace['seeds']]
        trace['rng'] = dict(torch=str(torch.__version__), streams=streams)
    return trace, parts


def phase(root, steps, *, continuous=False, sample=draw, slots=range(3), deterministic=False):
    portable_publish(root/'sources.json', {'code': 'synthetic'})
    with (patch.multiple(smoke11, prepare=prepare, publish=portable_publish),
          patch.multiple(tr, publish=portable_publish, draw=sample, load=model, _accumulate=accumulate),
          redirect_stdout(io.StringIO())):
        for slot in slots:
            smoke11.main(root, slot, steps, continuous=continuous, deterministic=deterministic)


class CompareTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)
        cls.continuous = cls.root / 'continuous'
        cls.restarted = cls.root / 'restarted'
        phase(cls.continuous, 2, continuous=True)
        child = ('from test_compare11 import Path, phase, sys\n'
                 'phase(Path(sys.argv[1]), int(sys.argv[2]))')
        for steps in (1, 2):
            subprocess.run([sys.executable, '-B', '-c', child, str(cls.restarted), str(steps)],
                           check=True, cwd=Path(__file__).parent)

    def test_three_seeds_in_independent_processes(self):
        path = self.root / 'report.json'
        with redirect_stdout(io.StringIO()):
            code = compare11.main([str(self.continuous), str(self.restarted), '--output', str(path)])
        report = read(path)
        self.assertEqual(code, 0, report)
        self.assertTrue(report['exact'])
        self.assertEqual([r['seed'] for r in report['seeds']], list(SEEDS))
        for row in report['seeds']:
            first, second = row['continuous'], row['restarted']
            self.assertEqual(len(set(first['processes'] + second['processes'])), 3)
            self.assertNotEqual(first['indexes'], second['indexes'])
            self.assertEqual(first['steps'], second['steps'])
            self.assertEqual(len(first['steps']), 2)
            for step in first['steps']:
                self.assertIn('raw_rows', step)
                self.assertIn('rng', step)
                self.assertNotEqual(step['A.master_sha256'], step['B.master_sha256'])
        with self.assertRaises(FileExistsError):
            compare11.main([str(self.continuous), str(self.restarted), '--output', str(path)])
        self.assertEqual(read(path), report)

    def test_strict_mode_is_recorded_before_sampling(self):
        root = self.root / 'strict'
        self.addCleanup(torch.set_deterministic_debug_mode, torch.get_deterministic_debug_mode())

        def strict_draw(*args):
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
            self.assertFalse(torch.is_deterministic_algorithms_warn_only_enabled())
            return draw(*args)

        phase(root, 1, deterministic=True, sample=strict_draw, slots=[0])
        identity = read(root / str(SEEDS[0]) / 'training_identity.json')['identity']
        self.assertTrue(identity['smoke']['deterministic'])
        self.assertFalse(identity['smoke']['warn_only'])

    def test_restart_requires_a_new_process_and_completed_first_step(self):
        root = self.root / 'single'
        with self.assertRaises(FileNotFoundError):
            smoke11.main(root, 0, 2)
        with self.assertRaises(ValueError):
            smoke11.main(root, 0, 1, continuous=True)
        phase(root, 1, slots=[0])
        with self.assertRaisesRegex(ValueError, 'separate process'):
            smoke11.main(root, 0, 2)
        with self.assertRaisesRegex(ValueError, 'fresh case'):
            smoke11.main(root, 0, 2, continuous=True)
        self.assertFalse((root/str(SEEDS[0])/'checkpoints/step_02.json').exists())

    def test_legacy_comparison_reports_only_shared_evidence(self):
        legacy = self.root / 'legacy'
        sources = {'older': True}
        portable_publish(legacy/'sources.json', sources)
        with (patch.multiple(tr, load=model, _accumulate=accumulate, publish=portable_publish,
                             draw=lambda *args: draw(*args, legacy=True)), redirect_stdout(io.StringIO())):
            for slot, seed in enumerate(SEEDS):
                base, prompt, pins, sampler, tokenizer, valid = prepare(slot)
                questions = [dict(base, semantic_id=digest([base['semantic_id'], 'smoke', i])) for i in range(16)]
                identity = dict(engineering=True, model=MODEL, seed=seed, pins=pins, sources=sources)
                case = legacy / str(seed)
                for steps in (1, 2):
                    result = tr.train(case, identity, seed, sampler, tokenizer, valid, questions,
                                      [prompt]*16, steps, engineering=True)
                    portable_publish(case / f'result_{steps}.json', result)
        report = compare11.compare(self.continuous, legacy)
        self.assertEqual(report['status'], 'PARTIAL', report)
        self.assertFalse(report['exact'])
        for row in report['seeds']:
            self.assertEqual(row['differences'], [])
            self.assertIn('step_1.rng', row['unavailable'])
            self.assertIn('step_2.raw_rows', row['unavailable'])
            self.assertIn('B.bf16_sha256', row['restarted']['steps'][1])

    def test_one_ulp_hidden_by_bf16_and_changed_streams(self):
        changed = self.root / 'changed'
        original = tr._update
        calls = 0

        def perturb(learner, *args):
            nonlocal calls
            info = original(learner, *args)
            calls += 1
            if calls % 4 == 0:  # B arm, step 2 only
                with torch.no_grad():
                    value = learner.master['weight'][0, 0]
                    value.copy_(torch.nextafter(value, torch.zeros_like(value)))
                info['state'] = tr._model_receipt(learner)
            return info

        def different_draw(*args):
            trace, parts = draw(*args)
            trace['rng']['streams'][2]['end'] = 'cc'
            trace['normalization'][1]['raw_sha256'] = digest('changed')
            return trace, parts

        with patch.object(tr, '_update', perturb):
            phase(changed, 2, continuous=True, sample=different_draw)
        report = compare11.compare(changed, self.restarted)
        self.assertEqual(report['status'], 'FAILED')
        for row in report['seeds']:
            self.assertIn('step_1.raw_rows', row['differences'])
            self.assertIn('step_2.rng', row['differences'])
            self.assertIn('step_2.B.master_sha256', row['differences'])
            self.assertNotIn('step_2.B.bf16_sha256', row['differences'])
            self.assertNotIn('step_1.B.master_sha256', row['differences'])

    def test_corruption_is_preserved_and_other_seeds_still_checked(self):
        bad = self.root / 'bad'
        shutil.copytree(self.restarted, bad)
        folder = bad/str(SEEDS[0])/'checkpoints'
        path = folder/read(folder/'step_02.json')['directory']/'B.pt'
        corrupted = b'!' + path.read_bytes()[1:]
        path.write_bytes(corrupted)
        result = bad / str(SEEDS[1]) / 'result_2.json'
        data = read(result)
        data['resumed_index_sha256'] = digest('wrong index')
        result.write_text(json.dumps(data))
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(compare11.main([str(self.continuous), str(bad)]), 1)
        report = json.loads(out.getvalue())
        self.assertEqual(report['status'], 'FAILED')
        self.assertIn('checkpoint', report['seeds'][0]['errors'][0])
        self.assertIn('parent index', report['seeds'][1]['errors'][0])
        self.assertEqual(report['seeds'][2]['errors'], [])
        self.assertEqual(path.read_bytes(), corrupted)


if __name__ == '__main__':
    unittest.main()
