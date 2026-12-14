"""Local CPU tests for the two-host one-step author_smoke pressure runner."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import copy
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
import paired_training as paired
import probe_paired_step as probe
import verify_case
import verify_inputs
from build_data import encode, sha
from interfaces import decode
from policy import seed_for
from recovery_gate import TrialLearner
from training import publish, read


class Tokenizer:
    eos_token_id = 3

    def get_vocab(self):
        return {str(i): i for i in range(8)}

    def decode(self, tokens, **_options):
        return '<answer>1+2+3+4</answer>' if tokens == [4] else '<answer>1+2+3-4</answer>'


class PressureTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root/'data'
        self.data.mkdir()
        self.seed = probe.SEEDS[0]
        self.case = self.root/'cases'/probe.MODEL/str(self.seed)
        self.row = dict(semantic_id='smoke', numbers=[1, 2, 3, 4], target=10, interface='tags')
        self.prompt = [1, 2]
        self.tokenizer = Tokenizer()
        self.model = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            self.model.weight.fill_(.25)
        for path, value in (('smoke.jsonl', self.row), (probe.MODEL+'_smoke.jsonl', self.prompt)):
            (self.data/path).write_bytes(encode(value)+b'\n')
        publish(self.data/'weights.json', {probe.MODEL: dict(path='synthetic')})
        publish(self.data/'data_manifest.json', dict(splits=dict(smoke=dict(source='author_smoke',
                sha256=sha(self.data/'smoke.jsonl')))))
        publish(self.data/f'{probe.MODEL}.json', dict(splits=dict(smoke=dict(
                sha256=sha(self.data/f'{probe.MODEL}_smoke.jsonl')))))
        pins = {p.name: sha(p) for p in self.data.glob('*.json')}
        self.enterContext(patch.object(verify_inputs, 'MANIFESTS', pins))
        self.enterContext(patch.object(paired, 'DATA', self.data))
        self.enterContext(patch.object(paired, 'load', side_effect=lambda *_: copy.deepcopy(self.model)))
        self.enterContext(patch.object(paired, 'accumulate_group', self.accumulate))
        self.enterContext(patch.object(paired, 'generate', self.generate))
        self.enterContext(patch.object(torch, 'npu', create=True, new=SimpleNamespace(
            reset_peak_memory_stats=lambda _: None, max_memory_allocated=lambda i: i+10)))
        self.enterContext(patch.object(paired, 'rows', side_effect=AssertionError('Opened training data')))
        self.enterContext(patch.object(verify_case, 'rows', side_effect=AssertionError('Opened training data')))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.draws = {'A': [], 'B': []}
        self.backward = {'A': 0, 'B': 0}
        self.fault = None

    def generate(self, sampler, tokenizer, valid, prompt, question, width, *, seed, purpose):
        self.assertEqual((question, prompt, width, purpose), (self.row, self.prompt, 2, 'training'))
        self.draws[sampler.arm].append(seed)
        seeds = [seed_for(seed, purpose, question['semantic_id'], offset) for offset in range(0, 8, 2)]
        mixed = seed % 2 == 0 and self.fault != 'empty'
        outcomes, parts = [], []
        for _ in range(4):
            ids = torch.tensor([[[4 if mixed else 5], [5]], [[3], [3]]])
            weights = torch.full((2, 2, 8), .125)
            for lane in range(2):
                result = decode(tokenizer, valid, ids[:, lane, 0].tolist(), question)
                result['q_sha256'] = paired.tensor_hash(weights[:, lane])
                outcomes.append(result)
            if sampler.arm == 'B' and (self.fault == 'q' or (self.fault == 'replay' and len(self.draws['B']) > 8)):
                weights[0, 0, 1] = .0625
            parts.append((ids, weights, [2, 2]))
        return outcomes, parts, seeds, 0.

    def accumulate(self, model, prompt, parts, rewards, arm, gradients):
        self.backward[arm] += 1
        if not gradients:
            gradients['weight'] = torch.zeros_like(model.weight, dtype=torch.float32)
        gradients['weight'].add_(1. if arm == 'A' else -2.)

    def run_workers(self):
        question, prompt, info = probe.smoke_inputs(self.data)

        def run(arm):
            pair = paired.Pair(self.root/'receipts'/str(self.seed), arm, timeout=6)
            sampler = copy.deepcopy(self.model)
            sampler.arm = arm
            with pair.guard():
                return probe.execute(self.root, pair, self.seed, info, sampler, self.tokenizer, question, prompt)

        with ThreadPoolExecutor(max_workers=2) as pool:
            return [pool.submit(run, arm) for arm in ('A', 'B')]

    def test_single_step_uses_real_optimizer_and_checkpoint(self):
        first, second = self.run_workers()
        report = first.result()
        self.assertEqual(report, second.result())
        self.assertEqual(report, read(self.case/'engineering_summary.json'))
        self.assertEqual((report['steps'], report['groups'], report['responses']), (1, 8, 64))
        self.assertEqual((report['mixed_groups'], report['correct'], report['valid_tokens']), (4, 16, 128))
        self.assertEqual(self.backward, {'A': 4, 'B': 4})
        self.assertTrue(report['signal'])
        self.assertEqual(paired.UPDATES, 64)
        plan = read(self.case/'schedule.json')
        check = read(self.case/'checkpoints/step_01.json')
        for arm, stats in report['arms'].items():
            seeds = [entry['engineering_seed'] for entry in plan]
            self.assertEqual(self.draws[arm], seeds*2)
            self.assertEqual(stats['denominator'], 128)
            self.assertEqual(stats['counts'], [16]*8)
            self.assertEqual(stats['update']['valid_tokens'], 128)
            self.assertGreater(stats['update']['norm'], 0.)
            self.assertGreater(stats['update']['delta_l2'], 0.)
            self.assertEqual(stats['recovery']['verified_groups'], 8)
            entry = check[arm]
            self.assertEqual(entry['metadata']['traces'], [report['update_sha256']])
            self.assertEqual(stats['recovery']['bf16_sha256'], entry['bf16'])
            restored = TrialLearner(copy.deepcopy(self.model))
            restored.restore(self.case/'checkpoints'/entry['path'], entry['sha256'], entry['metadata'])
            expected = .25 - .01*(4 if arm == 'A' else -8)/128
            torch.testing.assert_close(restored.master['weight'], torch.full((2, 2), expected), rtol=0, atol=1e-7)
        self.assertFalse((self.case/'checkpoints/step_08.json').exists())
        self.assertFalse((self.case/'outcome.json').exists())
        self.assertFalse((self.root/'runs').exists())

    def test_empty_batch_retains_true_denominator_and_zero_sgd(self):
        self.fault = 'empty'
        report = self.run_workers()[0].result()
        self.assertFalse(report['signal'])
        self.assertEqual(report['mixed_groups'], 0)
        self.assertEqual(self.backward, {'A': 0, 'B': 0})
        for arm in report['arms'].values():
            self.assertEqual(arm['denominator'], 128)
            self.assertEqual(arm['update']['delta_l2'], 0.)

    def test_wrong_pair_hash_stops_before_sgd(self):
        self.fault = 'q'
        workers = self.run_workers()
        self.assertTrue(all(isinstance(f.exception(), RuntimeError) for f in workers))
        self.assertFalse((self.case/'logs/update_01.json').exists())
        self.assertFalse((self.case/'engineering_summary.json').exists())

    def test_wrong_hash_after_restore_keeps_original_checkpoint(self):
        self.fault = 'replay'
        workers = self.run_workers()
        self.assertTrue(all(isinstance(f.exception(), RuntimeError) for f in workers))
        self.assertTrue((self.case/'checkpoints/step_01.json').exists())
        self.assertFalse((self.case/'engineering_summary.json').exists())

    def test_changed_smoke_and_assignment(self):
        self.assertEqual(probe.jobs(self.seed), {self.seed: '2,3'})
        self.assertEqual(list(probe.jobs().values()), ['0,1', '0,2', '0,3'])
        schedules = [probe.schedule(seed, [self.row]) for seed in probe.SEEDS]
        self.assertEqual([plan[0]['engineering_seed'] for plan in schedules], list(probe.SEEDS))
        self.assertEqual(len({row['engineering_seed'] for plan in schedules for row in plan}), 24)
        (self.data/'smoke.jsonl').write_bytes(b'{}\n')
        with self.assertRaisesRegex(ValueError, 'Wrong engineering split'):
            probe.smoke_inputs(self.data)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
