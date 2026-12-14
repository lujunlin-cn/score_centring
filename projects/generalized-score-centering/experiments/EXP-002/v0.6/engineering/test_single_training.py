"""CPU-only regression tests for the isolated four-card single-host entry."""
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import chdir, redirect_stdout
from copy import deepcopy
import io
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code'))
import accelerated_learner
import build_data
import linked_sampling
import paired_training
import policy
import single_training as single
import verify_inputs
from build_data import MODELS, sha
from interfaces import decode
from training import publish, read


class PrefetchTests(unittest.TestCase):
    def test_order_and_limit(self):
        for depth in (1, 2):
            with self.subTest(depth=depth), ThreadPoolExecutor(max_workers=1) as pool:
                submitted = []
                submit = pool.submit

                def track(fn, pos):
                    submitted.append(pos)
                    return submit(fn, pos)

                pool.submit = track
                items = []
                for pos, item, wait in single.prefetched(lambda i: i*i, 8, 16, pool, depth=depth):
                    self.assertGreaterEqual(wait, 0)
                    self.assertEqual(item, pos*pos)
                    self.assertEqual(submitted, list(range(8, min(pos+depth+1, 16))))
                    items.append(pos)
                self.assertEqual(items, list(range(8, 16)))

    def test_failure_is_propagated(self):
        with ThreadPoolExecutor(max_workers=1) as pool:
            with self.assertRaises(ZeroDivisionError):
                list(single.prefetched(lambda i: 1/(i-2), 0, 4, pool, depth=2))


class SingleTrainingTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(chdir(self.root))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES='0,1'))
        data = self.root/'data'
        data.mkdir()
        question = dict(semantic_id='smoke', numbers=[1, 2, 3, 4], target=10, interface='tags')
        publish(data/'smoke.jsonl', question)
        publish(data/'data_manifest.json', dict(splits=dict(smoke=dict(source='author_smoke',
                sha256=sha(data/'smoke.jsonl')))))
        for model in MODELS:
            publish(data/f'{model}_smoke.jsonl', [1, 2])
            publish(data/f'{model}.json', dict(splits=dict(smoke=dict(sha256=sha(data/f'{model}_smoke.jsonl')))))
        publish(data/'weights.json', {model: dict(path='cpu-fixture') for model in MODELS})
        self.enterContext(patch.object(verify_inputs, 'MANIFESTS', {p.name: sha(p) for p in data.glob('*.json')}))
        self.enterContext(patch.object(build_data, 'CORPUS', self.root))
        model = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            model.weight.fill_(.25)
        self.enterContext(patch.object(policy, 'load', side_effect=lambda *a, **kw: deepcopy(model)))
        self.enterContext(patch.object(torch, 'npu', create=True, new=SimpleNamespace(
            reset_peak_memory_stats=lambda i: None, max_memory_allocated=lambda i: i+10,
            synchronize=lambda i: None, device_count=lambda: 2)))
        tokenizer = SimpleNamespace(eos_token_id=151645, get_vocab=lambda: {'ok': 4, 'bad': 5, 'eos': 151645},
            decode=lambda tokens, **kw: '<answer>1+2+3+4</answer>' if tokens == [4] else '<answer>1+2+3-4</answer>')
        self.enterContext(patch.object(AutoTokenizer, 'from_pretrained', return_value=tokenizer))
        self.enterContext(patch.object(paired_training, 'generate', self.generate))
        self.enterContext(patch.object(linked_sampling, 'generate', self.generate))
        self.enterContext(patch.object(accelerated_learner, 'accumulate_group', self.accumulate))
        self.generated, self.uses = [], []
        self.corrupt_q = False

    def generate(self, sampler, tokenizer, valid, prompt, question, width, *, seed, purpose,
                 mode='fused', statistics=None):
        self.generated.append((mode, seed))
        seeds = [policy.seed_for(seed, purpose, question['semantic_id'], i) for i in range(0, 8, 2)]
        outcomes, parts = [], []
        for i in range(4):
            ids = torch.tensor([[[4 if seed % 2 == 0 else 5], [5]], [[151645], [151645]]])
            q = torch.zeros(2, 2, policy.VOCAB)
            q[:, :, [4, 5, 151645]] = torch.tensor([.25, .25, .5])
            for lane in range(2):
                outcome = decode(tokenizer, valid, ids[:, lane, 0].tolist(), question)
                outcome['q_sha256'] = paired_training.tensor_hash(q[:, lane])
                outcomes.append(outcome)
            if self.corrupt_q and mode == 'fused':
                q[0, 0, 4] = .5
            parts.append((ids, q, [2, 2]))
        return outcomes, parts, seeds, 0.

    def accumulate(self, model, prompt, parts, rewards, arm, values):
        self.uses.append((arm, id(parts)))
        if not values:
            values['weight'] = torch.zeros_like(model.weight, dtype=torch.float32)
        values['weight'].add_(1 if arm == 'A' else -2)

    def execute(self, name, model=0, groups=8, reference=None):
        out = self.root/name
        out.mkdir()
        single.run(SimpleNamespace(model=model, output=out, seed=single.SEEDS[0], groups=groups,
                                   prefetch=2, mode='copy', code=Path('code'), reference=reference))
        return read(out/'summary.json')

    def test_shared_arms_and_recovery(self):
        report = self.execute('paired')
        self.assertEqual(report['replayed'], 8)
        self.assertEqual(len(self.generated), 16)
        self.assertEqual([seed for mode, seed in self.generated], [single.SEEDS[0]+3*i for i in range(8)]*2)
        self.assertEqual(len(self.uses), 8)
        for a, b in zip(self.uses[::2], self.uses[1::2]):
            self.assertEqual((a[0], b[0]), ('A', 'B'))
            self.assertEqual(a[1], b[1])
        step = report['update']
        self.assertEqual((step['correct'], step['mixed_groups'], step['valid_tokens']), (16, 4, 128))
        self.assertEqual(step['arms']['A']['norm'], 8/128)
        self.assertEqual(step['arms']['B']['norm'], 16/128)
        self.assertTrue(report['recovery']['optimizer_verified'])
        self.assertNotEqual(*report['recovery']['master_sha256'].values())
        self.execute('second', reference=self.root/'paired')

    def test_existing_paired_receipts(self):
        import probe_paired_step

        root = self.root/'paired06-tri-01'
        seed = single.SEEDS[0]
        question, prompt, inputs = probe_paired_step.smoke_inputs(Path('data'))
        tokenizer = AutoTokenizer.from_pretrained('cpu-fixture')

        def previous(arm):
            pair = paired_training.Pair(root/'receipts'/str(seed), arm, timeout=10)
            with pair.guard():
                return probe_paired_step.execute(root, pair, seed, inputs,
                    policy.load(MODELS[0], 0), tokenizer, question, prompt)

        with patch.object(paired_training, 'load', policy.load), patch.object(paired_training, 'accumulate_group', self.accumulate):
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(previous, arm) for arm in ('A', 'B')]
                first, second = [future.result() for future in futures]
        self.assertEqual(first, second)
        report = self.execute('comparison', reference=root)
        self.assertEqual(report['update']['q_sha256'], first['q_sha256'])
        for arm in ('A', 'B'):
            self.assertEqual(report['recovery']['master_sha256'][arm], first['arms'][arm]['recovery']['master_sha256'])

    def test_short_profile_avoids_sgd(self):
        report = self.execute('partial', groups=2)
        self.assertEqual((report['steps'], report['replayed']), (0, 2))
        self.assertFalse((self.root/'partial/logs/update_01.json').exists())
        self.assertFalse(list((self.root/'partial/checkpoints').iterdir()))

    def test_large_one_arm(self):
        report = self.execute('large', model=1)
        self.assertEqual(list(report['update']['arms']), ['A'])
        self.assertEqual(report['replayed'], 8)

    def test_foreground_error_cancels_queued_groups_before_shutdown(self):
        # Complete the first draw immediately. Leave the next two queued so the
        # order of generator.close() and executor.__exit__ is deterministic.
        shutdown = []

        class Queue:
            def __enter__(self):
                self.pending = []
                return self

            def submit(self, draw, index):
                task = Future()
                if index == 0:
                    task.set_result(draw(index))
                else:
                    self.pending.append(task)
                return task

            def __exit__(self, *args):
                shutdown.append([job.cancelled() for job in self.pending])

        for module, method in ((single, 'archived_match'), (accelerated_learner, 'accumulate_group')):
            with (
                self.subTest(method=method),
                patch.object(single, 'ThreadPoolExecutor', return_value=Queue()),
                patch.object(module, method, side_effect=RuntimeError('foreground failure')),
                self.assertRaisesRegex(RuntimeError, 'foreground failure'),
            ):
                self.execute(method, groups=3)
        self.assertEqual(shutdown, [[True, True], [True, True]])

    def test_replay_detects_changed_q(self):
        self.corrupt_q = True
        with self.assertRaisesRegex(RuntimeError, 'Fused replay mismatch'):
            self.execute('bad', groups=2)
        self.assertFalse((self.root/'bad/summary.json').exists())


if __name__ == '__main__':
    unittest.main()
