"""CPU-only regression tests. All synthetic outputs live in a temporary directory."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import preflight_8card as chain
from build_data import record, rows, sha
from merge_parity import merge
from parity import check_coverage
from reward_gate import arms, decode_outcome, summarize
from validate_8card_plan import validate
from verify_archive import restore_data
from verify_inputs import BATCHES, LENGTHS, MODELS


def fake_parity(folder, model, batches, prompt):
    folder.mkdir()
    summary = []
    for batch in batches:
        raw = dict(prompt=prompt, ids=[[1] * batch] * 1024, metrics=[[[0] * 5] * batch] * 1024)
        (folder / f'{model}_{batch}.json').write_text(json.dumps(raw))
        for length in LENGTHS:
            summary.append(dict(model=model, batch=batch, length=length, q_sha256='a' * 64,
                                max_abs=0, max_tv=0, max_kl=0, max_row_error=0))
    check_coverage(summary, [model], batches)
    record(folder / 'summary.json', summary)
    record(folder / 'worker.json', {})
    record(folder / 'environment.json', {})
    return summary


def fake_gradient(folder, name):
    folder.mkdir()
    info = dict(short={}, long={}, batch=8)
    for arm in arms(name):
        stats = dict(q_sha256='a' * 64, norm=1, elements=1, tensors=1, data={'param': [1.]})
        record(folder / f'{name}_8_{arm}_long.json', stats)
        record(folder / f'{name}_{arm}_short.json', dict(cached=stats))
        info['short'][arm] = {}
        info['long'][arm] = stats
    record(folder / 'summary.json', dict(scalar_grad_error=0, models={name: info}))


class TestTokenizer:
    eos_token_id = 151643

    def get_vocab(self):
        return {str(i): i for i in [*range(128), 151643, 151645]}

    def decode(self, ids, **kwargs):
        return ''.join('<|im_end|>' if i == 151645 else chr(i) for i in ids)


def group(name, row, index, correct):
    def item(text):
        tokenizer = TestTokenizer()
        tokens = list(text.encode()) + [tokenizer.eos_token_id]
        result = decode_outcome(tokenizer, set(tokenizer.get_vocab().values()), tokens, row)
        return dict(result, q_sha256='b' * 64)

    good, bad = item(row['proof']), item('?')
    gradients = {arm: 1. for arm in arms(name)} if 0 < correct < 8 else {}
    return dict(index=index, model=name, semantic_id=row['semantic_id'], row_error=0, gradients=gradients,
                outcomes=[good] * correct + [bad] * (8 - correct))


class TestEightCard(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.plan = validate(chain.ROOT / 'device_plan_8card.json')

    def test_reject_overlap_and_missing_batches(self):
        for key, value in [('devices', [1, 2]), ('batches', [1, 1]), ('reward_start', 16)]:
            with self.subTest(key=key):
                plan = deepcopy(self.plan)
                plan['preflight_pairs'][0][key] = value
                path = self.path / f'{key}.json'
                record(path, plan)
                with self.assertRaises(ValueError):
                    validate(path)

    def test_two_model_merge_and_rejections(self):
        inputs = [self.path / name for name in MODELS]
        for name, folder in zip(MODELS, inputs, strict=True):
            result = fake_parity(folder, name, BATCHES, [1])
            self.assertEqual(len(result), 16)
        merged = self.path / 'merged'
        merge(inputs, merged)
        self.assertEqual(len(list(merged.glob('Qwen*.json'))), 8)
        self.assertEqual(len(json.loads((merged / 'summary.json').read_text())), 32)
        for broken in (inputs[:1], inputs * 2):
            with self.assertRaises(ValueError):
                merge(broken, self.path / 'rejected')
        with self.assertRaises(ValueError):
            check_coverage(result[:-1] + result[:1], [MODELS[1]], BATCHES)

    def test_thresholds(self):
        row = dict(numbers=[2, 2], target=4, reference='2+2', proof='2*2', semantic_id='test')
        for counts, expected in [([2] * 6 + [1], True), ([2] * 5 + [1, 1], False), ([3] * 6, False)]:
            groups = [group(MODELS[0], row, i, n) for i, n in enumerate(counts + [0] * (32 - len(counts)))]
            self.assertEqual(summarize(MODELS[0], groups, [row] * 32, TestTokenizer())['passed'], expected)

    def test_reject_corrupted_evidence(self):
        row = dict(numbers=[2, 2], target=4, reference='2+2', proof='2*2', semantic_id='test')
        groups = [group(MODELS[0], row, i, 2 if i < 7 else 0) for i in range(32)]
        for key, bad in [('tokens', []), ('tokens', [50, 43, 50, 151645]), ('token_sha256', 'a' * 64),
                         ('tokens', [50, 43, 50, 151645, 63, 151643]), ('q_sha256', 'broken')]:
            changed = deepcopy(groups)
            changed[0]['outcomes'][0][key] = bad
            with self.subTest(key=key, value=bad), self.assertRaises(ValueError):
                summarize(MODELS[0], changed, [row] * 32, TestTokenizer())
        groups[-1]['gradients'] = {'A': 1., 'B': 1.}
        with self.assertRaises(ValueError):
            summarize(MODELS[0], groups, [row] * 32, TestTokenizer())

    def test_subprocess_failure_stops_chain(self):
        def fail(out, stage, jobs):
            self.assertEqual(stage, 'parity')
            jobs[0]['args'] = [str(Path(__file__).resolve()), '--fail-test']
            real_runner(out, stage, jobs[:1])

        real_runner = chain.run_parallel
        out = self.path / 'attempt'
        with patch.object(chain, 'prepare'), patch.object(chain, 'run_parallel', fail):
            with self.assertRaisesRegex(RuntimeError, 'exited 17'):
                chain.run(out, self.plan)
            saved = (out / 'run_manifest.json').read_bytes()
            self.assertEqual(json.loads(saved)['status'], 'BLOCKED')
            self.assertFalse((out / 'gradient').exists())
            with self.assertRaises(FileExistsError):
                chain.run(out, self.plan)
            self.assertEqual(saved, (out / 'run_manifest.json').read_bytes())

    def test_end_to_end_with_synthetic_worker_outputs(self):
        def workers(out, stage, jobs):
            self.assertEqual(len(jobs), 2 if stage in ('gradient', 'recovery') else 4)
            for job in jobs:
                name = job['model']
                folder = out / job['folder']
                prompts = rows(out / 'data' / f'{name}_validation.jsonl')
                args = job['args']
                if stage == 'parity':
                    sizes = [int(args[i+1]) for i, arg in enumerate(args) if arg == '--batch']
                    fake_parity(folder, name, sizes, prompts[0])
                elif stage == 'gradient':
                    fake_gradient(folder, name)
                elif stage == 'reward':
                    self.assertEqual(args[3], '8')
                    folder.mkdir()
                    questions = rows(out / 'data/validation.jsonl')
                    start = int(args[2])
                    for i in range(start, start + 16):
                        item = group(name, questions[i], i, 1)
                        record(folder / f'group_{i:02d}.json', dict(item, prompt=prompts[i]))
                else:
                    folder.mkdir()
                    states = {}
                    for arm in arms(name):
                        path = folder / f'{arm}.pt'
                        path.write_bytes(b'fixture')
                        states[arm] = dict(sha256=sha(path), step=dict(valid_tokens=64, delta_l2=0.01))
                    record(folder / 'summary.json', dict(model=name, arms=states, token_counts=[8] * 8,
                                                         replayed_after_restore=8))

        out = self.path / 'simulated'
        with patch.object(chain, 'prepare', lambda path: restore_data(chain.ROOT, path)), \
                patch.object(chain, 'load_tokenizer', return_value=TestTokenizer()), \
                patch.object(chain, 'run_parallel', workers):
            chain.run(out, self.plan)
        result = json.loads((out / 'run_manifest.json').read_text())
        self.assertEqual(result['passed'], ['parity', 'gradient', 'reward', 'recovery'])
        self.assertEqual(result['status'], 'GATES_PASSED')
        self.assertEqual(result['training_updates'], 0)


if __name__ == '__main__':
    import os
    import sys
    if sys.argv[1:] == ['--fail-test']:
        sys.exit(17 if os.environ['ASCEND_RT_VISIBLE_DEVICES'] == '0,1' else 18)
    unittest.main()
