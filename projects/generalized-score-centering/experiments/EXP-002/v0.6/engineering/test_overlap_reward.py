"""CPU tests on synthetic data, using the frozen generator, grader and merge checks."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import torch

import overlap_reward as overlap
from interfaces import draw_seed
from preflight_8card import verify_rewards


class Tokenizer:
    eos_token_id = 2

    def get_vocab(self):
        return {'wrong': 0, 'correct': 1, 'eos': 2}

    def decode(self, tokens, **kwargs):
        return '<answer>1+2+3+4</answer>' if tokens == [1] else '<answer>1+2+3-4</answer>'


class OverlapTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.name = overlap.MODELS[0]
        self.questions = [dict(semantic_id=str(i), numbers=[1, 2, 3, 4], target=10, interface='tags',
                               proof='1+2+3+4', reference='1+2+3+4') for i in range(32)]
        self.prompts = [[i] for i in range(32)]
        self.calls = []
        self.witnesses = []
        self.width = 2
        self.pair = self.root / 'reward' / 'pair_0_1'
        self.pair.mkdir(parents=True)
        self.sampling = patch('reward_gate.sample_microbatch', side_effect=self.sample)
        self.draw = self.sampling.start()
        self.addCleanup(self.sampling.stop)

    def sample(self, sampler, prompt, width, seed, eos):
        index = prompt[0]
        self.calls.append((index, seed))
        ids = torch.zeros(2, width, 1, dtype=torch.long)
        ids[1] = eos
        if index % 16 and seed == draw_seed('reward', str(index), 0):
            ids[0, 0] = 1
        return ids, torch.full((2, width, 4), .25)

    def check(self, prompt, parts, rewards, name):
        self.witnesses.append(prompt[0])
        self.assertEqual(len(parts), 8 // self.width)
        self.assertEqual(rewards, [1] + [0] * 7)
        return {arm: 1.5 for arm in overlap.arms(name)}

    def collect(self, output=None, start=0, check=None, source=None):
        with redirect_stdout(StringIO()):
            overlap.collect(self.name, start, self.width, output or self.pair, self.questions,
                            self.prompts, object(), Tokenizer(), check or self.check,
                            lambda: [11, 22], source=source)

    def test_overlap_and_frozen_merge(self):
        next_draw = threading.Event()
        running = threading.Event()

        def sample(sampler, prompt, width, seed, eos):
            if prompt == [2] and not next_draw.is_set():
                self.assertTrue(running.wait(5))
                self.assertFalse((self.pair / 'group_01.json').exists())
                next_draw.set()
            return self.sample(sampler, prompt, width, seed, eos)

        def check(*args):
            self.assertTrue((self.pair / 'group_01_before_backward.json').exists())
            running.set()
            self.assertTrue(next_draw.wait(5))
            return self.check(*args)

        self.draw.side_effect = sample
        self.collect(check=check)
        other = self.pair.with_name('pair_2_3')
        other.mkdir()
        self.collect(other, 16)
        self.assertEqual(self.witnesses, [1, 17])
        self.assertEqual(len(self.calls), len(set(self.calls)))
        self.assertEqual(len(self.calls), 32 * 4)
        jobs = [dict(folder=folder.relative_to(self.root), model=self.name) for folder in (self.pair, other)]
        with patch('preflight_8card.load_tokenizer', return_value=Tokenizer()), \
                patch('preflight_8card.rows', side_effect=[self.questions, self.prompts]):
            verify_rewards(self.root, jobs, models=(self.name,))
        summary = overlap.read(self.root / 'reward/summary.json')[self.name]
        self.assertTrue(summary['passed'])
        self.assertEqual((summary['correct'], summary['mixed']), (30, 30))
        self.assertEqual(summary['gradient_checks'], {'A': 2, 'B': 2})
        self.draw.reset_mock()
        self.collect()
        self.draw.assert_not_called()
        self.assertEqual(self.witnesses, [1, 17])

    def test_mixed_pending_restart_replays_only_witness(self):
        self.name = overlap.MODELS[1]
        self.collect()
        target = self.root / 'next'
        target.mkdir()
        (self.pair / 'group_01.json').unlink()
        original = {p.name: p.read_bytes() for p in self.pair.iterdir()}
        self.calls.clear()
        self.collect(target, source=self.pair)
        self.assertEqual(self.calls, [(1, draw_seed('reward', '1', i)) for i in range(0, 8, 2)])
        self.assertEqual(overlap.read(target / 'group_01.json')['gradients'], {'A': 1.5})
        self.assertEqual(original, {p.name: p.read_bytes() for p in self.pair.iterdir()})
        self.assertEqual(len(list(target.glob('group_??.json'))), 16)
        self.calls.clear()
        self.collect(target, source=self.pair)
        self.assertEqual(self.calls, [])

    def test_changed_replay_rejected_before_backward(self):
        self.collect()
        (self.pair / 'group_01.json').unlink()
        def different(*args):
            ids, q = self.sample(*args)
            q[:, :, 0] += .125
            q[:, :, 1] -= .125
            return ids, q
        self.draw.side_effect = different
        check = Mock()
        with self.assertRaisesRegex(RuntimeError, 'replay changed'):
            self.collect(check=check)
        check.assert_not_called()
        self.assertFalse((self.pair / 'group_01.json').exists())

    def test_invalid_gradients_never_publish(self):
        for i, norms in enumerate(({'A': 1}, {'A': 0, 'B': 1}, {'A': 1, 'B': float('nan')})):
            folder = self.root / str(i)
            folder.mkdir()
            with self.assertRaisesRegex(ValueError, 'witness gradients'):
                self.collect(folder, check=Mock(return_value=norms))
            self.assertTrue((folder / 'group_01_before_backward.json').exists())
            self.assertFalse((folder / 'group_01.json').exists())

    def test_recover_old_shard_and_skip_completed_draws(self):
        self.collect()
        old = self.root / 'g02'
        old.mkdir()
        for filename in ('group_00.json', 'group_01_before_backward.json'):
            group = overlap.read(self.pair / filename)
            (old / filename).write_text(json.dumps(group, indent=2), encoding='utf8')
        new = self.root / 'resumed'
        new.mkdir()
        self.calls.clear()
        self.collect(new, source=old)
        self.assertEqual([i for i, seed in self.calls], [i for i in range(1, 16) for _ in range(4)])
        self.assertEqual(len(list(new.glob('group_??.json'))), 16)

    def test_bad_archived_fields_or_gaps_stop_before_sampling(self):
        self.collect()
        bad = self.pair / 'group_14.json'
        group = overlap.read(bad)
        self.calls.clear()
        for replacement in (dict(batch=4), dict(prompt=[77]), dict(seeds=[77]), dict(gradients={'A': 1}),
                            dict(advantages=[1] * 8), dict(row_error=3e-6), dict(outcomes=[])):
            bad.write_text(json.dumps(dict(group, **replacement)), encoding='utf8')
            with self.assertRaises(ValueError):
                self.collect()
        bad.unlink()
        with self.assertRaisesRegex(ValueError, 'Gap'):
            self.collect()
        self.assertEqual(self.calls, [])

    def test_interrupted_publish_recovers_without_resampling(self):
        self.collect()
        path = self.pair / 'group_15.json'
        path.rename(path.with_suffix('.' + 'a' * 32 + '.pending'))
        self.calls.clear()
        self.collect()
        self.assertTrue(path.exists())
        self.assertEqual(self.calls, [])

    def test_unrecorded_draw_requires_evidence(self):
        self.draw.side_effect = RuntimeError('interrupted in generation')
        with self.assertRaisesRegex(RuntimeError, 'interrupted in generation'):
            self.collect()
        self.draw.reset_mock()
        with self.assertRaisesRegex(RuntimeError, 'Missing evidence'):
            self.collect()
        self.draw.assert_not_called()

    def test_cpu_gradient_contract(self):
        model = torch.nn.Linear(2, 1)
        def compute(model, prompt, parts, rewards, arm, grads):
            grads.update({key: torch.ones_like(p) for key, p in model.named_parameters()})
        with patch.object(torch, 'npu', create=True) as npu:
            result = overlap.check_gradients(model, [], [], [], self.name, compute)
            npu.set_device.assert_called_once_with(1)
            self.assertAlmostEqual(result['A'] ** 2, 3., places=5)
            self.assertEqual(result['A'], result['B'])
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                overlap.check_gradients(model, [], [], [], self.name, Mock())


if __name__ == '__main__':
    unittest.main()
