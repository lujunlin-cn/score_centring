"""Portable CPU comparisons for ordered 1.7B training and two-process diagnostic handoff."""
from concurrent.futures import ThreadPoolExecutor
import copy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Barrier, Event, get_ident
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code'))
import accelerated_learner
import fused_rollout
import large_training as large
import training
import verify_case
from build_data import MODELS, encode, sha
from interfaces import decode
from policy import seed_for
from recovery_gate import TrialLearner, tensor_digest
from training import SEEDS, publish, read


class Tokenizer:
    eos_token_id = 3

    def get_vocab(self):
        return {str(i): i for i in range(8)}

    def decode(self, tokens, **options):
        return '<answer>1+2+3+4</answer>' if tokens == [4] else '<answer>1+2+3-4</answer>'


class LargeTraining(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.name, self.seed = MODELS[1], SEEDS[0]
        self.case = self.root/self.name/str(self.seed)
        self.tokenizer = Tokenizer()
        self.valid = set(self.tokenizer.get_vocab().values())
        self.data = self.root/'data'
        self.data.mkdir()
        self.freeze = dict(gates=dict(widths={self.name: 2}), parallel_cases=dict(large=large.plan()))
        publish(self.root/'execution_freeze.json', self.freeze)
        self.config = dict(model=self.name, seed=self.seed, width=2, arms=['A'],
                           execution_sha256=sha(self.root/'execution_freeze.json'))
        self.model = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            self.model.weight.fill_(.25)
        self.draws, self.gradients = [], []
        self.source = [dict(semantic_id=str(i), numbers=[1, 2, 3, 4], target=10, interface='tags') for i in range(64)]
        for name, items in (('train.jsonl', self.source), (f'{self.name}_train.jsonl', [[i] for i in range(64)])):
            (self.data/name).write_bytes(b''.join(encode(item)+b'\n' for item in items))
        publish(self.data/'weights.json', {self.name: {'path': 'test'}})
        for module in (large, training, verify_case):
            self.enterContext(patch.object(module, 'DATA', self.data))
        for module in (training, verify_case):
            self.enterContext(patch.object(module, 'UPDATES', 8))
        for module in (training, large):
            self.enterContext(patch.object(module, 'load', side_effect=lambda *args, **kwargs: copy.deepcopy(self.model)))
        self.enterContext(patch.object(torch, 'npu', create=True, new=SimpleNamespace(
            reset_peak_memory_stats=lambda device: None, max_memory_allocated=lambda device: 10+device,
            empty_cache=lambda: None)))

    def sample(self, sampler, tokenizer, valid, prompt, question, width, *, seed, purpose):
        self.draws.append((prompt[0], get_ident()))
        seeds = [seed_for(seed, purpose, question['semantic_id'], offset) for offset in range(0, 8, 2)]
        results = []
        for lane in range(8):
            item = decode(tokenizer, valid, [4 if lane == 0 else 5, 3], question)
            item['q_sha256'] = 'a'*64
            results.append(item)
        return results, [prompt[0]], seeds, 0.

    def accumulate(self, learner, prompt, parts, rewards, arm, gradients):
        self.assertEqual(arm, 'A')
        self.assertEqual(parts, prompt)
        self.gradients.append((prompt[0], get_ident()))
        if 'weight' not in gradients:
            gradients['weight'] = torch.zeros_like(learner.weight, dtype=torch.float32)
        gradients['weight'].add_(float(prompt[0]+1)/64.)

    def test_same_serial_journal_weights_and_restart(self):
        baseline = self.root/'baseline'/self.name/str(self.seed)
        for case in (baseline, self.case):
            (case/'logs').mkdir(parents=True)
        inputs = self.model, self.tokenizer, self.valid, self.config
        with (
            patch.object(training, 'generate_behavior', self.sample),
            patch.object(training, 'accumulate_group', self.accumulate),
        ):
            reference = training.train(baseline, *inputs)
        current = get_ident()
        order = [row['index'] for row in training.schedule(self.seed, self.source)]
        self.assertEqual(self.draws, [(i, current) for i in order])
        self.draws.clear()
        self.gradients.clear()
        with (
            patch.object(fused_rollout, 'generate', self.sample),
            patch.object(accelerated_learner, 'accumulate_group', self.accumulate),
        ):
            actual = large.train_a(self.case, *inputs)
            self.assertEqual([i for i, _ in self.draws], order)
            self.assertEqual(len({thread for _, thread in self.draws}), 1)
            self.assertNotEqual(self.draws[0][1], current)
            self.assertEqual(self.gradients, [(i, current) for i in order])
            self.draws.clear()
            self.gradients.clear()
            self.assertEqual(large.train_a(self.case, *inputs), actual)
            self.assertEqual([i for i, _ in self.draws], order[-8:])
            self.assertEqual(self.gradients, [])
        verify_case.verify_training(self.case, self.config, self.tokenizer, self.valid, 8, actual)
        for step in range(1, 9):
            name = f'logs/update_{step:02d}.json'
            first, second = read(baseline/name), read(self.case/name)
            for field in ('elapsed_s', 'finished'):
                del first[field], second[field]
            self.assertEqual(first, second)
        self.assertEqual(actual['8']['A']['bf16'], reference['8']['A']['bf16'])
        for case, index in ((baseline, reference), (self.case, actual)):
            self.assertEqual(list(index['8']), ['A'])
            state = torch.load(case/'checkpoints'/index['8']['A']['path'], weights_only=True)
            if case == baseline:
                expected = state
            else:
                self.assertEqual(tensor_digest(state['master']), tensor_digest(expected['master']))
                self.assertEqual(state['optimizer'], expected['optimizer'])

    def test_transient_windows_rename_keeps_immutable_journal(self):
        path = self.root/'published.json'
        rename = Path.rename
        calls = []

        def blocked_once(pending, destination):
            calls.append(destination)
            if len(calls) == 1:
                raise PermissionError('transient rename contention')
            return rename(pending, destination)

        with patch.object(Path, 'rename', blocked_once):
            publish(path, {'pin': 7})
        self.assertEqual(calls, [path, path])
        with self.assertRaisesRegex(RuntimeError, 'Replay mismatch'):
            publish(path, {'pin': 8})
        self.assertEqual(read(path), {'pin': 7})

    def test_one_group_lookahead_and_no_publication_after_failure(self):
        (self.case/'logs').mkdir(parents=True)
        second = Event()

        def draw(*args, **kwargs):
            result = self.sample(*args, **kwargs)
            if len(self.draws) == 2:
                second.set()
            return result

        def fail(*args):
            self.assertTrue(second.wait(5.))
            self.assertEqual(len(self.draws), 2)
            raise RuntimeError('broken learner')

        with patch.object(fused_rollout, 'generate', draw), patch.object(accelerated_learner, 'accumulate_group', fail):
            with self.assertRaisesRegex(RuntimeError, 'broken learner'):
                large.train_a(self.case, self.model, self.tokenizer, self.valid, self.config)
        self.assertTrue((self.case/'logs/group_000.json').exists())
        self.assertFalse((self.case/'logs/group_001.json').exists())
        self.assertFalse((self.case/'logs/update_01.json').exists())

    def test_unverified_draw_stops_before_backward(self):
        (self.case/'logs').mkdir(parents=True)
        def draw(*args, **kwargs):
            result = self.sample(*args, **kwargs)
            result[0][0]['reward'] = 0
            return result
        with (
            patch.object(fused_rollout, 'generate', draw),
            patch.object(accelerated_learner, 'accumulate_group') as accumulate,
        ):
            with self.assertRaisesRegex(ValueError, 'Reward'):
                large.train_a(self.case, self.model, self.tokenizer, self.valid, self.config)
            accumulate.assert_not_called()
        self.assertEqual(len(self.draws), 1)
        self.assertFalse((self.case/'logs/group_000.json').exists())

    def launch(self, session, error=None):
        workers = Barrier(2, timeout=5.)
        updates, checked, measured = [], [], []

        def step(case, sampler, tokenizer, valid, config):
            self.assertEqual(config, self.config)
            updates.append(config['arms'])
            workers.wait()
            manifest = {'64': {'A': 'test'}}
            publish(case/'checkpoint_manifest.json', manifest)
            return manifest

        def diagnose(case, sampler, tokenizer, valid, config, pair, checkpoints):
            measured.append(pair.arm)
            if pair.arm == 'shared0':
                self.assertIsNone(checkpoints)
                workers.wait()
                if error == 'failed':
                    raise RuntimeError('interrupted shared0')
            else:
                self.assertEqual(checkpoints, {'64': {'A': 'test'}})
            behavior = 'changed' if error == 'changed' and pair.arm == 'A64' else 'same'
            report = dict(label=pair.arm, behavior_hashes={74: behavior})
            folder = case/'verification'/pair.arm
            folder.mkdir(parents=True)
            publish(folder/'summary.json', report)
            return report

        def verify(case, outcome=None):
            self.assertEqual(case, self.case)
            if outcome is not None:
                self.assertFalse((case/'outcome.json').exists())
                self.assertEqual(outcome['conditions'], ['shared0', 'A64'])
                self.assertEqual(set(outcome['measurements']), set(outcome['conditions']))
            checked.append(outcome)

        with (
            patch.object(large, 'train_a', step), patch.object(large, 'measure', diagnose),
            patch.object(large, 'check_case', verify), ThreadPoolExecutor(max_workers=2) as pool,
        ):
            results = [pool.submit(large.run_seed, self.root, self.freeze, self.root/session, node, self.seed,
                                   self.tokenizer) for node in (0, 1)]
        return results, updates, checked, measured

    def test_node_zero_measures_while_node_one_trains_and_alone_publishes(self):
        results, updates, checked, measured = self.launch('first')
        for result in results:
            result.result()
        self.assertEqual(updates, [['A']])
        self.assertCountEqual(measured, ['shared0', 'A64'])
        self.assertEqual(checked, [read(self.case/'outcome.json')])
        self.assertEqual(read(self.case/'run_manifest.json'), self.config)
        results, updates, checked, measured = self.launch('second')
        for result in results:
            result.result()
        self.assertEqual((updates, measured), ([], []))
        self.assertEqual(checked, [None, None])

    def test_different_behavior_blocks_outcome(self):
        results, _, checked, _ = self.launch('mismatch', 'changed')
        results[0].result()
        with self.assertRaisesRegex(RuntimeError, 'Different 1.7B diagnostic behavior'):
            results[1].result()
        self.assertEqual(checked, [])
        self.assertFalse((self.case/'outcome.json').exists())

    def test_peer_failure_blocks_outcome(self):
        results, _, checked, _ = self.launch('failed', 'failed')
        for worker in results:
            self.assertIsInstance(worker.exception(), RuntimeError)
        self.assertFalse((self.case/'outcome.json').exists())
        self.assertEqual(checked, [])

    def test_a64_loads_verified_final_checkpoint_and_shared0_uses_original(self):
        folder = self.case/'checkpoints'
        folder.mkdir(parents=True)
        learner = TrialLearner(copy.deepcopy(self.model))
        learner.step({'weight': torch.full((2, 2), 4.)}, [1]*8)
        final = tensor_digest(dict(learner.model.named_parameters()))
        initial = tensor_digest(dict(self.model.named_parameters()))
        self.assertNotEqual(final, initial)
        metadata = dict(step=64, arm='A')
        entry = dict(path='A.pt', bf16=final, metadata=metadata, sha256=learner.save(folder/'A.pt', metadata))
        checkpoints = {'64': {'A': entry}}
        publish(self.case/'checkpoint_manifest.json', checkpoints)
        test = [dict(semantic_id=str(i)) for i in range(80)]
        roles = ('A64', 'shared0')
        for label in large.LABELS:
            pair = large.Pair(self.root/'round', label, roles=roles)
            state = checkpoints if label == 'A64' else None
            with patch.object(large, 'rows', return_value=test), patch('diagnostics.condition') as condition:
                large.measure(self.case, self.model, self.tokenizer, self.valid, self.config, pair, state)
            _, measured, current, original, *_ = condition.call_args.args
            self.assertEqual(measured, label)
            self.assertEqual(tensor_digest(dict(original.named_parameters())), initial)
            self.assertEqual(tensor_digest(dict(current.named_parameters())), final if label == 'A64' else initial)
        entry['bf16'] = 'b'*64
        with patch.object(large, 'read', return_value=checkpoints), self.assertRaisesRegex(RuntimeError, 'A64'):
            large.measure(self.case, self.model, self.tokenizer, self.valid, self.config, pair, checkpoints)

    def test_rejects_changed_diagnostic_plan(self):
        self.freeze['parallel_cases']['large']['arms'].append('B')
        with self.assertRaisesRegex(ValueError, 'configuration'):
            large.run_seed(self.root, self.freeze, self.root/'wrong', 0, self.seed, self.tokenizer)
        self.assertFalse(self.case.exists())


if __name__ == '__main__':
    unittest.main()
