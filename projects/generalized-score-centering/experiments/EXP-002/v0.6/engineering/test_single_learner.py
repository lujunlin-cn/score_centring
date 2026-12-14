"""Run the original SGD and checkpoint code with a tiny CPU model and temporary data."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code'))
import accelerated_learner
import fused_rollout
import linked_sampling
import single_learner
import training
import verify_case
from build_data import MODELS, encode
from interfaces import decode
from policy import seed_for
from recovery_gate import tensor_digest
from reward_gate import arms
from test_large_training import Tokenizer
from training import publish, read


class SingleLearnerTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.model = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            self.model.weight.fill_(.25)
        self.tokenizer = Tokenizer()
        self.valid = set(self.tokenizer.get_vocab().values())
        data = self.root/'data'
        data.mkdir()
        self.source = [dict(semantic_id=str(i), numbers=[1, 2, 3, 4], target=10, interface='tags') for i in range(512)]
        (data/'train.jsonl').write_bytes(b''.join(encode(row)+b'\n' for row in self.source))
        prompts = b''.join(encode([i])+b'\n' for i in range(len(self.source)))
        for name in MODELS:
            (data/f'{name}_train.jsonl').write_bytes(prompts)
        publish(data/'weights.json', {name: dict(path='cpu') for name in MODELS})
        for module in (training, verify_case):
            self.enterContext(patch.object(module, 'DATA', data))
        self.enterContext(patch.object(training, 'load', lambda *_: deepcopy(self.model)))
        self.enterContext(patch.object(torch, 'npu', create=True, new=SimpleNamespace(
            reset_peak_memory_stats=lambda _: None, max_memory_allocated=lambda i: i+10)))
        self.enterContext(patch.object(fused_rollout, 'generate', self.sample))
        self.enterContext(patch.object(linked_sampling, 'generate', self.sample))
        self.enterContext(patch.object(accelerated_learner, 'accumulate_group', self.accumulate))
        self.seed = training.SEEDS[0]
        self.order = [row['index'] for row in training.schedule(self.seed, self.source)]
        self.draws, self.gradients = [], []
        self.empty = False

    def sample(self, sampler, tokenizer, valid, prompt, question, width, *, seed, purpose, mode='fused'):
        self.assertEqual(purpose, 'training')
        self.draws.append((mode, prompt[0]))
        keys = [seed_for(seed, purpose, question['semantic_id'], offset) for offset in range(0, 8, 2)]
        outcomes = []
        for lane in range(8):
            token = 4 if not self.empty and lane == 0 and prompt[0] % 4 else 5
            result = decode(tokenizer, valid, [token, 3], question)
            result['q_sha256'] = 'a'*64
            outcomes.append(result)
        return outcomes, [prompt[0]], keys, 0.

    def accumulate(self, model, prompt, parts, rewards, arm, gradients):
        self.assertEqual(parts, prompt)
        self.gradients.append((prompt[0], arm, id(parts)))
        if 'weight' not in gradients:
            gradients['weight'] = torch.zeros_like(model.weight, dtype=torch.float32)
        gradients['weight'].add_((prompt[0]+1)/512 * (1 if arm == 'A' else -2))

    def inputs(self, name):
        config = dict(model=name, seed=self.seed, width=2, arms=list(arms(name)), execution_sha256='a'*64)
        return self.model, self.tokenizer, self.valid, config

    def test_full_paired_schedule_and_resume(self):
        args = self.inputs(MODELS[0])
        baseline = self.root/'baseline'
        (baseline/'logs').mkdir(parents=True)
        ref = training.train(baseline, *args, sample_group=self.sample, accumulate=self.accumulate)
        self.draws.clear()
        self.gradients.clear()
        case = self.root/'paired'
        ordered = training.ordered_groups
        actual = single_learner.train(case, *args, mode='copy', prefetch=2)
        self.assertIs(training.ordered_groups, ordered)
        self.assertEqual(self.draws, [('copy', i) for i in self.order])
        self.assertEqual([(i, arm) for i, arm, _ in self.gradients],
                         [(i, arm) for i in self.order if i % 4 for arm in ('A', 'B')])
        for a, b in zip(self.gradients[::2], self.gradients[1::2]):
            self.assertEqual(a[2], b[2])
        self.assertEqual(list(actual), ['shared0']+[str(i) for i in range(8, 65, 8)])
        verify_case.verify_training(case, args[-1], self.tokenizer, self.valid, 64, actual)
        for step in range(1, 65):
            log = f'logs/update_{step:02d}.json'
            first, second = read(baseline/log), read(case/log)
            for key in ('elapsed_s', 'finished'):
                del first[key], second[key]
            self.assertEqual(first, second)
        for arm in ('A', 'B'):
            tensors = []
            for folder, index in ((baseline, ref), (case, actual)):
                entry = index['64'][arm]
                state = torch.load(folder/'checkpoints'/entry['path'], weights_only=True)
                tensors.append((tensor_digest(state['master']), state['optimizer'], entry['bf16']))
            self.assertEqual(*tensors)
        self.draws.clear()
        self.gradients.clear()
        self.assertEqual(single_learner.train(case, *args, mode='copy', prefetch=2), actual)
        self.assertEqual(self.draws, [('copy', i) for i in self.order[-8:]])
        self.assertEqual(self.gradients, [])
        with self.assertRaisesRegex(RuntimeError, 'Replay mismatch'):
            single_learner.train(case, *args, mode='copy', prefetch=1)

    def test_restart_replays_checkpoint_and_partial_update(self):
        args = self.inputs(MODELS[1])
        case = self.root/'restart'
        with patch.object(training, 'UPDATES', 16), patch.object(verify_case, 'UPDATES', 16):
            order = [row['index'] for row in training.schedule(self.seed, self.source)]

            def fail_after_first_checkpoint(*a, **kw):
                if len(self.draws) == 75:
                    raise RuntimeError('interrupted sampler')
                return self.sample(*a, **kw)

            with patch.object(fused_rollout, 'generate', fail_after_first_checkpoint):
                with self.assertRaisesRegex(RuntimeError, 'interrupted sampler'):
                    single_learner.train(case, *args, mode='fused', prefetch=2)
            prior = read(case/'logs/update_09.json')
            self.assertTrue((case/'checkpoints/step_08.json').exists())
            self.assertFalse((case/'logs/update_10.json').exists())
            self.draws.clear()
            result = single_learner.train(case, *args, mode='fused', prefetch=2)
            self.assertEqual(self.draws, [('fused', i) for i in order[56:]])
            self.assertEqual(read(case/'logs/update_09.json'), prior)
            self.assertEqual(list(result), ['shared0', '8', '16'])
            verify_case.verify_training(case, args[-1], self.tokenizer, self.valid, 16, result)

    def test_large_stop_is_preserved(self):
        self.empty = True
        args = self.inputs(MODELS[1])
        case = self.root/'large'
        with self.assertRaisesRegex(RuntimeError, 'Four consecutive'):
            single_learner.train(case, *args, mode='fused', prefetch=1)
        self.assertEqual(self.draws, [('fused', i) for i in self.order[:32]])
        self.assertEqual(list(read(case/'logs/update_03.json')['arms']), ['A'])
        self.assertFalse((case/'logs/update_04.json').exists())
        with self.assertRaisesRegex(RuntimeError, 'stop already recorded'):
            single_learner.train(case, *args, mode='fused', prefetch=1)
        self.assertEqual(len(self.draws), 32)

    def test_reject_changed_config_before_draw(self):
        args = self.inputs(MODELS[0])
        for settings in (dict(prefetch=3), dict(mode='unknown')):
            with self.assertRaises(ValueError):
                single_learner.train(self.root/'invalid', *args, **settings)
        args[-1]['arms'] = ['A']
        with self.assertRaises(ValueError):
            single_learner.train(self.root/'invalid', *args)
        self.assertEqual(self.draws, [])

    def test_run_case_and_recheck_completed_outcome(self):
        import diagnostics
        import policy
        import run_experiment
        import single_diagnostics
        from transformers import AutoTokenizer
        from build_data import sha

        name = MODELS[0]
        case = self.root/name/str(self.seed)
        freeze = dict(protocol='EXP-002/v0.6', models=list(MODELS), seeds=list(training.SEEDS),
                      gates=dict(widths={m: 2 for m in MODELS}), single_learner=single_learner.plan(mode='copy'))
        publish(self.root/'execution_freeze.json', freeze)
        data = self.root/'data'
        (data/'test.jsonl').write_bytes(b''.join(encode(row)+b'\n' for row in self.source[:96]))
        (data/f'{name}_test.jsonl').write_bytes(b''.join(encode([i])+b'\n' for i in range(96)))
        self.enterContext(patch.object(diagnostics, 'DATA', data))
        self.enterContext(patch.object(torch.npu, 'empty_cache', create=True))
        self.enterContext(patch.object(AutoTokenizer, 'from_pretrained', return_value=self.tokenizer))
        self.enterContext(patch.object(run_experiment, 'load', return_value=self.model))
        self.enterContext(patch.object(policy, 'load', lambda model, device, learner=True:
                                      deepcopy(self.model).eval().requires_grad_(learner)))

        # Keep the real condition dispatcher, checkpoint restores, verify_training,
        # check_case, outcome publication and resume checks. Stub only each VJP and
        # its per-condition archive, which require the full Qwen weights.
        def condition(folder, label, *args):
            target = folder/'verification'/label
            target.mkdir(parents=True)
            report = dict(label=label)
            publish(target/'summary.json', report)
            return report

        def check(folder, label, *args):
            return sha(folder/'verification'/label/'summary.json')

        self.enterContext(patch.object(diagnostics, 'condition', condition))
        self.enterContext(patch.object(verify_case, 'verify_condition', check))
        original = diagnostics.evaluate
        with patch.object(single_diagnostics, 'evaluate', wraps=single_diagnostics.evaluate) as measured:
            single_learner.run_case(self.root, freeze, name, self.seed, self.tokenizer)
            self.assertEqual(self.draws, [('copy', i) for i in self.order])
            self.assertIs(diagnostics.evaluate, original)
            outcome = read(case/'outcome.json')
            self.assertEqual((outcome['updates'], outcome['responses']), (64, 4096))
            self.assertEqual(outcome['conditions'], ['shared0', 'A16', 'B16', 'A64', 'B64'])
            self.assertEqual(read(case/'single_learner.json'), freeze['single_learner'])
            self.draws.clear()
            single_learner.run_case(self.root, freeze, name, self.seed, self.tokenizer)
            self.assertEqual(self.draws, [])
            measured.assert_called_once()
            (case/'verification/A64/summary.json').write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError, 'Incomplete case outcome'):
                single_learner.run_case(self.root, freeze, name, self.seed, self.tokenizer)
            self.assertIs(diagnostics.evaluate, original)

    def test_run_case_rejects_old_freeze_before_publication(self):
        name = MODELS[0]
        freeze = dict(protocol='EXP-002/v0.6', models=list(MODELS), seeds=list(training.SEEDS),
                      gates=dict(widths={m: 2 for m in MODELS}), parallel_cases={'nodes': 2})
        publish(self.root/'execution_freeze.json', freeze)
        for config in (freeze, dict(freeze, single_learner=single_learner.plan())):
            with self.assertRaisesRegex(ValueError, 'single-host'):
                single_learner.run_case(self.root, config, name, self.seed, self.tokenizer)
        self.assertFalse((self.root/name).exists())

    def test_verl_must_actually_offload(self):
        def missing(**kwargs):
            self.assertEqual(kwargs['mode'], 'verl')
        with patch.object(linked_sampling, 'generate', missing), self.assertRaisesRegex(RuntimeError, 'veRL'):
            single_learner._verl_sample()


if __name__ == '__main__':
    unittest.main()
