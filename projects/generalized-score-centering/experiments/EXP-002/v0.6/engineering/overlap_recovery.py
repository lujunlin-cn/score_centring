"""Run the frozen eight-group recovery gate with width-two graph sampling and KV storage.

Use the original recovery_gate.py arguments, or run --self-test on CPU. Both
operators execute on the calling thread, preserving the order of FP32 reductions.
"""
import argparse
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

if Path(__file__).resolve().parent.name == 'engineering':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))

import graph_sampling
import kv_replay
import recovery_gate


def run(name, output, folders):
    """Patch only this process's two operators and retain the original checks and state."""
    from policy import torch
    timings = []
    # select_groups validates the complete 32-group index. The original entry
    # selects the same block again after it has verified its frozen inputs.
    groups = recovery_gate.select_groups(name, folders)
    if any(item['batch'] != 2 for item in groups):
        raise ValueError('Recovery requires the frozen width of two')

    def log(**fields):
        print('RECOVERY_TIMING', json.dumps(fields, allow_nan=False), flush=True)

    def generate(sampler, tokenizer, valid, prompt, row, width):
        phase, position = divmod(len(timings), 8)
        item = groups[position]
        if (phase > 1 or width != 2 or row['semantic_id'] != item['semantic_id']
                or prompt != item['prompt']):
            raise ValueError('Recovery replay order or width changed')
        started = time.monotonic()
        result = graph_sampling.generate(sampler, tokenizer, valid, prompt, row, width)
        timing = dict(index=item['index'], phase='after_restore' if phase else 'before_sgd',
                      sampling_s=time.monotonic() - started, backward_s={})
        timings.append(timing)
        log(index=item['index'], phase=timing['phase'], sampling_s=timing['sampling_s'])
        return result

    def accumulate(learner, prompt, parts, rewards, arm, accumulated):
        timing = timings[-1]
        if timing['phase'] != 'before_sgd' or arm in timing['backward_s']:
            raise RuntimeError('Unexpected backward during recovery')
        started = time.monotonic()
        kv_replay.accumulate_prefix(learner, prompt, parts, rewards, arm, accumulated)
        norms = torch.stack([gradient.norm() for gradient in accumulated.values()])
        if not torch.isfinite(norms).all().item():
            raise RuntimeError(f"Nonfinite gradient in group {timing['index']} arm {arm}")
        elapsed = time.monotonic() - started
        timing['backward_s'][arm] = elapsed
        log(index=timing['index'], phase='backward', arm=arm, elapsed_s=elapsed)

    with patch.object(recovery_gate, 'generate', generate), patch.object(recovery_gate, 'accumulate_group', accumulate):
        recovery_gate.run(name, output, folders)
    if len(timings) != 16:
        raise RuntimeError('Incomplete pre-update or post-restore replay')
    for timing in timings:
        timing['elapsed_s'] = timing['sampling_s'] + sum(timing['backward_s'].values())
    recovery_gate.record(output / 'timings.json', timings)


def self_test():
    """Exercise real SGD, paired checkpoint files, restore and two passes on synthetic CPU groups."""
    from contextlib import redirect_stdout
    from io import StringIO
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace
    import unittest
    import torch
    from transformers import AutoTokenizer
    import policy

    class RecoveryTests(unittest.TestCase):
        def setUp(self):
            work = TemporaryDirectory()
            self.addCleanup(work.cleanup)
            self.root = Path(work.name)
            self.folders = (self.root / 'first', self.root / 'second')
            for folder in self.folders:
                folder.mkdir()
            weights = {name: dict(path='synthetic', sha256={'cpu': 'test'}) for name in recovery_gate.MODELS}
            recovery_gate.record(self.root / 'weights.json', weights)
            rows = [dict(index=i, semantic_id=str(i)) for i in range(32)]
            (self.root / 'validation.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
            self.draws = []
            self.updates = []
            self.original = recovery_gate.generate, recovery_gate.accumulate_group
            for context in (
                patch.object(policy, 'DATA', self.root),
                patch.object(policy, 'load', self.load),
                patch.object(recovery_gate, 'verify_inputs', lambda data: None),
                patch.object(AutoTokenizer, 'from_pretrained', return_value=SimpleNamespace(get_vocab=lambda: {})),
                patch.object(torch, 'npu', SimpleNamespace(max_memory_allocated=lambda i: 0), create=True),
                patch.object(graph_sampling, 'generate', self.sample),
                patch.object(kv_replay, 'accumulate_prefix', self.accumulate),
                redirect_stdout(StringIO()),
            ):
                self.enterContext(context)

        def load(self, name, device):
            model = torch.nn.Linear(2, 1, bias=False, dtype=torch.bfloat16)
            with torch.no_grad():
                model.weight.zero_()
            return model

        def prepare(self, model, width=2):
            self.groups = []
            for i in range(32):
                outcomes = [dict(tokens=[j, 9], reward=int(i in (9, 13) and j == 0), q_sha256=str(i))
                            for j in range(8)]
                group = dict(index=i, model=model, semantic_id=str(i), prompt=[i], outcomes=outcomes,
                             seeds=[i]*4, batch=width, gradients={'A': 1.} if i == 9 else {})
                recovery_gate.record(self.folders[i//16] / f'group_{i:02d}.json', group)
                self.groups.append(group)

        def sample(self, sampler, tokenizer, valid, prompt, row, width):
            self.assertEqual(width, 2)
            group = self.groups[row['index']]
            self.draws.append(group['index'])
            return group['outcomes'], [], group['seeds'], 0.

        def accumulate(self, learner, prompt, parts, rewards, arm, grads):
            self.updates.append((prompt[0], arm))
            grads.setdefault('weight', torch.zeros(1, 2)).add_(1 if arm == 'A' else -1)

        def tearDown(self):
            self.assertEqual((recovery_gate.generate, recovery_gate.accumulate_group), self.original)

        def compare(self, name):
            self.prepare(name)
            output = self.root / 'output'
            run(name, output, self.folders)
            self.assertEqual(self.draws, list(range(8, 16)) * 2)
            self.assertEqual(self.updates, [(i, a) for i in (9, 13) for a in recovery_gate.arms(name)])
            timings = json.loads((output / 'timings.json').read_text())
            self.assertEqual([t['index'] for t in timings], self.draws)
            self.assertTrue(all(t['elapsed_s'] >= 0 for t in timings))
            original = self.root / 'original'
            with patch.object(recovery_gate, 'generate', self.sample), patch.object(recovery_gate, 'accumulate_group', self.accumulate):
                recovery_gate.run(name, original, self.folders)
            def verified(folder):
                report = json.loads((folder / 'summary.json').read_text())
                for arm, item in report['arms'].items():
                    self.assertEqual(item.pop('sha256'), recovery_gate.sha(folder / f'{arm}.pt'))
                    self.assertEqual(item['step']['valid_tokens'], 128)
                return report
            self.assertEqual(verified(original), verified(output))
            with self.assertRaises(FileExistsError):
                run(name, output, self.folders)

        def test_paired(self):
            self.compare(recovery_gate.MODELS[0])

        def test_single(self):
            self.compare(recovery_gate.MODELS[1])

        def test_width(self):
            self.prepare(recovery_gate.MODELS[0], width=4)
            with self.assertRaisesRegex(ValueError, 'width'):
                run(recovery_gate.MODELS[0], self.root / 'output', self.folders)
            self.assertEqual(self.draws, [])

        def test_changed_probability_after_restore(self):
            self.prepare(recovery_gate.MODELS[0])
            def generate(*args):
                outcomes, parts, seeds, error = self.sample(*args)
                if len(self.draws) == 9:
                    outcomes[0]['q_sha256'] = 'changed'
                return outcomes, parts, seeds, error
            output = self.root / 'output'
            with patch.object(graph_sampling, 'generate', generate), self.assertRaisesRegex(RuntimeError, 'Replay mismatch'):
                run(recovery_gate.MODELS[0], output, self.folders)
            self.assertEqual(len(self.draws), 9)
            self.assertTrue((output / 'B.pt').exists())
            self.assertFalse((output / 'summary.json').exists())

        def test_invalid_gradient(self):
            self.prepare(recovery_gate.MODELS[0])
            def bad(learner, prompt, parts, rewards, arm, grads):
                grads['weight'] = torch.full((1, 2), float('nan'))
            output = self.root / 'output'
            with patch.object(kv_replay, 'accumulate_prefix', bad), self.assertRaises(RuntimeError):
                run(recovery_gate.MODELS[0], output, self.folders)
            self.assertEqual(len(self.draws), 2)
            self.assertFalse(list(output.glob('*.pt')))
            self.assertFalse((output / 'summary.json').exists())

        def test_sgd_exception(self):
            self.prepare(recovery_gate.MODELS[0])
            output = self.root / 'output'
            with patch.object(torch.optim.SGD, 'step', side_effect=RuntimeError('SGD failed')):
                with self.assertRaisesRegex(RuntimeError, 'SGD failed'):
                    run(recovery_gate.MODELS[0], output, self.folders)
            self.assertEqual(len(self.draws), 8)
            self.assertFalse(list(output.glob('*.pt')))
            self.assertFalse((output / 'summary.json').exists())

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(RecoveryTests)
    return int(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        raise SystemExit(self_test())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=recovery_gate.MODELS)
    parser.add_argument('output', type=Path)
    parser.add_argument('folders', type=Path, nargs=2)
    args = parser.parse_args()
    run(args.model, args.output, args.folders)
