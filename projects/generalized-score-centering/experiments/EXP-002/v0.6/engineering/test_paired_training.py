"""Run the A and B workers against the unmodified training.train journal on CPU."""
from concurrent.futures import ThreadPoolExecutor
import copy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
import paired_training as paired
import paired_training_entry as entry
import parallel_cases
import parallel_diagnostics as diagnostics
import training
import verify_case
from build_data import MODELS, encode, sha
from interfaces import decode
from policy import seed_for
from recovery_gate import TrialLearner, tensor_digest
from training import publish, read


class Tokenizer:
    eos_token_id = 3

    def decode(self, tokens, **options):
        return '<answer>1+2+3+4</answer>' if tokens == [4] else '<answer>1+2+3-4</answer>'


class PairedTraining(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.seed = training.SEEDS[1]
        self.name = MODELS[0]
        self.case = self.root / self.name / str(self.seed)
        self.data = self.root / 'data'
        self.data.mkdir()
        self.tokenizer = Tokenizer()
        self.valid = set(range(8))
        self.config = dict(model=self.name, seed=self.seed, width=2, execution_sha256='a'*64, arms=['A', 'B'])
        self.base = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            self.base.weight.fill_(.25)
        self.source = [dict(semantic_id=str(i), numbers=[1, 2, 3, 4], target=10, interface='tags') for i in range(64)]
        for file, items in (('train.jsonl', self.source), (self.name+'_train.jsonl', [[1, 2]]*64)):
            (self.data / file).write_bytes(b''.join(encode(row)+b'\n' for row in items))
        publish(self.data / 'weights.json', {self.name: {'path': 'synthetic'}})
        for module in (paired, training, verify_case):
            self.enterContext(patch.object(module, 'DATA', self.data))
            self.enterContext(patch.object(module, 'UPDATES', 8))
        for module in (paired, training):
            self.enterContext(patch.object(module, 'load', side_effect=lambda *args: copy.deepcopy(self.base)))
            self.enterContext(patch.object(module, 'accumulate_group', self.accumulate))
        self.enterContext(patch.object(paired, 'generate', self.generate))
        self.enterContext(patch.object(training, 'generate_behavior', self.generate))
        self.enterContext(patch.object(torch, 'npu', create=True, new=SimpleNamespace(
            reset_peak_memory_stats=lambda _: None, max_memory_allocated=lambda i: 10+i)))
        self.bad = None
        self.draws = {'A': 0, 'B': 0}
        self.backward = {'A': 0, 'B': 0}
        self.all_zero = False

    def generate(self, sampler, tokenizer, valid, prompt, question, width, *, seed, purpose):
        self.draws[sampler.arm] += 1
        seeds = [seed_for(seed, purpose, question['semantic_id'], offset) for offset in range(0, 8, 2)]
        outcomes, parts = [], []
        for i in range(4):
            tokens = torch.tensor([[[5 if self.all_zero else 4], [5]], [[3], [3]]])
            weights = torch.full((2, 2, 8), .125)
            for lane in range(2):
                result = decode(tokenizer, valid, tokens[:, lane, 0].tolist(), question)
                result['q_sha256'] = paired.tensor_hash(weights[:, lane])
                outcomes.append(result)
            if self.bad == 'q' and sampler.arm == 'B':
                weights[1, 1, 0] = torch.nextafter(weights[1, 1, 0], torch.tensor(1.))
            parts.append((tokens, weights, [2, 2]))
        return outcomes, parts, seeds, 0.

    def accumulate(self, model, prompt, parts, rewards, arm, gradients):
        self.backward[arm] += 1
        if 'weight' not in gradients:
            gradients['weight'] = torch.zeros_like(model.weight, dtype=torch.float32)
        gradients['weight'].add_(1. if arm == 'A' else -2.)
        if arm == 'B' and self.bad == 'nan':
            gradients['weight'].fill_(float('nan'))

    def sampler(self, arm):
        sampler = copy.deepcopy(self.base)
        sampler.arm = arm
        return sampler

    def run_pair(self, session):
        def worker(arm):
            pair = paired.Pair(self.root / session, arm, timeout=4)
            with pair.guard():
                return paired.train(self.case, self.sampler(arm), self.tokenizer, self.valid, self.config, pair)
        with ThreadPoolExecutor(max_workers=2) as pool:
            return [pool.submit(worker, arm) for arm in ('A', 'B')]

    def test_same_sgd_trajectory_and_checkpoint_replay(self):
        baseline = self.root / 'single' / self.name / str(self.seed)
        (baseline / 'logs').mkdir(parents=True)
        reference = training.train(baseline, self.sampler('A'), self.tokenizer, self.valid, self.config)
        first, second = self.run_pair('round1')
        index = first.result()
        self.assertEqual(index, second.result())
        for i in range(1, 9):
            path = f'logs/update_{i:02d}.json'
            a, b = read(baseline / path), read(self.case / path)
            for key in ('finished', 'elapsed_s'):
                del a[key], b[key]
            self.assertEqual(a, b)
        for arm in ('A', 'B'):
            actual = index['8'][arm]
            expected = reference['8'][arm]
            self.assertEqual(expected['bf16'], actual['bf16'])
            a = torch.load(baseline / 'checkpoints' / expected['path'], weights_only=True)
            b = torch.load(self.case / 'checkpoints' / actual['path'], weights_only=True)
            self.assertEqual(tensor_digest(a['master']), tensor_digest(b['master']))
            self.assertEqual(a['optimizer'], b['optimizer'])
        original = sha(self.case / 'checkpoint_manifest.json')
        self.draws = {'A': 0, 'B': 0}
        before = dict(self.backward)
        for result in self.run_pair('round2'):
            self.assertEqual(result.result(), index)
        self.assertEqual(before, self.backward)
        self.assertEqual(self.draws, {'A': 8, 'B': 8})
        self.assertEqual(original, sha(self.case / 'checkpoint_manifest.json'))

    def test_reannounce_prior_step_and_stop_on_different_or_broken_journal(self):
        import time
        logs = self.root / 'journals'
        logs.mkdir()
        update = logs / 'update_01.json'
        batch = dict(seed=self.seed, step=1, mixed_groups=1)

        def replay(session, b_norm=2.):
            def worker(arm):
                pair = paired.Pair(self.root / session, arm, timeout=1.)
                with pair.guard():
                    stats = dict(valid_tokens=8, norm=1. if arm == 'A' else b_norm,
                                 delta_l2=.01, bf16_changes=1)
                    learner = SimpleNamespace(result=stats)
                    return paired.update(pair, logs, learner, {}, [1]*8, batch, time.monotonic())

            with (patch.object(paired, 'gradient_ready'),
                  patch.object(paired, 'take_step', side_effect=lambda learner, *_: learner.result),
                  ThreadPoolExecutor(2) as pool):
                return [pool.submit(worker, arm) for arm in ('A', 'B')]

        first = replay('original')
        pin = sha(update)
        for result in first + replay('retry'):
            self.assertEqual(result.result(), pin)
        for result in replay('changed', b_norm=5.):
            self.assertIsInstance(result.exception(), RuntimeError)
            self.assertNotIsInstance(result.exception(), TimeoutError)
        self.assertEqual(sha(update), pin)
        update.write_bytes(b'{')
        broken = replay('broken')
        self.assertIsInstance(broken[0].exception(), ValueError)
        self.assertIsInstance(broken[1].exception(), RuntimeError)
        self.assertEqual(update.read_bytes(), b'{')

    def test_partial_notice_cannot_authorize_receipt(self):
        a, b = [paired.Pair(self.root / 'notice', arm, timeout=.12) for arm in ('A', 'B')]
        target = a.folder / 'group_000.json'
        publish(target, dict(ok=True))
        a._notify(target)
        notice = a.channel.read_bytes()
        a.channel.write_bytes(notice[:-1])
        with self.assertRaises(TimeoutError):
            b.wait(target, notified=True)
        a.channel.write_bytes(notice)
        self.assertEqual(b.wait(target, notified=True), dict(ok=True))
        target.write_bytes(b'{')
        with self.assertRaises(ValueError):
            b.wait(target, notified=True)

    def test_announced_failure_stops_wait_even_if_lookup_is_stale(self):
        a, b = [paired.Pair(self.root / 'notice', arm, timeout=.12) for arm in ('A', 'B')]
        with self.assertRaisesRegex(RuntimeError, 'injected'):
            with a.guard():
                raise RuntimeError('injected')
        with patch.object(Path, 'exists', return_value=False):
            with self.assertRaisesRegex(RuntimeError, 'Partner failed'):
                b.wait(a.folder / 'group_000.json', notified=True)

    def test_q_change_prevents_even_one_backward(self):
        self.bad = 'q'
        for result in self.run_pair('mismatch'):
            self.assertIsInstance(result.exception(), RuntimeError)
        self.assertEqual(self.backward, {'A': 0, 'B': 0})
        self.assertFalse((self.case / 'logs/update_01.json').exists())

    def test_masked_tail_also_bound_to_paired_hashes(self):
        ids = torch.tensor([[[3], [4]], [[0], [3]]])
        weights = torch.full((2, 2, 8), .125)
        trace = dict(width=2, outcomes=[dict(tokens=[3]), dict(tokens=[4, 3])] * 4)
        parts = [(ids.clone(), weights.clone(), [1, 2]) for _ in range(4)]
        original = paired.group_hashes(trace, parts)
        parts[1][1][1, 0, 0] += .01
        changed = paired.group_hashes(trace, parts)
        self.assertEqual(original['trace'], changed['trace'])
        self.assertNotEqual(original['parts'][1]['q'], changed['parts'][1]['q'])
        parts[1][0][1, 0, 0] = 7
        self.assertNotEqual(changed['parts'][1]['ids'], paired.group_hashes(trace, parts)['parts'][1]['ids'])

    def test_nan_stops_before_either_sgd(self):
        self.bad = 'nan'
        with patch.object(paired, 'take_step') as apply:
            for result in self.run_pair('nan'):
                self.assertIsInstance(result.exception(), RuntimeError)
            apply.assert_not_called()
        self.assertFalse((self.case / 'logs/update_01.json').exists())

    def test_four_empty_batches_stop_before_step_four(self):
        self.all_zero = True
        for result in self.run_pair('empty'):
            self.assertIsInstance(result.exception(), RuntimeError)
        self.assertEqual(read(self.case / 'logs/stopped.json')['step'], 4)
        self.assertEqual(read(self.case / 'logs/update_03.json')['empty_streak'], 3)
        self.assertFalse((self.case / 'logs/update_04.json').exists())
        self.assertEqual(self.backward, {'A': 0, 'B': 0})

    def test_partial_checkpoint_stays_uncommitted(self):
        folder = self.root / 'checkpoints'
        folder.mkdir()
        def save(arm):
            learner = TrialLearner(copy.deepcopy(self.base))
            if arm == 'B':
                def fail(*args):
                    raise OSError('out of space')
                learner.save = fail
            pair = paired.Pair(self.root / 'partial', arm, timeout=2.)
            with pair.guard():
                return paired.checkpoint(pair, folder, learner, 'identity', 8, ['pin']*8)
        with ThreadPoolExecutor(max_workers=2) as pool:
            first, second = [pool.submit(save, arm) for arm in ('A', 'B')]
        self.assertIsInstance(first.exception(), RuntimeError)
        self.assertIsInstance(second.exception(), OSError)
        self.assertFalse((folder / 'step_08.json').exists())
        self.assertEqual(len(list(folder.glob('step_08_*/A.pt'))), 1)

    def test_pair_commands_cover_all_three_seeds_and_preserve_later_keys(self):
        for node in (0, 1):
            jobs = parallel_cases.jobs('run', node, 'pin', 'round')['cases_0']
            self.assertEqual([job['visible'] for job in jobs], ['0,1', '0,2', '0,3'])
            for seed, job in zip(training.SEEDS, jobs, strict=True):
                key = 'B_' + str(seed) if node else str(seed)
                self.assertEqual(job['key'], key)
                self.assertEqual(job['args'], ['paired_training_entry.py', 'run', str(node), key, 'pin', 'round'])

    def run_entry(self, session, incomplete=False):
        freeze = dict(gates=dict(widths={self.name: 2}))
        publish(self.root / 'execution_freeze.json', freeze)
        self.case.mkdir(parents=True, exist_ok=True)
        publish(self.case / 'checkpoint_manifest.json', {'shared0': 'base'})
        self.tokenizer.get_vocab = lambda: {'token': 4}
        verified = []
        in_diagnostics = Barrier(2, timeout=8.)

        def simulate(case, sampler, tokenizer, valid, config, checkpoints, pair):
            in_diagnostics.wait()
            self.assertEqual(valid, {4})
            self.assertEqual(config['execution_sha256'], sha(self.root / 'execution_freeze.json'))
            self.assertEqual(checkpoints, {'shared0': 'base'})
            own = {}
            for label in diagnostics.OWNERS[pair.arm]:
                if incomplete and label == 'B64':
                    continue
                path = case / 'verification' / label / 'summary.json'
                path.parent.mkdir(parents=True)
                own[label] = dict(label=label, behavior_hashes={'0': 'synthetic'})
                publish(path, own[label])
            return diagnostics.collect(case, pair, own, config['execution_sha256'])

        def check(case, outcome=None):
            self.assertEqual(case, self.case)
            if outcome is not None:
                self.assertFalse((case / 'outcome.json').exists())
                self.assertEqual(outcome['conditions'], list(diagnostics.LABELS))
            verified.append(outcome)

        def worker(arm):
            pair = paired.Pair(self.root / session, arm, timeout=4)
            with pair.guard():
                entry.execute(self.root, freeze, self.seed, pair, self.tokenizer)

        with (
            patch.object(entry, 'load', return_value=self.base),
            patch.object(entry, 'check_case', check),
            patch.object(entry, 'train', return_value={'shared0': 'base'}) as train,
            patch.object(diagnostics, 'evaluate', simulate),
            ThreadPoolExecutor(2) as pool,
        ):
            workers = [pool.submit(worker, arm) for arm in ('A', 'B')]
        return workers, verified, train.call_count

    def test_only_a_publishes_ordered_outcome_and_completed_pair_revalidates(self):
        workers, verified, calls = self.run_entry('entry')
        for result in workers:
            result.result()
        self.assertEqual(calls, 2)
        outcome = read(self.case / 'outcome.json')
        self.assertEqual(verified, [outcome])
        self.assertEqual(outcome['measurements'], {
            label: sha(self.case / 'verification' / label / 'summary.json') for label in diagnostics.LABELS})
        workers, verified, calls = self.run_entry('restarted')
        for result in workers:
            result.result()
        self.assertEqual(verified, [None, None])
        self.assertEqual(calls, 0)

    def test_missing_b_summary_prevents_all_publication(self):
        workers, verified, calls = self.run_entry('partial-entry', incomplete=True)
        self.assertEqual(calls, 2)
        self.assertEqual(verified, [])
        self.assertIsInstance(workers[0].exception(), RuntimeError)
        self.assertIsInstance(workers[1].exception(), ValueError)
        self.assertFalse((self.case / 'outcome.json').exists())

    def test_reject_wrong_arm_and_duplicate_attempt(self):
        with self.assertRaisesRegex(ValueError, 'seed key'):
            entry.worker(self.root, 1, str(self.seed), 'pin', 'session')
        paired.Pair(self.root / 'same', 'A')
        with self.assertRaises(FileExistsError):
            paired.Pair(self.root / 'same', 'A')


if __name__ == '__main__':
    unittest.main()
