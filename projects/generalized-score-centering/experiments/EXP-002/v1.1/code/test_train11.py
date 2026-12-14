"""CPU-only fault injection for the real paired checkpoint and SGD implementation."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / 'v0.6'
if (BASE / 'code').is_dir():
    sys.path.extend([str(BASE / 'code'), str(BASE / 'engineering')])
import train11 as tr


class Tokenizer:
    eos_token_id = 7

    def decode(self, ids, **kwargs):
        return '<answer>1+2+3+4</answer>' if ids == [1] else 'wrong'


def model(*args):
    layer = torch.nn.Linear(2, 1, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        layer.weight.fill_(.125)
    return layer


def rollout(sampler, tokenizer, valid, row, prompt, seed, purpose):
    sid = row['semantic_id']
    seeds = [tr.seed_for('v1.0', seed, purpose, sid, i) for i in range(0, 8, 2)]
    outcomes = []
    for lane in range(8):
        ids = [1, 7] if lane == 0 and row['mixed'] else [2, 7]
        result = tr.decode(tokenizer, valid, ids, row)
        result['q_sha256'] = tr.digest([lane, sid])
        outcomes.append(result)
    proof = [dict(lengths=[2, 2], effective_sha256=tr.digest(i)) for i in range(4)]
    rewards = [item['reward'] for item in outcomes]
    return dict(width=2, semantic_id=sid, seeds=seeds, prompt=prompt, valid_tokens=16, row_error=0.,
                rewards=rewards, outcomes=outcomes, advantages=tr.advantages(rewards), normalization=proof,
                q_sha256=tr.digest([item['q_sha256'] for item in outcomes])), []


def accumulate(learner, trace, parts, arm, gradients):
    values = torch.tensor([[2., 1.]]) if arm == 'A' else torch.tensor([[-1., 3.]])
    gradients['weight'] = gradients.get('weight', 0) + values


def portable_publish(path, data):
    # Windows has no directory fsync. Preserve the same byte and no-overwrite rules.
    from training import publish
    path.parent.mkdir(parents=True, exist_ok=True)
    publish(path, data)


class PairedTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.case = Path(folder.name) / 'case'
        self.seed = tr.SEEDS[0]
        self.identity = {'run': 'isolated'}
        self.rows = [dict(numbers=[1, 2, 3, 4], target=10, semantic_id=str(i), interface='tags', mixed=True)
                     for i in range(32 * 8)]
        self.enterContext(patch.multiple(tr, load=model, draw=rollout, _accumulate=accumulate))
        if os.name == 'nt':
            self.enterContext(patch.object(tr, 'publish', portable_publish))
        self.enterContext(redirect_stdout(io.StringIO()))

    def train(self, steps, case=None):
        return tr.train(case or self.case, self.identity, self.seed, model(), Tokenizer(), {1, 2, 7},
                        self.rows[:8*steps], [[4]] * (8*steps), steps, engineering=True)

    def test_resume_and_milestone(self):
        expected = self.train(2, self.case.parent / 'continuous')
        self.train(1)
        actual = self.train(2)
        self.assertEqual(actual['resumed_from'], 1)
        for a, b in zip(expected['updates'], actual['updates'], strict=True):
            for key in ('arms', 'groups_sha256', 'q_sha256', 'valid_tokens'):
                self.assertEqual(a[key], b[key])
        self.assertNotEqual(actual['updates'][-1]['arms']['A'], actual['updates'][-1]['arms']['B'])
        self.train(8)
        self.assertTrue((self.case / 'verified_08.json').is_file())
        self.assertEqual(len(tr._history(self.case, self.identity, self.seed)), 8)
        milestone = self.case / 'verified_08.json'
        marker = milestone.read_bytes()
        milestone.unlink()
        self.train(8)
        self.assertEqual(milestone.read_bytes(), marker)
        for arm in tr.ARMS:
            value = tr.restore_arm(self.case, self.identity, self.seed, arm, 2)
            self.assertEqual(tr.tensor_digest(dict(value.named_parameters())),
                             actual['updates'][-1]['arms'][arm]['state']['bf16_sha256'])

    def test_half_written_pair_is_not_committed(self):
        original = tr.TrialLearner.save

        def crash(learner, path, metadata):
            if metadata['arm'] == 'B':
                raise OSError('Interrupted B')
            return original(learner, path, metadata)

        with patch.object(tr.TrialLearner, 'save', crash), self.assertRaisesRegex(OSError, 'Interrupted B'):
            self.train(1)
        self.assertFalse((self.case / 'checkpoints/step_01.json').exists())
        self.assertEqual(self.train(1)['resumed_from'], 0)
        self.assertEqual(len(list(self.case.glob('checkpoints/*/A.pt'))), 2)

    def test_missing_pair_and_receipt_tampering(self):
        self.train(2)
        folder = self.case / 'checkpoints'
        (folder / 'step_01.json').rename(folder / 'missing.json')
        with self.assertRaises(ValueError):
            self.train(2)
        (folder / 'missing.json').rename(folder / 'step_01.json')
        trace = next(folder.glob('attempt_01_*/group_0.json'))
        trace.write_text(trace.read_text().replace('wrong', 'modified'))
        with self.assertRaisesRegex(ValueError, 'receipt'):
            self.train(2)

    def test_file_tampering_and_changed_schedule(self):
        self.train(1)
        self.rows[2]['semantic_id'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'rollout'):
            self.train(1)
        path = next(self.case.glob('checkpoints/*/B.pt'))
        with path.open('r+b') as fp:
            fp.write(b'bad')
        with self.assertRaisesRegex(ValueError, 'contents'):
            self.train(1)

    def test_changed_identity_and_missing_state_receipt(self):
        self.train(1)
        with self.assertRaises(ValueError):
            tr.restore_arm(self.case, {'run': 'other'}, self.seed, 'A', 1)
        states = next(self.case.glob('checkpoints/*/states.json'))
        states.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'state receipt'):
            self.train(2)

    def test_last_step_digest_and_clocks(self):
        result = self.train(2)
        last = result['updates'][-1]
        self.assertLess(last['compute_start'], last['compute_end'])
        self.assertLess(last['compute_end'], last['save_end'])
        self.assertAlmostEqual(last['compute_end'] - last['compute_start'], last['compute_s'], places=5)
        folder = self.case / 'checkpoints'
        path = folder / 'step_02.json'
        data = tr.read(path)
        original = path.read_bytes()
        for field, value in [('save_s', -10000), ('save_s', 42), ('milestone', True),
                             ('save_end', data['save_end']+1)]:
            with self.subTest(field=field, value=value):
                path.write_text(json.dumps(dict(data, **{field: value})))
                with self.assertRaises(ValueError):
                    self.train(2)
                path.write_bytes(original)
        path.rename(folder / 'hidden.json')
        with self.assertRaisesRegex(ValueError, 'Missing index'):
            self.train(2)
        (folder / 'witness_02.json').unlink()
        with self.assertRaisesRegex(ValueError, 'Sealed checkpoint'):
            self.train(2)

    def test_gap_between_index_and_witness(self):
        original_publish = tr.publish

        def interrupted(path, receipt):
            if path.name == 'witness_01.json':
                raise OSError('Interrupted index publication')
            original_publish(path, receipt)

        with patch.object(tr, 'publish', interrupted), self.assertRaises(OSError):
            self.train(1)
        folder = self.case / 'checkpoints'
        self.assertTrue((folder / 'step_01.json').is_file())
        with self.assertRaisesRegex(ValueError, 'Missing checkpoint witness'):
            tr.restore_arm(self.case, self.identity, self.seed, 'A', 1)
        self.assertEqual(self.train(1)['resumed_from'], 1)
        witness = folder / 'witness_01.json'
        self.assertEqual(tr.read(witness)['index_sha256'], tr.digest(tr.read(folder / 'step_01.json')))
        witness.unlink()
        with self.assertRaisesRegex(ValueError, 'Missing checkpoint witness'):
            self.train(1)

    def test_rng_changed_after_interrupt(self):
        self.train(1)

        def changed(*args):
            trace, parts = rollout(*args)
            trace['rng'] = {'streams': ['changed']}
            return trace, parts

        with patch.object(tr, 'draw', changed), self.assertRaisesRegex(ValueError, 'rollout'):
            self.train(2)
        self.assertFalse((self.case / 'checkpoints/step_02.json').exists())

    def test_changed_witness_stops_recovery(self):
        self.train(1)
        witness = self.case / 'checkpoints/witness_01.json'
        witness.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            self.train(1)

    def test_gradient_clip_boundary(self):
        for scalar in (127., 127.99995, 128., 129.):
            with self.subTest(scalar=scalar):
                gradients = {'weight': torch.tensor([[scalar, 0.]])}
                info = tr._update(tr._learner(), gradients, [16]*8, 8)
                factor = min(1., 1. / (info['norm'] + 1e-6))
                self.assertEqual(info['clipped'], factor < 1.)
                self.assertEqual(info['post_clip_norm'], info['norm'] * factor)
        self.assertTrue(tr._update(tr._learner(), {'weight': torch.tensor([[128., 0.]])}, [16]*8, 8)['clipped'])

    def test_legacy_is_read_only_and_engineering_only(self):
        self.identity['engineering'] = True
        original = tr._commit

        def legacy_commit(case, identity, seed, directory, previous, learners, update):
            update.pop('compute_start')
            update.pop('compute_end')
            return original(case, identity, seed, directory, previous, learners, update)

        with patch.object(tr, '_commit', legacy_commit):
            self.train(1)
        folder = self.case / 'checkpoints'
        path = folder / 'step_01.json'
        entry = tr.read(path)
        entry.pop('save_end')
        path.write_text(json.dumps(entry))
        (folder / 'witness_01.json').unlink()
        for name in ('sealed.json', 'prepared.json'):
            (folder / entry['directory'] / name).unlink()
        value = tr.restore_arm(self.case, self.identity, self.seed, 'B', 1)
        self.assertEqual(tr.tensor_digest(dict(value.named_parameters())), entry['arms']['B']['state']['bf16_sha256'])
        self.assertEqual(len(tr._history(self.case, self.identity, self.seed, verify_files=True)), 1)
        with self.assertRaisesRegex(ValueError, 'prepared digest'):
            self.train(2)
        with self.assertRaisesRegex(ValueError, 'prepared digest'):
            tr._verify_index(entry, folder / entry['directory'], last=True, recovering=False, legacy=False)

    def test_empty_streak_stops_before_sgd(self):
        for row in self.rows:
            row['mixed'] = False
        first = self.train(3)
        self.assertEqual(first['updates'][-1]['empty_streak'], 3)
        with self.assertRaisesRegex(RuntimeError, 'Four consecutive'):
            self.train(4)
        self.assertFalse((self.case / 'checkpoints/step_04.json').exists())
        with self.assertRaisesRegex(RuntimeError, 'recorded training stop'):
            self.train(4)


if __name__ == '__main__':
    unittest.main()
