"""Compare CPU-only probes to actual EXP-002 sampler and learner validation."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from threading import Event
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import accelerated_learner
import fused_rollout
from paired_training import group_hashes
import probe_cpu_overlap as probe
from training import ordered_groups


class Tokenizer:
    eos_token_id = 36

    def decode(self, ids, **options):
        return '<answer>1+2+3+4</answer>' if len(ids)%2 else '<answer>1</answer>'


class CpuChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.tokenizer = Tokenizer()
        self.options = dict(vocab=37, eos=self.tokenizer.eos_token_id)
        self.enterContext(patch.object(accelerated_learner, 'EOS', self.options['eos']))
        self.lengths = ((18, 32), (1, 6), (17, 3), (34, 11))
        self.pairs = probe.synthetic(self.lengths, **self.options)

    def reference(self):
        trace = dict(width=2, outcomes=[])
        parts, errors = [], []
        for pair in self.pairs:
            a, part, err = fused_rollout._grade_pair(self.tokenizer, set(range(37)),
                dict(interface='tags', numbers=[1, 2, 3, 4], target=10), pair)
            trace['outcomes'].extend(a)
            parts.append(part)
            errors.append(err)
        hashes = group_hashes(trace, parts)['parts']
        accelerated_learner._check_group(parts, self.options['vocab'])
        for index, item in enumerate(hashes):
            lanes = trace['outcomes'][index*2:index*2+2]
            item.update(lane_q=[lane['q_sha256'] for lane in lanes], max_error=errors[index])
        return hashes

    def test_production_checks_token_lane_pair_and_original_order(self):
        expected = self.reference()
        for mode in ('reference', 'strict', 'owned', 'reseal'):
            for chunk in (1, 16, 128):
                actual, _ = probe.validate_group(self.pairs, mode, chunk=chunk, **self.options)
                self.assertEqual(actual, expected)
        self.assertEqual([tuple(row['lengths']) for row in expected], list(self.lengths))

    def test_tail_included_in_paired_hash_but_excluded_from_lane_hash(self):
        old = self.reference()[0]
        self.pairs[0][1][20, 0, 9] += .1
        actual = self.reference()[0]
        self.assertEqual(old['lane_q'], actual['lane_q'])
        self.assertNotEqual(old['q'], actual['q'])
        for mode in ('strict', 'owned', 'reseal'):
            self.assertEqual(probe.validate_group(self.pairs, mode, **self.options)[0][0], actual)
        self.pairs[0][1][20, 0, 9] = float('nan')
        for mode in ('reference', 'strict', 'owned', 'reseal'):
            with self.assertRaisesRegex(ValueError, 'Nonfinite'):
                probe.validate_group(self.pairs, mode, **self.options)

    def test_corruption_of_selected_probability_normalization_eos_or_tokens(self):
        for kind in ('negative', 'nan', 'selected', 'sum', 'eos', 'token'):
            pairs = probe.synthetic(self.lengths, **self.options)
            ids, q = pairs[0]
            if kind == 'negative':
                q[0, 0, 1] = -.1
            elif kind == 'nan':
                q[0, 0, 2] = float('nan')
            elif kind == 'selected':
                pos = ids[0, 0, 0].item()
                q[0, 0, (pos+1)%37] += q[0, 0, pos]
                q[0, 0, pos] = 0
            elif kind == 'sum':
                q[7, 1] *= .999
            elif kind == 'eos':
                ids[17, 0] = 2
            else:
                ids[0, 1] = 37
            for mode in ('reference', 'strict', 'owned', 'reseal'):
                with self.subTest(kind=kind, mode=mode), self.assertRaises(ValueError):
                    probe.validate_group(pairs, mode, **self.options)

    def test_truncation_and_cross_lane_padding(self):
        self.pairs = probe.synthetic([(1024, 1), *self.lengths[1:]], **self.options)
        self.pairs[0][0][-1, 0] = 3
        self.assertEqual(self.reference(), probe.validate_group(self.pairs, 'reseal', **self.options)[0])

    def test_owned_rejects_tensor_mutation_reseal_detects_external_alias(self):
        for key in (0, 1):
            with probe.Group('owned', **self.options) as jobs:
                for i, pair in enumerate(self.pairs):
                    jobs.receive(i, pair)
                checked, _ = jobs.finish()
            self.pairs[0][key][0, 0, 0] += 1
            with self.assertRaisesRegex(RuntimeError, 'changed'):
                checked[0].consume()
            self.pairs = probe.synthetic(self.lengths, **self.options)
        with probe.Group('reseal', **self.options) as jobs:
            for i, pair in enumerate(self.pairs):
                jobs.receive(i, pair)
            checked, _ = jobs.finish()
        self.pairs[0][1].numpy()[0, 1, 1] = .2
        checked[0].consume()  # NumPy writes bypass the PyTorch version counter.
        with self.assertRaisesRegex(RuntimeError, 'digest'):
            checked[0].consume(reseal=True)

    def test_duplicate_incomplete_or_repeated_group(self):
        with probe.Group('strict', **self.options) as jobs:
            jobs.receive(3, self.pairs[3])
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                jobs.receive(3, self.pairs[3])
            with self.assertRaisesRegex(RuntimeError, 'Missing'):
                jobs.finish()
            for i in range(3):
                jobs.receive(i, self.pairs[i])
            jobs.finish()
            with self.assertRaisesRegex(RuntimeError, 'repeated'):
                jobs.finish()
        self.assertFalse(jobs.pending)

    def test_one_group_ahead_keeps_callback_and_check_order(self):
        started = []
        next_draw = Event()
        expected = self.reference()

        def draw(index):
            started.append(index)
            if index == 1:
                next_draw.set()
            checks, _ = probe.validate_group(self.pairs, 'strict', **self.options)
            return checks

        with ThreadPoolExecutor(max_workers=1) as pool:
            for index, group in ordered_groups(draw, 0, 8, pool):
                if index == 0:
                    self.assertTrue(next_draw.wait(3))
                    self.assertEqual(started, [0, 1])
                self.assertLessEqual(max(started), index+1)
                self.assertEqual(group, expected)
        self.assertEqual(started, list(range(8)))


if __name__ == '__main__':
    unittest.main()
