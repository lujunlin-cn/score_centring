import json
import random
import tarfile
import unittest

from interfaces import (AUTHOR, INTERFACES, MODELS, ROOT, advantages, decode, draw_seed, grade,
                        messages, score)
from prepare import generate
from analyze import bootstrap, contrasts, decision, summary


class Interfaces(unittest.TestCase):
    row = dict(numbers=[2, 2, 3, 6], target=4, interface='tags')

    def test_generator(self):
        rng = random.Random(0)
        for _ in range(100):
            d = generate(rng)
            self.assertEqual(score(d['solution'], d['numbers'], d['target']), (1, 'correct'))

    def test_exact(self):
        self.assertEqual(grade('<answer>6/(3/2)+2-2</answer>', dict(self.row, numbers=[6, 3, 2, 2, 2]))[0], 1)
        self.assertEqual(grade('<answer>6/(3-2)-2</answer>', self.row)[0], 1)
        for text, category in [('6/(3-2)-2', 'format'), ('<answer>2**2</answer>', 'expression'),
                               ('<answer>6/(2-2)+3</answer>', 'expression'), ('<answer>4</answer>', 'numbers'),
                               ('<answer>2+2+3+6</answer>', 'math')]:
            self.assertEqual(grade(text, self.row)[1], category)

    def test_interfaces(self):
        a = '<answer>6/(3-2)-2</answer>'
        b = '<answer>4</answer>'
        self.assertEqual(grade(b + a + '<answer>4', self.row)[0], 1)
        self.assertEqual(grade(a + b, self.row)[0], 0)
        self.assertEqual(grade(a, dict(self.row, interface='bare'))[0], 0)
        self.assertEqual(grade('<think>x</think>6/(3-2)-2', dict(self.row, interface='suffix'))[0], 1)
        self.assertEqual(grade(a, self.row, True)[0], 0)
        self.assertIn('2, 2, 3, 6 exactly', messages('A', self.row)[0]['content'])
        self.assertEqual(messages('D', self.row)[1]['content'], AUTHOR.format(**self.row))
        self.assertEqual(INTERFACES['P2'], 'suffix')

    def test_advantage(self):
        self.assertEqual(advantages([1]+[0]*7), [1.75]+[-.25]*7)
        self.assertEqual(advantages([1]*8), [0]*8)
        with self.assertRaises(ValueError):
            advantages([-1]*8)

    def test_eos(self):
        class Decoder:
            eos_token_id = 151645

            @staticmethod
            def decode(seq, **kw):
                return '<answer>6/(3-2)-2</answer>'
        self.assertEqual(decode(Decoder(), {0, 151645}, [0, 151645], self.row)['reward'], 1)
        for seq in ([0], [151645, 151645], [151936, 151645]):
            with self.assertRaises(ValueError):
                decode(Decoder(), set(), seq, self.row)

    def test_smoke(self):
        with tarfile.open(ROOT / 'logs/smoke.tar.gz') as tar:
            for i, model in enumerate(MODELS):
                for cell in 'ABCD':
                    row = json.load(tar.extractfile(f'smoke/node_{i}/{cell}/group_00.json'))
                    self.assertEqual(row['model'], model)
                    self.assertTrue(row['replay'])
                    self.assertEqual(row['seed'], draw_seed('smoke', row['question']['semantic_id']))
                    self.assertLessEqual(row['row_error'], 2e-6)
                    self.assertEqual(len(row['q_hashes']), 8)
                    self.assertTrue(all(len(s) == 8 for s in row['first_tokens']))


class Gates(unittest.TestCase):
    def test_effects(self):
        self.assertEqual(contrasts(0, .125, .25, .75), (.4375, .3125, .375))
        rows = [dict(accuracy=i/32, mixed=i%2, collapse=1) for i in range(32)]
        data = {(m, c): rows for m in MODELS for c in 'ABCD'}
        result = bootstrap(data, list('ABCD'))
        for r in result:
            self.assertEqual(r['draws'], 1000)
            if r['term'] in ('prompt', 'interaction'):
                self.assertEqual(r['sd'], 0)
        self.assertGreater(next(r['sd'] for r in result if r['term'] == 'dataset'), 0)

    def test_threshold(self):
        rows = [dict(correct=int(i < 13), mixed=int(i < 7), collapse=0, all_wrong=int(i >= 13),
                     all_correct=0, format=0, expression=0, numbers=0, math=0, truncated=0, tokens=8)
                for i in range(32)]
        self.assertTrue(summary('m', 'A', rows)['eligible'])
        rows[0]['mixed'] = 0
        self.assertFalse(summary('m', 'A', rows)['eligible'])

    def test_promotion(self):
        table = [dict(model=m, cell=c, correct=13, eligible=True) for m in MODELS for c in 'ABCD']
        self.assertEqual(decision(table, [])['selected'], 'D')
        table[3]['eligible'] = False
        self.assertEqual(decision(table, [])['selected'], 'B')
        for r in table[:4]:
            r['eligible'] = False
        self.assertEqual(decision(table, [])['stop'], 'no_common_candidate')
        effects = [dict(metric='accuracy', term='prompt', estimate=.05, low=-.1)]
        self.assertTrue(decision(table, effects)['ablate'])
        table[0]['correct'] = 0
        outcome = decision(table, effects)
        self.assertEqual(outcome['stop'], 'zero_reward')
        self.assertIsNone(outcome['selected'])
        self.assertFalse(outcome['ablate'])
        with self.assertRaises(ValueError):
            decision(table[1:], [])
