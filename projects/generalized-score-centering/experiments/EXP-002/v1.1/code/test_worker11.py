"""Fault injection for phase seals, paired draws, H5 reconstruction and collection."""
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from test_train11 import portable_publish  # also sets up the archived v0.6 import paths
from test_stats11 import fake_row
import gram11
import stats11
import train11
import worker11 as worker
from interfaces import advantages, decode
from policy import seed_for
from runtime11 import SEEDS, digest


class Tokenizer:
    eos_token_id = 7
    chat_template = 'test'

    def get_vocab(self):
        return {str(i): i for i in range(8)}

    def decode(self, ids, **kwargs):
        return '<answer>1+2+3+4</answer>' if ids[0] == 1 else 'wrong'


def model(value):
    layer = torch.nn.Linear(2, 1, bias=False, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        layer.weight.fill_(value)
    return layer


def entries(seed, start, size):
    return [(dict(semantic_id=f'{seed}-{i}', numbers=[1, 2, 3, 4], target=10, interface='tags'), [i, 9])
            for i in range(start, start+size)]


def draw(policy, tokenizer, valid, row, prompt, seed, purpose):
    sid = row['semantic_id']
    keys = [seed_for('v1.0', seed, purpose, sid, lane) for lane in range(0, 8, 2)]
    results = []
    for lane in range(8):
        ids = [1 if lane < prompt[0] % 9 else 2, 3, 4, 7]
        item = decode(tokenizer, valid, ids, row)
        item['q_sha256'] = digest([lane, sid, worker._policy_hash(policy)])
        results.append(item)
    proof = [dict(lengths=[4, 4], shape=[4, 2, 151936], effective_sha256=digest([key, 'q']),
                  raw_sha256=digest(key), normalization_error=[[0., 0.]]*4, rounding_error=[[0., 0.]]*4)
             for key in keys]
    rewards = [item['reward'] for item in results]
    streams = [dict(seed=key, start='aa', end='bb', draws=16, device='cpu') for key in keys]
    return dict(semantic_id=sid, prompt=prompt, seeds=keys, width=2, outcomes=results, row_error=0.,
                valid_tokens=32, rewards=rewards, advantages=advantages(rewards),
                q_sha256=digest([item['q_sha256'] for item in results]), normalization=proof,
                rng=dict(torch=str(torch.__version__), streams=streams)), []


def vectors(i):
    return [[torch.tensor([float(i+j), float(j*j), float(j*i)])] for j in range(8)]


def measure(learner, initial, trace, parts, *, seed, detailed, repeat, batch, cache):
    i = trace['prompt'][0]
    row = fake_row(i, seed, initial=worker._policy_hash(learner) == worker._policy_hash(initial))
    if cache is not None:
        for pair in range(4):
            key, saved = cache.lookup(initial, torch.tensor([i]), torch.tensor([pair]))
            if saved is None:
                cache.store(key, [cache.pack(torch.tensor([float(i)]))])
    if batch is not None:
        batch.add(vectors(i), row['rewards'], row['proxy'], trace['valid_tokens'])
    return row


@contextmanager
def changed(path, mutate=None):
    """Swap a receipt and its hash together to exercise deeper consistency checks."""
    previous = path.read_bytes()
    try:
        if mutate is None:
            path.unlink()
        else:
            payload = worker.retrieve(path)
            mutate(payload)
            path.unlink()
            worker.record(path, payload)
        yield
    finally:
        path.write_bytes(previous)


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(worker, 'publish', portable_publish))
        self.budget = self.enterContext(patch.object(worker.runtime11, 'budget_event', create=True))
        self.draw = self.enterContext(patch.object(worker, 'draw', side_effect=draw))
        self.measure = self.enterContext(patch.object(gram11, 'measure', side_effect=measure))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(worker, 'RELEASE', self.root))
        self.seed = SEEDS[0]
        self.case = self.root/'seeds'/str(self.seed)
        self.folder = self.case/'diagnostics'
        self.plan = dict(train=entries(self.seed, 300, 256), cal=entries(self.seed, 0, 24),
                         hold=entries(self.seed, 100, 48), eval=entries(self.seed, 200, 32))
        self.identity = dict(tier='standard', release='frozen')
        self.tokenizer = Tokenizer()
        self.valid = set(self.tokenizer.get_vocab().values())
        self.sampler = model(1).requires_grad_(False)
        self.initial = model(1).requires_grad_(False)
        self.cache = gram11.FrozenLogits(self.initial)
        self.arms = {'A': model(2), 'B': model(3)}
        self.enterContext(patch.object(train11, 'restore_arm', side_effect=lambda *a: self.arms[a[-2]]))
        self.enterContext(patch.object(worker, '_inputs', side_effect=lambda *a:
                                       (dict(self.plan), self.tokenizer, self.valid)))
        files = ('model.safetensors', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt')
        info = dict(model_check=dict(hashes={k: digest(k) for k in files}))
        (self.root/'input_check.json').write_text(json.dumps(info))
        (self.root/'execution_freeze.json').write_text(json.dumps(self.identity))
        states = {a: dict(state=dict(bf16_sha256=worker._policy_hash(m))) for a, m in self.arms.items()}
        self.history = [dict(update=dict(arms=states, step=i, compute_s=1.), save_s=.2, save_end=i*2.,
                             finished=str(i)) for i in range(1, 33)]
        self.enterContext(patch.object(train11, '_history', return_value=self.history))
        updates = [dict(h['update'], save_s=.2, save_end=h['save_end'], finished=h['finished'], elapsed_s=1.2)
                   for h in self.history]
        policies = worker._policies(self.identity, self.seed, updates, info, worker._policy_hash(self.sampler),
                                    self.tokenizer)
        worker.record(self.case/'policies.json', policies)
        worker.record(self.case/'updates.json', updates)
        worker.record(self.case/'selection.json', worker._selection_ids(self.plan))
        portable_publish(self.case/'training_identity.json', dict(seed=self.seed, identity=self.identity,
                                                                   engineering=False))
        portable_publish(self.case/'schedule.json', dict(ids=worker._selection_ids(self.plan)['train'],
                         prompts_sha256=digest([prompt for _, prompt in self.plan['train']])))

    def seal(self, name, value):
        for seed in SEEDS[1:]:
            if name == 'calibration':
                worker.record(self.root/'seeds'/str(seed)/'calibration.json', value)
            worker.record(self.root/'barriers'/name/f'{seed}.json',
                          dict(seed=seed, execution=digest(self.identity), phase=name, sha256=digest(value)))
        worker.barrier(self.root, name, self.seed, value)

    def diagnose(self, name):
        if name == 'initial':
            plan = self.plan['cal'][:4] + self.plan['hold'][:4]
            learner = model(1)
        else:
            plan, learner = self.plan[name], self.arms['A']
        return worker.diagnose(self.folder, name, plan, self.seed, self.sampler, self.tokenizer,
                               self.valid, learner, self.initial, self.cache)

    def calibrate(self):
        fit = stats11.fit(self.diagnose('cal'))
        worker.record(self.case/'calibration.json', fit)
        self.seal('calibration', fit)

    def evaluate(self):
        worker.evaluate(self.case, self.plan['eval'], self.sampler, self.tokenizer, self.valid,
                        self.identity, self.seed)

    def test_selection_freezes_detailed_plan_and_training_order(self):
        import hashlib
        q = [row for row, _ in self.plan['train']]
        questions = [row for split in ('cal', 'hold', 'eval') for row, _ in self.plan[split]]
        def rank(row):
            key = ['v1.0', self.seed, 'schedule', row['semantic_id']]
            return hashlib.sha256(json.dumps(key, separators=(',', ':')).encode()).hexdigest()
        def pin(rows):
            return dict(count=len(rows), ids_sha256=digest([row['semantic_id'] for row in rows]))
        for name, rows in [('train', q), ('test', questions)]:
            (self.root/f'{name}.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
            (self.root/f'{worker.MODEL}_{name}.jsonl').write_text(''.join(f'[{i}]\n' for i in range(len(rows))))
        cal, hold = questions[:24], questions[24:72]
        details = dict(calibration=dict(pin(cal), interval=[0, 24]), holdout=dict(pin(hold), interval=[24, 72]),
                       detailed_A32=pin(cal[:8]+hold[:8]), detailed_initial=pin(cal[:4]+hold[:4]),
                       repeat_ht2=pin(cal[:2]+hold[:2]))
        pins = dict(training={str(self.seed): pin(sorted(q, key=rank))},
                    tiers=dict(standard=dict(seeds={str(self.seed): details})),
                    shared=dict(eval_initial_A32_B32=dict(pin(questions[72:]), interval=[72, 104])))
        result = worker.selection(self.root, pins, self.seed, 'standard')
        self.assertEqual([row for row, _ in result['train']], sorted(q, key=rank))
        details['repeat_ht2']['ids_sha256'] = digest('wrong')
        with self.assertRaisesRegex(ValueError, 'Detailed schedule'):
            worker.selection(self.root, pins, self.seed, 'standard')
        details['repeat_ht2'] = pin(cal[:2]+hold[:2])
        pins['training'][str(self.seed)] = pin(q)
        with self.assertRaisesRegex(ValueError, 'Data order'):
            worker.selection(self.root, pins, self.seed, 'standard')

    def test_self_evaluation_resume_and_weight_binding(self):
        def interrupted(*args):
            if self.draw.call_count == 35:
                raise InterruptedError
            return draw(*args)
        self.draw.side_effect = interrupted
        with self.assertRaises(InterruptedError):
            self.evaluate()
        self.draw.side_effect = draw
        self.evaluate()
        self.evaluate()
        self.assertEqual(self.draw.call_count, 97)
        for label in worker.POINTS:
            path = self.case/'eval'/label
            self.assertEqual(len(worker.retrieve(path/'complete.json')['traces']), 32)
            self.assertEqual(worker.retrieve(path/'00.json')['binding']['label'], label)
        self.assertTrue(all(not m.weight.requires_grad for m in self.arms.values()))
        path = self.case/'eval'/'A32'/'01.json'
        for change in (dict(label='B32'), dict(index=0), dict(seed=SEEDS[1]), dict(policy_sha256=digest(1))):
            with self.subTest(change=change), changed(path, lambda x: x['binding'].update(change)):
                with self.assertRaisesRegex(ValueError, 'self-evaluation'):
                    self.evaluate()
        with changed(path), self.assertRaisesRegex(ValueError, 'sealed'):
            self.evaluate()
        self.tokenizer.chat_template = 'changed'
        with self.assertRaisesRegex(ValueError, 'frozen evaluation'):
            self.evaluate()
        self.tokenizer.chat_template = 'test'
        self.arms['B'] = model(4)
        with self.assertRaisesRegex(ValueError, 'weights'):
            self.evaluate()
        self.assertEqual(self.draw.call_count, 97)

    def test_raw_draw_validation(self):
        question, prompt = self.plan['cal'][1]
        trace, _ = draw(self.sampler, self.tokenizer, self.valid, question, prompt, self.seed, 'probe')
        for mutate in (lambda t: t['seeds'].reverse(), lambda t: t['outcomes'][0].update(reward=0),
                       lambda t: t['normalization'][2].update(shape=[4, 1, 151936]),
                       lambda t: t['normalization'][1]['rounding_error'][2].__setitem__(0, .01),
                       lambda t: t['rng']['streams'][0].update(draws=4),
                       lambda t: t.update(valid_tokens=0), lambda t: t.update(q_sha256=digest('different'))):
            corrupted = deepcopy(trace)
            mutate(corrupted)
            with self.assertRaises(ValueError):
                worker._verify_trace(corrupted, question, prompt, self.seed, 'probe', self.tokenizer, self.valid)

    def test_partial_holdout_and_repeated_initial(self):
        self.calibrate()
        def interrupted(*args, **kwargs):
            if args[2]['prompt'][0] == 103:
                raise InterruptedError
            return measure(*args, **kwargs)
        self.measure.side_effect = interrupted
        with self.assertRaises(InterruptedError):
            self.diagnose('hold')
        self.assertEqual(len(list((self.folder/'hold').glob('row_*.json'))), 3)
        self.assertFalse((self.folder/'hold'/'batch_00.json').exists())
        self.measure.side_effect = measure
        self.cache = gram11.FrozenLogits(self.initial)
        hold = self.diagnose('hold')
        reference = gram11.BatchAccumulator(verify=True)
        for i, row in enumerate(hold[:8]):
            reference.add(vectors(100+i), row['rewards'], row['proxy'], 32)
        basis = worker.retrieve(self.folder/'hold'/'batch_00.json')['basis']
        self.assertEqual(basis['tokens'], 256)
        self.assertEqual(basis['gram'], reference.result()['gram'])
        calls = self.draw.call_count
        self.assertEqual(self.diagnose('hold'), hold)
        self.assertEqual(self.draw.call_count, calls)
        repeated = self.diagnose('initial')
        self.assertEqual(sum(row['cache_hits'] for row in repeated), 16)
        self.assertEqual(sum(row['cache_misses'] for row in repeated), 16)
        self.assertEqual([r['trace_sha256'] for r in repeated[4:]], [r['trace_sha256'] for r in hold[:4]])

    def test_calibration_seal_blocks_other_seed_or_stale_fit(self):
        self.calibrate()
        member = self.root/'barriers'/'calibration'/f'{SEEDS[2]}.json'
        with changed(member, lambda x: x.update(seed=self.seed)), self.assertRaises(ValueError):
            self.diagnose('hold')
        with changed(self.case/'calibration.json', lambda x: x.update(stale=True)), self.assertRaises(ValueError):
            self.diagnose('hold')
        other_fit = self.root/'seeds'/str(SEEDS[2])/'calibration.json'
        with changed(other_fit, lambda x: x.update(stale=True)), self.assertRaisesRegex(ValueError, 'Stale'):
            self.diagnose('hold')
        with changed(self.folder/'cal'/'row_010.json'), self.assertRaisesRegex(ValueError, 'journal'):
            self.diagnose('cal')
        self.assertEqual(self.draw.call_count, 24)

    def test_collect_checks_sealed_evidence(self):
        self.seal('training', digest(self.history[-1]))
        self.calibrate()
        self.seal('hold', self.diagnose('hold'))
        repeated = self.diagnose('initial')
        self.assertEqual(sum(row['cache_hits'] for row in repeated), 32)
        self.seal('initial', repeated)
        self.evaluate()
        worker.record(self.case/'finished.json', worker._finish(self.case, digest(self.identity), self.seed))
        data = worker.collect(self.root, self.seed)
        self.assertEqual([len(data[k]) for k in ('cal', 'hold', 'initial', 'batches', 'updates')],
                         [24, 48, 8, 6, 32])
        self.assertEqual([len(seq) for seq in data['eval'].values()], [32, 32, 32])
        for path, mutate in [
            (self.folder/'hold'/'row_010.json', lambda x: x.update(elapsed_s=42.)),
            (self.folder/'hold'/'batch_02.json', lambda x: x['basis'].update(tokens=1)),
            (self.folder/'traces'/f'{self.seed}-2.json', lambda x: x.update(valid_tokens=4)),
            (self.case/'eval'/'B32'/'01.json', lambda x: x['trace'].update(prompt=[])),
            (self.case/'selection.json', lambda x: x['train'].reverse()),
        ]:
            with self.subTest(path=path), changed(path, mutate), self.assertRaises(ValueError):
                worker.collect(self.root, self.seed)
        with changed(self.case/'eval'/'B32'/'complete.json'), self.assertRaisesRegex(ValueError, 'sealed'):
            self.evaluate()
        with changed(self.folder/'hold'/'row_030.json'), self.assertRaisesRegex(ValueError, 'Missing'):
            worker.collect(self.root, self.seed)
        self.history[-1]['update']['compute_s'] += 1
        with self.assertRaisesRegex(ValueError, 'checkpoint index'):
            worker.collect(self.root, self.seed)


if __name__ == '__main__':
    unittest.main()
