"""Exercise the engineering cursor with paired CPU updates and real checkpoint transactions."""
from contextlib import contextmanager
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from checkpoints import Checkpoints, digest, read
from policy_storage import Policy


class RollingSixTest(unittest.TestCase):
    def test_retry_two_writes_then_third_step(self):
        here = Path(__file__).resolve().parent
        original = here.parents[1]/'EXP-002'
        folders = [here/'ascend-pair', original/'v1.1/code', original/'v0.6/code', original/'v0.6/engineering']
        self.enterContext(patch.object(sys, 'path', list(map(str, folders)) + sys.path))
        import rolling_six17 as runner
        from paired_step import save
        from recovery_gate import TrialLearner, tensor_digest
        from resume17 import resume
        from train11 import _batch, _update

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        store = Checkpoints(root, Policy('1.7B', 'smoke-retry', 1, '1'*64, (3,), 1, 4, 0))
        starts = []

        def draw(inputs, index):
            trace = dict(step=1+index//8, position=index, valid_tokens=8, rewards=[0, 1]*4,
                         q_sha256=digest(index), outcomes=[dict(token_sha256=digest(j)) for j in range(8)],
                         rng=dict(streams=[dict(end=bytes([index, j]).hex()) for j in range(4)]))
            return trace, [], 0., digest(trace)

        @contextmanager
        def learners(folder, start, through, recovered):
            starts.append(start)
            arms = {}
            for arm in 'AB':
                model = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
                with torch.no_grad():
                    model.weight.zero_()
                learner = TrialLearner(model)
                if recovered:
                    resume(learner, arm, recovered)
                arms[arm] = learner
            yield arms

        def update(current, arms, inputs, folder, store, previous, streak):
            traces = [draw(inputs, i)[0] for i in range(8*(current-1), 8*current)]
            stats = _batch(traces, streak)
            updates = {}
            for i, (arm, learner) in enumerate(arms.items()):
                grad = {'weight': torch.full((2, 2), float(current+i))}
                state = _update(learner, grad, [8]*8, stats['mixed_groups'])
                updates[arm] = dict(update=state, grad_sha256=tensor_digest(grad))
            payload = dict(step=current, groups=traces, stats=stats, updates=updates)
            with store.stage(current, payload) as staging:
                for arm, learner in arms.items():
                    save(learner, arm, staging, traces)
                    if folder.name == 'cut' and arm == 'A':
                        raise InterruptedError('lost power during step two')
            return stats['empty_streak']

        self.enterContext(patch.multiple(runner, learners=learners, checked_draw=draw,
                                         smoke=lambda: (None,)*4, update=update))
        self.enterContext(patch('runtime11.release_sampler'))

        def attempt(name, end, destination=store):
            folder = root/name
            folder.mkdir()
            return runner.run_seed(destination, end, folder)

        attempt('first', 1)
        with self.assertRaises(InterruptedError):
            attempt('cut', 2)
        self.assertFalse(store.folder(2).exists())
        attempt('second', 2)
        third = attempt('third', 3)
        self.assertEqual(attempt('again', 3), third)
        self.assertEqual(starts, [1, 2, 2, 3])
        self.assertEqual(store.recover(), store.folder(3))
        self.assertTrue((store.folder(1)/'retired.json').exists())
        reference = Checkpoints(root/'reference', store.policy)
        attempt('continuous', 3, reference)
        self.assertEqual(read(store.folder(3)/'trace.json'), read(reference.folder(3)/'trace.json'))

        # Simulate a controller failure with the three local pairs at steps 2, 1, 0.
        work = root/'multi'
        meta = dict(model='Qwen3-1.7B', seeds=[1, 2, 3], pairs=['0,1', '2,3', '4,5'],
                    source='author_smoke', release='1'*64, scripts={'fake.py': '2'*64})

        def small_store(identity, slot):
            policy = Policy('1.7B', identity['run_id'], identity['seeds'][slot],
                            digest(identity), (3,), 1, 4, 0)
            return Checkpoints(work, policy)

        def phase(folder, name, pairs, commands):
            identity = read(folder.parents[1]/'identity.json')
            for slot, command in enumerate(commands):
                target = folder/f'pair_{slot}'
                target.mkdir()
                end = int(command[-1])
                if end == 2 and slot == 1:
                    runner.run_seed(small_store(identity, slot), 1, target)
                    raise InterruptedError('controller stopped')
                runner.run_seed(small_store(identity, slot), end, target)
            return 1.

        self.enterContext(patch.multiple(runner, inventory=lambda: dict(meta), checkpoint_store=small_store,
                                         phase=phase))
        multi = work/'1.7B/smoke-three'
        with self.assertRaises(InterruptedError):
            runner.controller(multi, 2)
        starts.clear()
        runner.controller(multi, 3)
        runner.controller(multi, 3)
        self.assertEqual(starts, [3, 2, 1])
        self.assertEqual(len(list((multi/'attempts').iterdir())), 2)
        meta['release'] = '9'*64
        with self.assertRaisesRegex(ValueError, 'Conflicting receipt'):
            runner.controller(multi, 3)
