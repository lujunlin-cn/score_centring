"""CPU fixtures and the archived December 16 traces. Uses only temporary output."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import build_arm17 as builder

sys.path[:0] = [str(p) for p in (builder.ENG3, builder.PAIR, builder.EXP2 / 'v1.1/code',
                                  builder.EXP2 / 'v0.6/code', builder.EXP2 / 'v0.6/engineering')]

import torch
import arm17
import report17
import state17
from checkpoints import digest, file_hash, publish, read
from paired_step import save
from probe_paired_step import scoped
from recovery_gate import TrialLearner, tensor_digest
from state17 import ArmStore, ArmPolicy, PAIRS, SEEDS, audit_step, trace_digest
from train11 import _batch, _model_receipt, _update


ARCHIVE = builder.PAIR / 'runs' / '20261216' / 'restart17a'


def previous_group(slot, position):
    return read(ARCHIVE / f'continuous_{slot}' / f'group_{position}.json')


def learner():
    network = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        network.weight.zero_()
    return TrialLearner(network)


def cpu_step(model, arm, gradients, traces, streak):
    stats = _batch(traces, streak)
    grad = tensor_digest(gradients)
    result = _update(model, gradients, [g['valid_tokens'] for g in traces], stats['mixed_groups'])
    return dict(arm=arm, grad_sha256=grad, update=result)


def small_store(root, identity, slot):
    policy = ArmPolicy('1.7B', root.name, SEEDS[slot], digest(identity), (2,), 1, 4, 0)
    return ArmStore(root / 'restarted', policy)


class ArmTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.dict(os.environ, GSC_DEADLINE='inf'))

    def test_source_bundle_and_isolated_cli(self):
        first, checksum = builder.bundle()
        self.assertEqual((first, checksum), builder.bundle())
        files = builder.sources()
        for name, body in files.items():
            (self.temp / name).write_bytes(body.encode('utf-8'))
        with patch.object(arm17, 'HERE', self.temp), patch.dict(os.environ, GSC_ARM17_BUNDLE=checksum):
            self.assertEqual(arm17.source_hash(), checksum)
            (self.temp / 'probe.py').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                arm17.source_hash()
            (self.temp / 'probe.py').write_bytes(files['probe.py'].encode('utf-8'))
        result = subprocess.run([sys.executable, '-B', str(self.temp / 'arm17.py'), '--help'],
                                capture_output=True, check=True)
        self.assertIn(b'continuous', result.stdout)
        self.assertNotIn(b'formal', result.stdout)

    def test_fixed_deadline(self):
        self.assertEqual(arm17.deadline('2026-12-19T10:33:00+08:00'), arm17.CUTOFF)
        self.assertEqual(arm17.deadline('2026-12-19T02:33:00+00:00'), arm17.CUTOFF)
        for value in ('2026-12-19T10:33:01+08:00', '2026-12-19T00:00:00', 'invalid'):
            with self.assertRaises(ValueError):
                arm17.deadline(value)

    def test_original_signatures_and_masked_groups(self):
        old = builder.history()
        for slot, seed in enumerate(SEEDS):
            folder = ARCHIVE / f'continuous_{slot}'
            for step in (1, 2):
                updates = read(folder / f'updates_{step}.json')
                record = dict(seed=seed, step=step, updates={'A': updates['updates']['A']},
                              stats=updates['stats'], timing=[r['arms']['A'] for r in updates['timing']],
                              groups=[previous_group(slot, i) for i in range(8 * (step - 1), 8 * step)])
                signature = audit_step(record, seed, step, arm17.PROMPT, 0)
                reference = old['steps'][str(seed)][step - 1]
                self.assertEqual(reference, {k: signature[k] for k in reference})
                self.assertEqual(signature['trace_sha256'], read(folder / f'step_{step}.json')['trace_sha256'])
                record['groups'][0]['rewards'][0] ^= 1
                with self.assertRaises(ValueError):
                    audit_step(record, seed, step, arm17.PROMPT, 0)

    def test_zero_batch_preserves_all_state_and_fourth_stops(self):
        model = learner()
        baseline = _model_receipt(model)
        groups = [previous_group(0, i) for i in range(8)]
        for group in groups:
            group['advantages'] = [0.] * 8
            group['rewards'] = [0] * 8
        stopped = self.temp / 'stopped.json'
        for streak in range(3):
            stats, branch = arm17.complete_update(model, {}, groups, streak, stopped, cpu_step)
            self.assertEqual(stats['empty_streak'], streak + 1)
            self.assertEqual(branch['grad_sha256'], tensor_digest({'weight': torch.zeros(2, 2)}))
            self.assertEqual(baseline, branch['zero_before'])
            self.assertEqual(baseline, _model_receipt(model))
            self.assertFalse(stopped.exists())
        with self.assertRaisesRegex(RuntimeError, 'Four consecutive'):
            arm17.complete_update(model, {}, groups, 3, stopped, cpu_step)
        self.assertEqual(read(stopped)['step'], 1)
        self.assertEqual(baseline, _model_receipt(model))

    def test_checkpoint_payload_state_and_rng_are_revalidated(self):
        """A stale master, optimizer or RNG payload cannot retain an old trace."""
        policy = ArmPolicy('1.7B', 'smoke-content', SEEDS[0], '1' * 64, (1,), 1, 4, 0)
        store = ArmStore(self.temp, policy)
        model = learner()
        groups = [dict(step=1, position=i, semantic_id='s', prompt=[], seeds=[1, 2, 3, 4],
                        width=2, row_error=0., outcomes=[], rewards=[0] * 8,
                        advantages=[0.] * 8, valid_tokens=8, q_sha256='q',
                        normalization=[], rng={'streams': [dict(end='00')] * 4})
                  for i in range(8)]
        # The content checker only needs a complete checkpoint trace for this fixture.
        for group in groups:
            group['normalization'] = [dict(lengths=[1, 1], shape=[1, 2, 151936],
                                          effective_sha256='0' * 64, raw_sha256='0' * 64)] * 4
        gradients = {'weight': torch.ones(2, 2)}
        update = _update(model, gradients, [8] * 8, 1)
        trace = dict(seed=SEEDS[0], step=1, groups=groups,
                     updates={'A': dict(arm='A', update=update, grad_sha256='0' * 64)})
        with store.stage(1, trace) as folder:
            self.assertEqual(save(model, 'A', folder, groups), 4)
        folder = store.folder(1)
        self.assertTrue(state17.single_layout(folder, policy))
        payload_path = folder / 'A_000.pt'
        original = payload_path.read_bytes()
        payload = torch.load(payload_path, map_location='cpu', weights_only=True)
        payload['master']['weight'].add_(0.5)
        torch.save(payload, payload_path)
        with self.assertRaisesRegex(ValueError, 'digest differs'):
            state17.single_layout(folder, policy)
        payload_path.write_bytes(original)
        payload = torch.load(payload_path, map_location='cpu', weights_only=True)
        payload['rng_state']['0'][0][0] ^= 1
        torch.save(payload, payload_path)
        with self.assertRaisesRegex(ValueError, 'RNG mismatch'):
            state17.single_layout(folder, policy)
        payload_path.write_bytes(original)
        payload = torch.load(payload_path, map_location='cpu', weights_only=True)
        payload['optimizer']['param_groups'][0]['lr'] = 0.02
        torch.save(payload, payload_path)
        with self.assertRaisesRegex(ValueError, 'SGD schema'):
            state17.single_layout(folder, policy)

    def test_failure_classification_persists_only_fatal_stops(self):
        transient = arm17.stop_classification(RuntimeError('device reset'))
        self.assertTrue(transient['retryable'])
        self.assertEqual(transient['category'], 'transient_device')
        fatal = arm17.stop_classification(ValueError('checkpoint hash mismatch'))
        self.assertFalse(fatal['retryable'])
        self.assertEqual(fatal['category'], 'fatal_integrity')

    def test_crash_and_32_step_retention_with_small_masters(self):
        policy = ArmPolicy('1.7B', 'smoke-long', SEEDS[0], '1' * 64, (16, 32), 1, 4, 0)
        store = ArmStore(self.temp, policy)
        model = learner()
        groups = [dict(rng=dict(streams=[dict(end='01')])) for _ in range(8)]
        for step in range(1, 33):
            state = _update(model, {'weight': torch.full((2, 2), float(step))}, [8] * 8, 1)
            payload = dict(step=step, groups=groups, stats=dict(empty_streak=0),
                           updates=dict(A=dict(update=state)))
            if step == 17:
                with self.assertRaises(InterruptedError):
                    with store.stage(step, payload) as stage:
                        save(model, 'A', stage, groups)
                        raise InterruptedError('Interrupted before publication')
                self.assertEqual(store.recover(), store.folder(16))
            with store.stage(step, payload) as stage:
                self.assertEqual(save(model, 'A', stage, groups), 4)
        self.assertEqual(store.recover(), store.folder(32))
        self.assertEqual([i for i in range(1, 33) if (store.folder(i) / 'A_000.pt').exists()], [16, 31, 32])
        self.assertEqual(len(store._history(repair=False)), 32)
        self.assertFalse(any(store.case.rglob('B_*.pt')))
        restored = learner()
        arm17.resume(restored, 'A', store.folder(32))
        self.assertEqual(_model_receipt(restored), _model_receipt(model))
        with (store.folder(32) / 'A_000.pt').open('r+b') as stream:
            stream.write(b'BAD')
        with self.assertRaisesRegex(ValueError, 'Corrupt'):
            store.recover()

    def test_device_binding_is_private(self):
        from paired_step import ARMS
        for fn in (arm17.consume, arm17.learner_for, arm17.step):
            borrowed = scoped(fn, ARMS=('sampler', 'A'))
            self.assertEqual(borrowed.__globals__['ARMS'].index('A'), 1)
            self.assertEqual(fn.__globals__['ARMS'], ARMS)
            self.assertEqual(ARMS.index('A'), 0)

    def test_controller_resume_continuous_and_reverification(self):
        # Exercise the real transaction, replay, audit and summary entry points.
        # Replace the expensive NPU calls with small BF16/FP32 CPU tensors.
        root = self.temp / 'smoke-controller'
        previous = self.temp / 'previous.json'
        publish(previous, builder.history())
        meta = dict(release='f' * 64, scripts={}, source='author_smoke')
        deadline = time.time() + 5000
        identity = dict(meta, source_sha256='1' * 64, deadline=deadline, run_id=root.name,
                        prompt_sha256=arm17.PROMPT, seeds=list(SEEDS), pairs=list(PAIRS))
        phases = []

        def simulate(folder, stage, pairs, commands):
            phases.append(stage)
            for slot, (pair, command) in enumerate(zip(pairs, commands, strict=True)):
                self.assertEqual(command[-1], folder.name)
                case = folder / f'pair_{slot}'
                case.mkdir()
                publish(case / 'environment.json', dict(seed=SEEDS[slot], visible=pair, deterministic=True,
                                                        release=identity['release'], process_thp_disabled=1))
                store = small_store(root, identity, slot)
                start = 2 if stage == 'resume' else 1
                stop = 1 if stage == 'first' else 2
                process = f'{slot}-{stage}'
                context = dict(phase=stage, seed=SEEDS[slot], attempt=folder.name, process=process,
                               recovery=None, startup_s=1, recovery_times={})
                model = learner()

                def draw(position):
                    group = previous_group(slot, position)
                    return group, [], 1., trace_digest(group)

                def backward(model, arm, trace, parts, key, grads, *, optimized):
                    if any(trace['advantages']):
                        gradients = grads.setdefault('weight', torch.zeros(2, 2))
                        gradients.add_(trace['position'] + 1)
                    return dict(position=trace['position'], trace_sha256=key, backward_s=.5)

                streak = 0
                if stage == 'resume':
                    streak, context['recovery'], context['recovery_times'] = arm17.restore_step(
                        model, store.recover(), draw, SEEDS[slot])
                with ThreadPoolExecutor(1) as pool:
                    for current in range(start, stop + 1):
                        streak = arm17.advance(case, store, model, draw, pool, backward, cpu_step, context,
                                               current, streak)
                if stage == 'continuous':
                    proof = [file_hash(case / f'step_{i}.json') for i in (1, 2)]
                else:
                    proof = [digest(row) for row in store._history(repair=False)]
                publish(case / 'result.json', dict(seed=SEEDS[slot], phase=stage, target=stop, proof=proof))
            return 12.

        if os.name == 'nt' and 'resource' not in sys.modules:
            sys.modules['resource'] = SimpleNamespace(RUSAGE_SELF=0,
                                                     getrusage=lambda _: SimpleNamespace(ru_maxrss=10))
            self.addCleanup(sys.modules.pop, 'resource')
        self.enterContext(patch.object(torch, 'npu', SimpleNamespace(max_memory_allocated=lambda _: 123), create=True))
        self.enterContext(patch.object(arm17.signal, 'ITIMER_REAL', 0, create=True))
        self.enterContext(patch.object(arm17.signal, 'setitimer', create=True))
        self.enterContext(patch.object(arm17.os.path, 'ismount', return_value=True))
        self.enterContext(patch.multiple(arm17, inventory=lambda: meta, definition=lambda *a: identity,
                                         phase=simulate, HERE=self.temp, PARAMS=4))
        for module in (report17, state17):
            self.enterContext(patch.object(module, 'store_for', small_store))
        args = ('2030-01-01T00:00:00+00:00', deadline, identity['source_sha256'])
        arm17.controller(root, 'first', *args)
        self.assertEqual(read(root / 'run_manifest.json')['status'], 'PARTIAL')
        arm17.controller(root, 'all', *args)
        self.assertEqual(phases, ['first', 'resume', 'continuous'])
        self.assertEqual(read(root / 'run_manifest.json')['status'], 'COMPLETE')
        self.assertEqual(len((root / 'metrics.csv').read_bytes().splitlines()), 13)
        before = file_hash(root / 'complete.json')
        arm17.controller(root, 'verify', *args)
        self.assertEqual(file_hash(root / 'complete.json'), before)
        with self.assertRaisesRegex(ValueError, 'absolute deadline'):
            arm17.controller(root, 'all', args[0], deadline + 1, args[2])
        damaged = small_store(root, identity, 0).folder(1) / 'A_000.pt'
        with damaged.open('r+b') as file:
            file.write(b'DAMAGED')
        with self.assertRaisesRegex(ValueError, 'Corrupt'):
            arm17.controller(root, 'verify', *args)
        self.assertEqual(read(root / 'run_manifest.json')['status'], 'FAILED')


if __name__ == '__main__':
    unittest.main()
