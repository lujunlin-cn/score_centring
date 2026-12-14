"""CPU checks for real EOS masking, g02 bytes, HT coverage, VJPs and checkpoint provenance."""
import copy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import accelerated_learner
import diagnostics
import paired_distributions
import parallel_sampling
import policy
import probe_adapted_diagnostics as probe
from build_data import record
from objective import objective
from recovery_gate import TrialLearner, tensor_digest


class AdaptedDiagnostics(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.model = torch.nn.Linear(2, 7, bias=False)
        self.initial = copy.deepcopy(self.model).requires_grad_(False)

    def test_unequal_inclusive_eos_and_true_truncation(self):
        ids = torch.zeros(1024, 2, dtype=torch.long)
        ids[9, 0] = ids[15, 0] = probe.EOS
        self.assertEqual(probe.lengths(ids), [10, 1024])
        with self.assertRaisesRegex(ValueError, 'Missing EOS'):
            probe.lengths(ids[:200])
        ids[90, 1] = probe.EOS
        self.assertEqual(probe.lengths(ids), [10, 91])

    def test_full_g02_parity_checked_before_trimming_and_single_ulp_detected(self):
        folder = self.root/'parity/merged'
        folder.mkdir(parents=True)
        ids = torch.zeros(1024, 2, dtype=torch.long)
        ids[10, 0] = ids[15, 1] = probe.EOS
        q = torch.full((1024, 2, 4), .25)
        digests = parallel_sampling.hashes(ids, q)
        record(folder/'test_2.json', dict(short_q={t: digests[t] for t in (3, 8)}))
        record(folder/'summary.json', [dict(model='test', batch=2, length=t, q_sha256=digests[t])
                                       for t in (32, 128, 512, 1024)])
        identity = dict(model='test', seed=1, parity_sha256='test', q_sha256=digests[1024])
        with (
            patch.object(probe, 'GATE', self.root), patch.object(policy, 'VOCAB', 4),
            patch.object(parallel_sampling, 'replay', return_value=(ids, q)),
        ):
            args = self.root, 0, identity, self.initial, None, ids.unsqueeze(-1), {}
            part, origin = probe.behavior(*args)
            self.assertEqual(part[2], [11, 16])
            self.assertEqual(len(part[1]), 16)
            self.assertEqual(origin['source'], 'g02_parity')
            q[-1, 1, 0] = torch.nextafter(q[-1, 1, 0], torch.tensor(1.))
            with self.assertRaisesRegex(ValueError, 'probability mismatch'):
                probe.behavior(*args)

    def test_fallback_selects_true_unequal_pair_by_length(self):
        out = self.root/'gsc14-shared-1-01'
        out.mkdir()
        sid = 'engineering'
        for index, seed in enumerate(probe.SEEDS):
            sub = [policy.seed_for(seed, 'training', sid, i) for i in range(0, 8, 2)]
            sizes = [[11, 11], [8+index, 17+index], [5, 77], [8, 8]]
            entry = dict(seeds=sub, pairs=[dict(lengths=row) for row in sizes],
                         outcomes=[dict(tokens=[1]*n) for row in sizes for n in row])
            record(out/f'reference_{seed}.json', dict(trace=entry))
        with patch.object(probe, 'G03', self.root/'releases'/'g03'):
            result = probe.archived_pair(1, sid)
        self.assertEqual(result['seed'], probe.SEEDS[-1])
        self.assertEqual(result['offset'], 2)
        self.assertEqual(result['lengths'], [10, 19])

    def miniature(self, shared):
        inputs = torch.tensor([[1., 2.], [3., 1.]])
        tokens = torch.arange(18).reshape(9, 2, 1) % 7
        q = self.initial(inputs).softmax(-1).unsqueeze(0).repeat(9, 1, 1)
        if not shared:
            with torch.no_grad():
                self.model.weight[0, 0] += .25
        source = tokens, q, [8, 9]
        selected = [diagnostics.positions(length, 3+i) for i, length in enumerate(source[2])]

        def replay(model, prompt, ids, weights, factors, arm, *, trace):
            self.assertTrue(trace)
            self.assertEqual(arm, 'B')
            logits = model(inputs)
            return tuple((objective(logits, ids[t], weights[t], arm), logits) for t in range(len(ids)))

        @torch.no_grad()
        def distributions(initial, model, prompt, ids, weights, outputs, sites, same):
            self.assertEqual(shared, same)
            values = torch.zeros(len(ids), 2, 9, dtype=torch.float64)
            p = model(inputs).softmax(-1)
            repeat = model(inputs).softmax(-1)
            values[:, :, 1] = (weights-p).abs().amax(-1)
            vectors = {(t, lane): (weights[t, lane], p[lane], repeat[lane]) for t, lane in sites}
            return values, vectors

        trace = dict(prompt=[8, 9], rewards=[1, 0])
        original = diagnostics.replay, diagnostics.sequence_gradient
        with (
            patch.object(accelerated_learner, 'replay', replay),
            patch.object(paired_distributions, 'distributions', distributions),
        ):
            records, vectors, stats = probe.measure(self.model, self.initial, trace, source, selected,
                                                    shared=shared, synchronize=lambda: None)
        self.assertEqual(original, (diagnostics.replay, diagnostics.sequence_gradient))
        self.assertEqual(len(stats['sequence']), 4)
        self.assertEqual([s['gradient_calls'] for s in stats['sequence']], [8]*4)
        self.assertEqual([s['length'] for s in stats['sequence']], [8, 8, 9, 9])
        self.assertEqual([s['score'] for s in stats['sequence']], ['raw', 'centered']*2)
        self.assertEqual(len(vectors), 32)
        self.assertEqual(probe.validate(records, vectors, selected, source, shared), 0.)
        json.dumps([records, stats], allow_nan=False)
        return records, vectors, selected, source

    def test_full_four_sequence_eight_local_vjps_and_independent_replay(self):
        records, vectors, selected, source = self.miniature(True)
        t = selected[0][0][0]
        repeat = vectors[f'0_{t}_repeat'].copy()
        repeat[0], repeat[1] = repeat[1], repeat[0]
        vectors[f'0_{t}_repeat'] = repeat
        with self.assertRaisesRegex(RuntimeError, 'Independent'):
            probe.validate(records, vectors, selected, source, True)

    def test_fixed_post_update_policy_and_missing_ht_site(self):
        records, vectors, selected, source = self.miniature(False)
        self.assertGreater(records[0]['policy_change'], 0.)
        records[1]['positions'].pop()
        with self.assertRaisesRegex(ValueError, 'HT'):
            probe.validate(records, vectors, selected, source, False)

    def test_only_exact_engineering_directory_for_this_node_is_accepted(self):
        with patch.object(probe, 'GATE', self.root/'g02'):
            for node in (0, 1):
                folder = self.root/f'engineering-14-eight-{node}-01'
                self.assertEqual(probe.checkpoint_path(node), folder)
                self.assertEqual(probe.checkpoint_path(node, folder), folder)
                with self.assertRaisesRegex(ValueError, 'directory'):
                    probe.checkpoint_path(1-node, folder)
                with self.assertRaisesRegex(ValueError, 'directory'):
                    probe.checkpoint_path(node, self.root/'arbitrary')

    def test_reject_ordinal_instead_of_statistics_and_wrong_valid_tokens(self):
        valid = dict(norm=.1, delta_l2=.001, bf16_changes=2, valid_tokens=64)
        probe.validate_step(valid, [8]*8)
        for wrong in (1, None, dict(valid, norm=float('nan')), dict(valid, delta_l2=0.),
                      dict(valid, bf16_changes=-1), dict(valid, valid_tokens=63)):
            with self.assertRaisesRegex(ValueError, 'SGD update'):
                probe.validate_step(wrong, [8]*8)

    def test_current_training_source_and_injection_required(self):
        import training
        directory = Path(training.__file__).resolve().parent
        with patch.object(probe, '__file__', str(directory/'probe_adapted_diagnostics.py')):
            info = probe.active_training()
            self.assertEqual(info['sha256'], probe.checksum(directory/'training.py'))
            with patch.object(training, 'rollout', lambda model: None):
                with self.assertRaisesRegex(RuntimeError, 'training.py'):
                    probe.active_training()
            with patch.object(training, '__file__', str(self.root/'g03'/'training.py')):
                with self.assertRaisesRegex(RuntimeError, 'training.py'):
                    probe.active_training()

    def test_only_completed_engineering_checkpoint_may_be_loaded(self):
        self.enterContext(patch.object(probe, 'GATE', self.root/'g02'))
        self.enterContext(patch.object(policy, 'MODELS', ('test', 'other')))
        self.root = self.root/'engineering-14-eight-0-01'
        self.root.mkdir()
        trace = dict(prompt=[1], semantic_id='smoke')
        meta = dict(engineering_only=True, model='test', question='smoke', prompt=[1], g03=probe.CANDIDATE,
                    purpose='training',
                    groups=8, group_size=8, batch=2, seeds=list(range(2026121102, 2026121110)))
        record(self.root/'input.json', meta)
        pins = []
        for index in range(8):
            file = self.root/f'group_{index}.json'
            record(file, dict(index=index, outcomes=[dict(tokens=[1]) for _ in range(8)]))
            pins.append(probe.checksum(file))
        learner = TrialLearner(copy.deepcopy(self.model))
        stats = learner.step({'weight': torch.full_like(learner.master['weight'], 4.)}, [8]*8)
        metadata = dict(arm='A', traces=pins, source=probe.checksum(self.root/'input.json'), step=1)
        saved = learner.save(self.root/'A.pt', metadata)
        entry = dict(checkpoint_sha256=saved, projected=tensor_digest(dict(learner.model.named_parameters())),
                     master=tensor_digest(learner.master), step=stats, restore_check_s=.1)
        record(self.root/'update_A.json', entry)
        record(self.root/'summary.json', dict(inputs=meta, hashes=pins, replayed=8, max_q_error=0., verified_q=4,
                                             counts=[8]*8, arms={'A': entry}))
        loaded = probe.restore_engineering(self.model, self.root, 'test', trace)
        self.assertEqual(loaded['projected'], entry['projected'])
        self.assertEqual(loaded['step'], 1)
        self.assertEqual(loaded['update'], stats)
        with self.assertRaisesRegex(ValueError, 'matching'):
            probe.engineering_checkpoint(self.root, 'different', trace)
        (self.root/'failure.json').touch()
        with self.assertRaisesRegex(ValueError, 'recovery'):
            probe.engineering_checkpoint(self.root, 'test', trace)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
