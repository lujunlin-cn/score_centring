"""Race, restart, checkpoint handoff and order tests for parallel diagnostics."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import copy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event, get_ident
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import diagnostics
import fast_diagnostics
import graph_sampling
import paired_distributions
import fused_rollout
import training
from fused_behavior import FusedDecoder
from parallel_sampling import Decoder
from recovery_gate import TrialLearner
from reward_gate import generate as eager
import parallel_diagnostics as parallel
from paired_training import Pair
from training import publish, read


class ParallelDiagnosticTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.case = self.root/'case'
        self.verify = self.case/'verification'
        self.verify.mkdir(parents=True)
        self.a, self.b = [Pair(self.root/'round'/'seed', arm, timeout=2.) for arm in ('A', 'B')]

    def test_two_hosts_publish_each_trace_once_and_check_every_replay(self):
        path = self.verify/'behavior_069.json'
        value = {'rewards': [1, 0], 'q': '0'*64}
        with patch.object(parallel, 'publish', wraps=publish) as writes:
            with ThreadPoolExecutor(2) as workers:
                futures = [workers.submit(parallel.commit_behavior, pair, path, value)
                           for pair in (self.a, self.b, self.a, self.b, self.a)]
            for future in futures:
                future.result()
            self.assertEqual(writes.call_count, 1)
        self.assertEqual(read(path), value)
        with self.assertRaises(RuntimeError):
            parallel.commit_behavior(self.b, path, dict(value, q='1'*64))
        restarted = Pair(self.root/'next'/'seed', 'B', timeout=2.)
        with self.assertRaises(RuntimeError):
            parallel.commit_behavior(restarted, path, dict(value, q='2'*64))
        self.assertEqual(read(path), value)

    def reports(self, corrupt=False):
        reports = {'A': {}, 'B': {}}
        for arm, names in parallel.OWNERS.items():
            for name in names:
                folder = self.verify/name
                folder.mkdir()
                value = dict(label=name, behavior_hashes={72: 'bad' if corrupt and name=='B64' else 'abc'})
                publish(folder/'summary.json', value)
                # A resumed record uses JSON string keys. Live records have int keys.
                reports[arm][name] = read(folder/'summary.json') if name == 'shared0' else value
        return reports

    def test_b_can_finish_first_and_a_merges_canonical_order(self):
        reports = self.reports()
        self.assertEqual(parallel.collect(self.case, self.b, reports['B'], 'pin'), reports['B'])
        result = parallel.collect(self.case, self.a, reports['A'], 'pin')
        self.assertEqual(tuple(result), ('shared0', 'A16', 'B16', 'A64', 'B64'))

    def test_wrong_behavior_detected_before_outcome(self):
        reports = self.reports(corrupt=True)
        parallel.collect(self.case, self.b, reports['B'], 'pin')
        with self.assertRaisesRegex(RuntimeError, 'Behavior hash'):
            parallel.collect(self.case, self.a, reports['A'], 'pin')

    def test_early_failure_and_missing_condition(self):
        reports = self.reports()
        with self.assertRaises(ValueError):
            parallel.collect(self.case, self.b, {'B16': reports['B']['B16']}, 'pin')
        publish(self.b.folder/'failure.json', {'exception': 'simulated'})
        with self.assertRaisesRegex(RuntimeError, 'Partner failed'):
            parallel.collect(self.case, self.a, reports['A'], 'pin')

    def test_changed_release_fails_aggregation(self):
        reports = self.reports()
        parallel.collect(self.case, self.b, reports['B'], 'other')
        with self.assertRaisesRegex(RuntimeError, 'identity'):
            parallel.collect(self.case, self.a, reports['A'], 'pin')

    def test_one_group_ahead_and_serial_evaluation(self):
        model = torch.nn.Linear(2, 3)
        tokenizer, valid = object(), {1, 2, 3}
        config = dict(seed=3, model='Qwen3-0.6B', width=2)
        test = [dict(semantic_id=str(i)) for i in range(96)]
        prompts = [[i] for i in range(len(test))]
        order, _ = diagnostics.ordered_rows(test, 3, config['model'])
        active = Event()
        records = []
        current = get_ident()

        def fake_draw(model, tok, allowed, item, prompt, width, seed, purpose):
            records.append((prompt[0], purpose, get_ident()))
            if len(records) == 2:
                active.set()
            return item, prompt

        with patch.object(diagnostics, 'rollout', fake_draw), patch.object(parallel, 'fused_group', fake_draw):
            with parallel.prefetch(model, tokenizer, valid, config, test, prompts):
                for j, i in enumerate(order):
                    if j == 1:
                        self.assertTrue(active.wait(3.))
                        self.assertEqual(len(records), 2)
                    result = diagnostics.rollout(model, tokenizer, valid, test[i], prompts[i], 2, 3, 'diagnostic')
                    self.assertEqual(result, (test[i], prompts[i]))
                diagnostics.rollout(model, tokenizer, valid, test[1], prompts[1], 2, 3, 'evaluation')
            self.assertIs(diagnostics.rollout, fake_draw)
        self.assertEqual([r[0] for r in records], [*order, 1])
        self.assertTrue(all(r[2] != current for r in records[:-1]))
        self.assertEqual(records[-1][2], current)

    def test_recovery_and_unrelated_thread_use_no_prefetch(self):
        sampler = torch.nn.Linear(2, 3)
        config = dict(seed=3, model='Qwen3-1.7B', width=2)
        test = [dict(semantic_id=str(i)) for i in range(80)]
        prompts = [[i] for i in range(len(test))]
        tokenizer, valid = object(), {1, 2, 3}
        with patch.object(diagnostics, 'rollout', return_value='outside') as original, \
                patch.object(parallel, 'fused_group') as draw:
            with parallel.prefetch(sampler, tokenizer, valid, config, test, prompts):
                with ThreadPoolExecutor(1) as pool:
                    future = pool.submit(diagnostics.rollout, sampler, tokenizer, valid, test[0], prompts[0],
                                         2, 3, 'evaluation')
                    self.assertEqual(future.result(), 'outside')
            draw.assert_not_called()
            original.assert_called_once()
            self.assertIs(diagnostics.rollout, original)

    def test_both_models_freeze_the_replay_and_the_host_worker(self):
        import large_training
        for plan in (parallel.parallel_plan(), large_training.plan()['diagnostics']):
            self.assertEqual(plan['distributions'], 'paired_distributions.distributions')
            self.assertEqual(plan['distribution_plan'], paired_distributions.plan())
            self.assertEqual(plan['distribution_plan']['workers'], 1)
            self.assertEqual(plan['distribution_plan']['max_pending'], 2)
        reference = diagnostics.distributions
        for partner in (None, self.a):
            with parallel.kernels(partner):
                self.assertIs(diagnostics.distributions, paired_distributions.distributions)
                self.assertIs(diagnostics.local_point, fast_diagnostics.local_point)
                self.assertIs(fast_diagnostics.reference_distributions, reference)
            self.assertIs(diagnostics.distributions, reference)

    def test_restore_kernels_after_failure(self):
        old = diagnostics.replay, diagnostics.distributions, diagnostics.local_point, diagnostics.publish
        with self.assertRaisesRegex(RuntimeError, 'simulated'):
            with parallel.kernels(self.a):
                self.assertIsNot(old[0], diagnostics.replay)
                raise RuntimeError('simulated')
        self.assertEqual(old, (diagnostics.replay, diagnostics.distributions, diagnostics.local_point, diagnostics.publish))


class Tokenizer:
    eos_token_id = 3

    def decode(self, tokens, **kwargs):
        return '<answer>1+2+3+4</answer>' if len(tokens)%2 else '<answer>1+2+3-4</answer>'


class FusedDiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        torch.manual_seed(110)
        model_config = Qwen3Config(vocab_size=19, hidden_size=32, intermediate_size=48,
                                   num_hidden_layers=2, num_attention_heads=4, head_dim=8,
                                   num_key_value_heads=2, attn_implementation='eager')
        self.learner = Qwen3ForCausalLM(model_config).to(torch.bfloat16).eval()
        self.sampler = copy.deepcopy(self.learner).requires_grad_(False)
        self.tokenizer, self.valid = Tokenizer(), set(range(19))
        self.config = dict(seed=2026121104, model='Qwen3-0.6B', width=2)
        self.test = [dict(semantic_id=str(i), numbers=[1, 2, 3, 4], target=10, interface='tags') for i in range(2)]
        self.prompts = [[1, 5, 3], [2, 3]]
        self.enterContext(patch.object(diagnostics, 'ordered_rows', return_value=([1], 1)))
        self.enterContext(patch.object(fused_rollout, 'FusedDecoder', side_effect=lambda model: FusedDecoder(
            model, capture=lambda fn, inputs: fn)))

    def args(self, purpose):
        i = int(purpose == 'diagnostic')
        model = self.sampler if i else self.learner
        return model, self.tokenizer, self.valid, self.test[i], self.prompts[i], 2, self.config['seed'], purpose

    @contextmanager
    def condition(self):
        with parallel.prefetch(self.sampler, self.tokenizer, self.valid, self.config, self.test, self.prompts):
            output = diagnostics.rollout(*self.args('diagnostic'))
            yield output

    def compare(self, purpose, result):
        expected = training.rollout(*self.args(purpose), sample_group=eager)
        self.assertEqual(result[0], expected[0])
        for actual_pair, expected_pair in zip(result[1], expected[1], strict=True):
            self.assertEqual(actual_pair[2], expected_pair[2])
            self.assertTrue(torch.equal(actual_pair[0], expected_pair[0]))
            self.assertTrue(torch.equal(actual_pair[1].view(torch.int32), expected_pair[1].view(torch.int32)))
            self.assertFalse(actual_pair[1].requires_grad)

    def test_paired_distribution_entry_matches_full_parameter_diagnostics(self):
        from block_replay import block_replay
        from policy import incremental, probabilities

        def replay(*args, **kwargs):
            # Exercise the real differentiable prefix and the original FP32 sums
            # on a CPU model whose projection sizes differ from the NPU models.
            return block_replay(*args, block=1, vectorized=False, **kwargs)

        self.enterContext(patch.object(graph_sampling, 'Decoder', new=lambda model: Decoder(
            model, capture=lambda fn, inputs: fn)))
        prefix = torch.tensor([self.prompts[0]]*2)
        ids = torch.arange(18).reshape(9, 2, 1)
        q = []
        history = None
        with torch.no_grad():
            for t in range(len(ids)):
                z, history = incremental(self.sampler, prefix if t == 0 else ids[t-1], history)
                q.append(probabilities(z))
        lengths = [9, 5]
        part = ids, torch.stack(q), lengths
        trace = dict(prompt=self.prompts[0], rewards=[1, 0])
        selected = [diagnostics.positions(length, seed=5+lane) for lane, length in enumerate(lengths)]

        def measure():
            totals = [torch.zeros_like(p, dtype=torch.float32) for p in self.learner.parameters()]
            sums = [torch.zeros_like(p) for p in totals]
            records, arrays = diagnostics.measure_part(self.learner, self.sampler, trace, part, 0,
                                                        selected, totals, sums, True)
            return records, {k: v.tobytes() for k, v in arrays.items()}, totals + sums

        with patch.object(diagnostics, 'replay', replay):
            expected = measure()
        with patch('accelerated_learner.replay', replay), parallel.kernels():
            actual = measure()
        self.assertEqual(actual[:2], expected[:2])
        self.assertEqual(len(actual[1]), 32)
        for observed, original in zip(actual[2], expected[2], strict=True):
            self.assertTrue(torch.equal(observed.view(torch.int32), original.view(torch.int32)))
        self.assertTrue(all(p.grad is None for p in self.learner.parameters()))

    def test_both_purposes_explicitly_select_fusion_and_keep_all_probability_bytes(self):
        original = training.rollout
        bindings = training.generate_behavior, training.generate
        with patch.object(training, 'rollout', wraps=original) as draws:
            with self.condition() as sample:
                evaluation = diagnostics.rollout(*self.args('evaluation'))
                self.assertEqual((training.generate_behavior, training.generate), bindings)
            self.assertEqual([call.args[-1] for call in draws.call_args_list], ['diagnostic', 'evaluation'])
            self.assertTrue(all(call.kwargs['sample_group'] is fused_rollout.generate for call in draws.call_args_list))
        self.compare('diagnostic', sample)
        self.compare('evaluation', evaluation)
        self.assertTrue(all(p.grad is None and p.requires_grad for p in self.learner.parameters()))

    def test_reuse_then_refresh_after_real_checkpoint_copy_and_parameter_replacement(self):
        session = fused_rollout._bind(self.learner, 2)
        with self.condition():
            before = diagnostics.rollout(*self.args('evaluation'))
            first = session.decoder
            repeated = diagnostics.rollout(*self.args('evaluation'))
            self.assertIs(first, session.decoder)
            self.assertEqual(before[0], repeated[0])
        previous_pointer = self.learner.lm_head.weight.data_ptr()
        with TemporaryDirectory() as tmp:
            checkpoint = Path(tmp)/'A.pt'
            learner = TrialLearner(self.learner)
            with torch.no_grad():
                learner.master['lm_head.weight'].mul_(1.5)
            pin = learner.save(checkpoint, {'step': 16})
            learner.restore(checkpoint, pin, {'step': 16})
        self.assertEqual(previous_pointer, self.learner.lm_head.weight.data_ptr())
        with self.condition():
            changed = diagnostics.rollout(*self.args('evaluation'))
        self.assertIsNot(first, session.decoder)
        self.assertNotEqual(before[0]['q_sha256'], changed[0]['q_sha256'])
        self.compare('evaluation', changed)
        second = session.decoder
        self.learner.lm_head.weight = torch.nn.Parameter(self.learner.lm_head.weight.detach().clone())
        self.assertNotEqual(previous_pointer, self.learner.lm_head.weight.data_ptr())
        with self.condition():
            restored = diagnostics.rollout(*self.args('evaluation'))
        self.assertIsNot(second, session.decoder)
        self.assertEqual(changed[0], restored[0])
        self.compare('evaluation', restored)

    def test_weight_mutation_mid_condition_rejected_before_next_group(self):
        with self.condition():
            diagnostics.rollout(*self.args('evaluation'))
            with torch.no_grad():
                self.learner.lm_head.weight.mul_(1.1)
            with self.assertRaisesRegex(RuntimeError, 'weights changed'):
                diagnostics.rollout(*self.args('evaluation'))

    def test_invalid_masked_probability_row_rejected(self):
        trace, parts = parallel.fused_group(*self.args('evaluation'))
        pair = next(part for part in parts if part[2][0] != part[2][1])
        lane = int(pair[2][1] < pair[2][0])
        pair[1][pair[2][lane], lane, 0] = float('nan')
        with patch.object(training, 'rollout', return_value=(trace, parts)):
            with self.assertRaisesRegex(ValueError, 'masked'):
                parallel.fused_group(*self.args('evaluation'))


if __name__ == '__main__':
    unittest.main()
