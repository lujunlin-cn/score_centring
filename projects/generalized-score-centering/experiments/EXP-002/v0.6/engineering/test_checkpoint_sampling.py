"""Check the exact sampling probe and fault paths with a tiny local Qwen3 model."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fused_rollout
from fused_behavior import FusedDecoder
import probe_checkpoint_sampling as probe
from recovery_gate import TrialLearner


class Tokenizer:
    eos_token_id = 3

    def decode(self, tokens, **options):
        return '<answer>1+2+3+4</answer>' if len(tokens)%2 else '<answer>1+2+3-4</answer>'


class CheckpointSamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_both_weight_states_match_all_q_eos_rng_and_graph_refresh(self):
        torch.manual_seed(110)
        config = Qwen3Config(vocab_size=19, hidden_size=32, intermediate_size=48,
                             num_hidden_layers=2, num_attention_heads=4, head_dim=8,
                             num_key_value_heads=2, attn_implementation='eager')
        model = Qwen3ForCausalLM(config).to(torch.bfloat16).eval()
        row = dict(semantic_id='engineering', numbers=[1, 2, 3, 4], target=10, interface='tags')
        args = model, Tokenizer(), set(range(19)), row, [1, 5, 3], 2, probe.SEEDS[0], 'evaluation'
        clocks = dict(synchronize=lambda: None, reset_peak=lambda: None, get_peak=lambda: 0)
        with (
            patch.object(fused_rollout, 'FusedDecoder', side_effect=lambda m: FusedDecoder(
                m, capture=lambda fn, inputs: fn)),
            TemporaryDirectory() as temporary,
        ):
            root = Path(temporary)
            original = torch.multinomial
            first, decoder = probe.paired(root, 'initial', args, previous=None, **clocks)
            self.assertIs(torch.multinomial, original)
            self.assertEqual(len(set(first['seeds'])), 4)
            self.assertEqual(probe.read(root/'initial_comparison.json'), first)
            before = fused_rollout._Session.parameters(model)
            learner = TrialLearner(model)
            with torch.no_grad():
                learner.master['lm_head.weight'].mul_(1.5)
            metadata = dict(arm='A', step=1)
            pin = learner.save(root/'A.pt', metadata)
            learner.restore(root/'A.pt', pin, metadata)
            changed = probe.signature_change(before, fused_rollout._Session.parameters(model))
            self.assertTrue(changed['pointers_preserved'])
            self.assertGreater(changed['version_changes'], 0)
            second, next_decoder = probe.paired(root, 'restored', args, previous=decoder, **clocks)
            self.assertIsNot(decoder, next_decoder)
            self.assertEqual(first['seeds'], second['seeds'])
            self.assertNotEqual(first['q_sha256'], second['q_sha256'])
            self.assertTrue(first['graph_reused'] and second['graph_reused'])
            self.assertEqual(probe.read(root/'restored_comparison.json'), second)

    def test_reject_shared_seed_or_implicit_generator_and_restore_draw(self):
        original = torch.multinomial
        q = torch.full((2, 4), .25)
        with self.assertRaisesRegex(RuntimeError, 'share a sampling seed'):
            with probe.count_draws() as counts:
                for _ in range(2):
                    torch.multinomial(q, 1, generator=torch.Generator().manual_seed(17))
        self.assertEqual(counts, {17: 1})
        self.assertIs(torch.multinomial, original)
        with self.assertRaisesRegex(ValueError, 'explicit generator'):
            with probe.count_draws():
                torch.multinomial(q, 1)
        self.assertIs(torch.multinomial, original)

    def test_bad_tail_eos_stop_or_probability_detected(self):
        ids = torch.tensor([[[3], [1]], [[2], [3]]])
        q = torch.full((2, 2, 4), .25)
        seeds = list(range(4))
        outcomes = [dict(tokens=[3], truncated=False, q_sha256=probe.q_hash(q[:1, 0])),
                    dict(tokens=[1, 3], truncated=False, q_sha256=probe.q_hash(q[:, 1]))]*4
        trace = dict(seeds=seeds, outcomes=outcomes)
        parts = [(ids, q, [1, 2])]*4
        draws = dict.fromkeys(seeds, 16)
        probe.inspect_group(trace, parts, draws, seeds, 3, 4)
        with self.assertRaisesRegex(ValueError, 'EOS block'):
            probe.inspect_group(trace, parts, {**draws, 2: 32}, seeds, 3, 4)
        wrong = q.clone()
        wrong[1, 0, 0] = torch.nextafter(wrong[1, 0, 0], torch.tensor(1.))
        with self.assertRaisesRegex(RuntimeError, 'FP32 q bytes'):
            probe.compare(parts, [(ids, wrong, [1, 2])]*4)
        ids[0, 0] = 1
        with self.assertRaisesRegex(ValueError, 'first EOS'):
            probe.inspect_group(trace, parts, draws, seeds, 3, 4)
        ids[0, 0] = 3
        q[1, 0, 0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'probability row'):
            probe.inspect_group(trace, parts, draws, seeds, 3, 4)

    def test_reject_changed_storage_or_unchanged_parameter_version(self):
        sig = (('cpu', torch.bfloat16, 17, 0),)
        with self.assertRaisesRegex(RuntimeError, 'storage'):
            probe.signature_change(sig, (('cpu', torch.bfloat16, 23, 1),))
        with self.assertRaisesRegex(RuntimeError, 'version'):
            probe.signature_change(sig, sig)


if __name__ == '__main__':
    unittest.main()
