from contextlib import ExitStack, redirect_stdout
import importlib.util
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import diag17


class AdapterTests(unittest.TestCase):
    def test_rejects_unknown_score_method(self):
        with self.assertRaises(ValueError):
            diag17.accumulate_method(None, [], [], {"rewards": [0] * 8}, [], "tail-substitute", {})

    def test_method_labels(self):
        self.assertEqual(diag17.METHODS[0], "L0")
        self.assertEqual(len(diag17.RANDOM_METHODS), 4)
        self.assertEqual(diag17.PARAMETERS, 1720574976)


@unittest.skipUnless(importlib.util.find_spec("torch"), "CPU gradient checks require PyTorch")
class GroupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        root = Path(__file__).resolve().parents[2]
        cls.addClassCleanup(sys.path.__setitem__, slice(None), sys.path[:])
        sys.path[:0] = [str(root / folder) for folder in (
            "v1.4/verification", "v1.4/code", "v1.2/code", "v1.1/code",
            "v0.6/code", "v0.6/engineering")]
        import test_measure14 as fixture
        cls.fixture = fixture
        cls.real_logits = staticmethod(diag17._logits)
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.trace, cls.parts = fixture.fixture()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(112)
            cls.model = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False),
                                            torch.nn.Linear(2, fixture.VOCAB, bias=False)).eval()
        cls.pairs, cls.lengths = diag17.encode_parts(cls.parts, cls.trace, fixture.KEY)

    def setUp(self):
        import wires14

        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(patch.object(diag17, "PARAMETERS", sum(
            p.numel() for p in self.model.parameters())))
        self.forward = stack.enter_context(patch.object(
            diag17, "_logits", side_effect=self.fixture.chunks))
        self.author = stack.enter_context(patch.object(
            wires14, "author_scores", side_effect=self.fixture.author))

    def test_qwen3_replay_preserves_live_causal_roots(self):
        import accelerated_learner
        import measure12
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM

        # Keep the production 1.7B branch selector but only one tiny CPU layer.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(18)
            config = Qwen3Config(vocab_size=64, hidden_size=2048, intermediate_size=64,
                                 num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                                 head_dim=16, attn_implementation="eager")
            learner = Qwen3ForCausalLM(config).eval().bfloat16()
            prefix = torch.tensor([[1, 2], [1, 2]])
            tokens = torch.randint(0, 64, (17, 2, 1))
            chunks = self.real_logits(learner, prefix, tokens)
            replay = accelerated_learner.replay(learner, prefix, tokens, None, None, "A", trace=True)
            torch.testing.assert_close(torch.cat([z for _, z in chunks]),
                                       torch.stack([z for _, z in replay]), atol=0, rtol=0)
            params = tuple(learner.parameters())
            intervals = measure12._ranges(chunks, len(tokens))
            self.assertEqual(len(intervals), 8)
            cotangent = torch.randn(len(tokens), 2, 64)
            actual = measure12._vjp(intervals, cotangent, params)
            expected = [torch.zeros_like(p, dtype=torch.float32) for p in params]
            for start, end, _ in intervals:
                z = torch.stack([row for _, row in replay[start:end]])
                gradients = torch.autograd.grad(z, params, cotangent[start:end], retain_graph=True)
                for total, value in zip(expected, gradients, strict=True):
                    total.add_(value)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_tiled_full_gram_matches_whole_graph(self):
        import measure14

        with TemporaryDirectory() as folder:
            measure14._save_messages(Path(folder), self.pairs, sum(self.lengths))
            expected = self.fixture.reference(self.model, self.trace, self.parts, Path(folder))
        with patch.object(diag17, "encode_parts", side_effect=AssertionError("encoded twice")):
            result = diag17.run_group(self.model, self.trace["prompt"], self.parts,
                                      self.trace, self.fixture.KEY, pairs=self.pairs)
        self.assertEqual(self.forward.call_count, 4)
        self.assertEqual(self.author.call_count, 4)
        self.assertGreater(result["gram_s"], 0)
        self.assertNotIn("gradients", result)
        self.assertEqual(result["labels"], list(diag17.METHODS))
        self.assertTrue(all(set(item["vjp_s"]) == set(diag17.METHODS)
                            for item in result["timing"]))
        self.assertTrue(all("logits_sha256" not in pair.audit for pair in self.pairs))
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        np.testing.assert_allclose(result["gram"], expected, atol=2e-6, rtol=1e-5)

    def test_named_gradients_and_differences_are_additive(self):
        import torch

        args = (self.model, self.trace["prompt"], self.parts, self.trace, self.pairs)
        reference, candidate, difference = {}, {}, {}
        diag17.accumulate_method(*args, "L0", reference)
        diag17.accumulate_method(*args, "C23.1", candidate)
        diag17.accumulate_difference(*args, "DC23.1", difference)
        diag17.accumulate_difference(*args, "C23.1", difference)
        self.assertEqual(set(reference), dict(self.model.named_parameters()).keys())
        for name in reference:
            torch.testing.assert_close(difference[name], 2 * (candidate[name] - reference[name]),
                                       atol=2e-6, rtol=1e-5)

    def test_time_major_decoding_includes_early_eos(self):
        from packet_codec import decode_packet

        label = "C23.0"
        decoded = diag17.decoded_candidate(self.parts, self.pairs, self.lengths, label)
        for (_, dense, lengths), pair in zip(decoded, self.pairs, strict=True):
            payload = pair.wire[label]
            for i, row in enumerate(pair.rows):
                ids, k, extra = decode_packet(payload[12*i:12*(i+1)], vocab=self.fixture.VOCAB,
                                              copies=23)
                expected = (np.asarray(k) + extra) / 144
                values = dense[row // 2, row % 2].numpy()
                np.testing.assert_allclose(values[list(ids)], expected, atol=1e-7)
            for lane, length in enumerate(lengths):
                self.assertEqual(dense[length:, lane].count_nonzero().item(), 0)

    def test_batched_host_sum_keeps_parameter_order(self):
        import torch

        values = torch.arange(25, dtype=torch.float32)
        chunks = values.split([2, 3, 15, 4, 1])
        with patch.object(diag17, "COPY_ELEMENTS", 6), patch.object(diag17, "PARAMETERS", 25):
            accumulated = diag17._host_add(None, chunks)
            torch.testing.assert_close(accumulated, values)
            self.assertIs(diag17._host_add(accumulated, chunks), accumulated)
            torch.testing.assert_close(accumulated, 2 * values)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                diag17._host_add(None, chunks[:-1])

    def test_constant_rewards_and_wrong_key(self):
        args = (self.model, self.trace["prompt"], self.parts)
        constant = dict(self.trace, rewards=[0] * 8)
        result = diag17.run_group(*args, constant, self.fixture.KEY, pairs=self.pairs)
        self.assertFalse(np.any(result["gram"]))
        self.assertFalse(result["smoke_coefficients"])
        self.author.assert_not_called()
        with self.assertRaisesRegex(ValueError, "Packet"):
            diag17.run_group(*args, self.trace, "0" * 64, pairs=self.pairs)


if __name__ == "__main__":
    unittest.main()
