"""CPU checks for the vectorized, tiled teacher-forcing replay."""
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from block_replay import block_replay, loss_terms, teacher_logits, tiles
from objective import backward_fp32, objective, time_intervals
from probe_block_grad import distances, isolated_update


class TinyPolicy(torch.nn.Module):
    """Every prediction uses all earlier cached values and the current input."""
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(11, 7)
        self.head = torch.nn.Linear(7, 11, bias=False)
        self.config = SimpleNamespace(num_hidden_layers=1)
        self.eval()

    def forward(self, *, input_ids, use_cache, logits_to_keep=None, past_key_values=None):
        if not use_cache:
            raise ValueError('cache required')
        hidden = self.embed(input_ids).unsqueeze(1)
        key = hidden if past_key_values is None else torch.cat((past_key_values[0][0], hidden), dim=-2)
        value = key * 2
        length = logits_to_keep or input_ids.shape[1]
        context = (key + value).cumsum(dim=-2)[:, 0, -length:] / 8
        return SimpleNamespace(logits=self.head(context), past_key_values=((key, value),))


class BlockReplayTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = TinyPolicy()
        self.prompt = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long)
        self.tokens = torch.randint(0, 11, (27, 2, 1))
        self.q = torch.randn(27, 2, 11).softmax(-1).requires_grad_()
        self.factors = torch.tensor([[1., -1.]] * 27)
        self.factors[13:, 1] = 0

    def test_tiles_cover_every_decoding_position(self):
        for length in (1, 3, 8, 17, 128, 767, 1024):
            for block in (1, 32, 128, 1024):
                for align in (False, True):
                    spans = list(tiles(length, block, align))
                    covered = [index for start, stop in spans for index in range(start, stop)]
                    self.assertEqual(covered, list(range(1, length)))
                    for start, stop in spans:
                        self.assertLessEqual(stop - start, block)
                        if align:
                            self.assertTrue(any(a <= start < stop <= b for a, b in time_intervals(length)))

    def test_vectorized_loss_matches_scalar_loss(self):
        chunks = teacher_logits(self.model, self.prompt, self.tokens, 4, align=False)
        for arm in ('A', 'B'):
            vector = loss_terms(chunks, self.tokens, self.q, self.factors, arm, vectorized=True)
            scalar = loss_terms(chunks, self.tokens, self.q, self.factors, arm, vectorized=False)
            self.assertEqual(len(vector), len(scalar))
            torch.testing.assert_close(torch.stack(vector), torch.stack(scalar), rtol=0, atol=0)

    def test_block_sizes_match_independent_full_prefix_gradients(self):
        for arm in ('A', 'B'):
            reference = []
            for t in range(len(self.tokens)):
                inputs = torch.cat((self.prompt, self.tokens[:t, :, 0].T), dim=1)
                logits = self.model(input_ids=inputs, use_cache=True, logits_to_keep=1).logits[:, 0]
                score = objective(logits, self.tokens[t], self.q[t], arm)
                reference.append(-(score * self.factors[t]).sum())
            full = {}
            backward_fp32(self.model, reference, full)
            for block, align in ((1, False), (2, True), (32, False), (128, True)):
                terms = block_replay(self.model, self.prompt, self.tokens, self.q, self.factors,
                                     arm, block=block, align=align)
                grads = {}
                backward_fp32(self.model, terms, grads)
                self.assertEqual(set(full), set(grads))
                for name, expected in full.items():
                    self.assertEqual(grads[name].dtype, torch.float32)
                    torch.testing.assert_close(expected, grads[name], rtol=1e-5, atol=2e-6)
                self.assertIsNone(self.q.grad)

    def test_trace_uses_causal_history_and_rejects_bad_q(self):
        trace = block_replay(self.model, self.prompt, self.tokens, self.q, None, 'B', block=4, trace=True)
        self.assertEqual(len(trace), len(self.tokens))
        self.assertEqual(trace[0][1].shape, (2, 11))
        grad, = torch.autograd.grad(trace[-1][0][0], self.model.embed.weight)
        self.assertGreater(grad[1].norm().item(), 0)
        with self.assertRaises(ValueError):
            block_replay(self.model, self.prompt, self.tokens, self.q[:, :, :10], self.factors,
                         'B', block=2)
        with self.assertRaises(ValueError):
            block_replay(self.model, self.prompt, self.tokens, None, self.factors, 'B', block=2)

    def test_gradient_distances_and_sgd_recovery(self):
        model = self.model.bfloat16()
        baseline = {k: torch.ones_like(v, dtype=torch.float32) for k, v in model.named_parameters()}
        candidate = {k: v.clone() for k, v in baseline.items()}
        candidate['head.weight'][0, 0] += 0.25
        summary, _ = distances(baseline, candidate)
        self.assertEqual(summary['bit_changes'], 1)
        self.assertEqual(summary['delta_l2'], 0.25)
        with tempfile.TemporaryDirectory() as output:
            report = isolated_update(model, baseline, candidate, Path(output), {'test': 'smoke'}, True)
            self.assertIn('reloaded_sha256', report)
            self.assertGreater(report['relative_update_error'], 0)
            self.assertEqual(report['reference']['valid_tokens'], 2048)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
