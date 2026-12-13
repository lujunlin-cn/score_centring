"""Exercise the saved-tensor layout and repeatable VJPs on small CPU tensors."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from kv_replay import PrefixStorage


class PrefixTests(unittest.TestCase):
    def setUp(self):
        self.config = SimpleNamespace(num_attention_heads=2, head_dim=4, num_hidden_layers=1)
        self.prompt = torch.zeros(2, 5, dtype=torch.int64)

    def test_multiple_lengths_and_backward_calls(self):
        for length in (1, 2, 8, 12):
            storage = PrefixStorage(self.config, self.prompt, length)
            x = torch.arange(2*2*(length+5)*4, dtype=torch.float32).reshape(2,2,length+5,4)
            x = (x/100).bfloat16().requires_grad_()
            handles = []
            for n in range(6, 5+length):
                current = x[:, :, :n].contiguous()
                for v in (current.transpose(-1,-2), current * 2):
                    handles.append((storage.pack(v), v))
            storage.verify()
            for handle, original in reversed(handles + handles):
                actual = storage.unpack(handle)
                self.assertEqual(actual.stride(), original.stride())
                self.assertTrue(torch.equal(actual, original))
            self.assertTrue(torch.equal(storage.unpack(storage.pack(self.prompt)), self.prompt))

    def test_mismatched_prefix_or_missing_value(self):
        for corrupt in ('slot','value','negative_zero'):
            storage = PrefixStorage(self.config, self.prompt, 3)
            for n in (6,7):
                x = torch.zeros(2,2,n,4,dtype=torch.bfloat16)
                if n == 7:
                    x[1,1,0,0] = -0.0 if corrupt == 'negative_zero' else 1.
                storage.pack(x.transpose(-1,-2))
                if n == 7 and corrupt == 'slot':
                    continue
                storage.pack(x)
            with self.assertRaises(ValueError):
                storage.verify()

    def test_shared_graph(self):
        def compute(packed):
            class Attention(torch.autograd.Function):
                @staticmethod
                def forward(ctx, transitions):
                    total = 0.
                    history = []
                    for t in range(6,10):
                        key = transitions[:,:,:t].contiguous()
                        value = key * 2
                        total += (key * value).sum()
                        history.extend((key.transpose(-1,-2), value))
                    ctx.save_for_backward(*history)
                    return total

                @staticmethod
                def backward(ctx, grad):
                    saved = ctx.saved_tensors
                    result = torch.zeros_like(saved[-1])
                    for key, value in zip(saved[::2],saved[1::2],strict=True):
                        result[:,:,:value.shape[2]] += (key.transpose(-1,-2)*2 + value)*grad
                    return result

            data = torch.arange(144, dtype=torch.bfloat16).reshape(2,2,9,4).requires_grad_()
            storage = PrefixStorage(self.config, self.prompt, 5)
            if packed:
                with torch.autograd.graph.saved_tensors_hooks(storage.pack, storage.unpack):
                    loss = Attention.apply(data)
                storage.verify()
            else:
                loss = Attention.apply(data)
            return [torch.autograd.grad(loss*scale, data, retain_graph=True)[0] for scale in (1.,-2.,3.)]

        for ref, actual in zip(compute(False),compute(True),strict=True):
            self.assertTrue(torch.equal(ref, actual))


if __name__ == '__main__':
    unittest.main()
