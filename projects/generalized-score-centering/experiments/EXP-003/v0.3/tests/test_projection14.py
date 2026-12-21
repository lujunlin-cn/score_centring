"""Check the real 14B layout on meta and two generations of weights on CPU."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

CODE = Path(__file__).resolve().parents[1] / 'code'
with patch.object(sys, 'path', [str(CODE), *sys.path]):
    import layer14
    from model_layout import QWEN14_STAGES, stage_parameter_map
    import state14


def network(depth, *, small=True):
    cfg = Qwen3Config(num_hidden_layers=depth, hidden_size=16 if small else 5120,
                      intermediate_size=24 if small else 17408, num_attention_heads=2 if small else 40,
                      num_key_value_heads=1 if small else 8, head_dim=8 if small else 128,
                      vocab_size=32 if small else 151936, tie_word_embeddings=False)
    with torch.device('meta'):
        return Qwen3ForCausalLM(cfg)


class StageProjectionTest(unittest.TestCase):
    def test_four_stage_layout_matches_full_qwen3_checkpoint(self):
        layouts = []
        for stage, (begin, end) in enumerate(QWEN14_STAGES):
            net = network(end - begin, small=False)
            names = stage_parameter_map(net, stage)
            layouts.append([(key, tuple(net.get_parameter(local).shape)) for local, key in names.items()])
        self.assertEqual([len(part) for part in layouts], [100, 121, 121, 101])
        self.assertEqual(len({key for part in layouts for key, _ in part}), 443)
        state14._validate_layout(layouts)
        self.assertEqual(state14._expected_layout()['parameters'], 14_768_307_200)

    def test_safetensors_then_updated_global_masters_across_all_four_stages(self):
        # A full, narrow Qwen3 supplies the reference order, independent of the
        # truncated modules. Unique values disambiguate same-shaped layers.
        shapes = {key: p.shape for key, p in network(40).named_parameters()}
        initial = {key: torch.full(shape, (128 + i % 128) / 2**(10 + i // 128), dtype=torch.bfloat16)
                   for i, (key, shape) in enumerate(shapes.items())}
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        save_file(initial, folder / 'weights.safetensors')
        index = {'weight_map': dict.fromkeys(initial, 'weights.safetensors')}
        (folder / 'model.safetensors.index.json').write_text(json.dumps(index), encoding='utf-8')
        self.enterContext(patch.object(layer14, 'PATH', folder))
        runtime = SimpleNamespace(read=lambda path: json.loads(path.read_bytes()))
        self.enterContext(patch.dict(sys.modules, {'runtime11': runtime}))
        cursor = 0
        for stage, (begin, end) in enumerate(QWEN14_STAGES):
            net = network(end - begin)
            names = stage_parameter_map(net, stage)
            keys = list(shapes)[cursor:cursor + len(names)]
            self.assertEqual(list(names.values()), keys)
            layer14._load_stage_parameters(net, names, 'cpu', None)
            master = {key: torch.nn.Parameter(net.get_parameter(local).detach().float())
                      for local, key in zip(names, keys, strict=True)}
            for key, value in master.items():
                self.assertTrue(torch.equal(value, initial[key].float()))
                value.grad = torch.ones_like(value)
            torch.optim.SGD(master.values(), lr=0.01, foreach=False).step()
            fresh = network(end - begin)
            layer14._load_stage_parameters(fresh, names, 'cpu', master)
            for local, key in zip(names, keys, strict=True):
                expected = initial[key].float() - 0.01
                self.assertTrue(torch.equal(master[key], expected))
                self.assertEqual(fresh.get_parameter(local).dtype, torch.bfloat16)
                self.assertTrue(torch.equal(fresh.get_parameter(local), expected.bfloat16()))
            cursor += len(names)
        self.assertEqual(cursor, len(shapes))

    def test_rejects_local_names_wrong_shard_reordering_and_precision(self):
        net = network(11)
        names = stage_parameter_map(net, 1)
        master = {key: torch.zeros(net.get_parameter(local).shape) for local, key in names.items()}
        for bad in (dict(zip(names, master.values(), strict=True)),
                    dict(zip(stage_parameter_map(net, 2).values(), master.values(), strict=True)),
                    dict(reversed(list(master.items()))),
                    {key: value.bfloat16() for key, value in master.items()},
                    {**master, next(reversed(master)): torch.zeros(1)}):
            with self.assertRaises(ValueError):
                layer14._load_stage_parameters(net, names, 'cpu', bad)
            self.assertTrue(all(p.is_meta for p in net.parameters()))


if __name__ == '__main__':
    unittest.main()
