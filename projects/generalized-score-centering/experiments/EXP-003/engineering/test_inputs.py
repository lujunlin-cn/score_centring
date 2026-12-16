"""Offline preflight against genuine, tiny BF16 safetensors containers."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import torch

import prepare
from checkpoints import file_hash, read


class InputChecks(unittest.TestCase):
    def test_four_pipeline_stages(self):
        from model_layout import inspect_layout
        layout = inspect_layout('14B', 4)
        shards = layout['shards']
        self.assertEqual([part['tensors'] for part in shards], [100, 121, 121, 101])
        self.assertEqual([part['fp32_bytes'] // 4 for part in shards],
                         [3750719744, 3633431296, 3633431296, 3750724864])
        self.assertEqual([part['first'] for part in shards[1:]],
                         [f'model.layers.{i}.self_attn.q_proj.weight' for i in (9, 20, 31)])
        self.assertEqual(shards[-1]['last'], 'lm_head.weight')

    def test_meta_layout(self):
        from model_layout import inspect_layout
        for model, ranks, tensors in [('1.7B', 1, 310), ('14B', 6, 443), ('14B', 8, 443)]:
            report = inspect_layout(model, ranks)
            parts = report['shards']
            self.assertEqual(parts[0]['start'], 0)
            self.assertEqual(parts[-1]['stop'], prepare.PARAMETERS[model])
            self.assertEqual(len(parts), ranks)
            self.assertEqual(sum(p['tensors'] for p in parts), tensors)
            self.assertEqual(sum(p['fp32_bytes'] for p in parts), 4 * prepare.PARAMETERS[model])
            for a, b in zip(parts, parts[1:]):
                self.assertEqual(a['stop'], b['start'])

    def test_pins_and_remeasured_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            weights = folder / 'model.safetensors'
            save_file({'t': torch.ones(2, 3, dtype=torch.bfloat16)}, weights)
            for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json'):
                (folder / name).write_text('{}')
            index = dict(metadata=dict(total_size=12), weight_map={'t': weights.name})
            (folder / 'model.safetensors.index.json').write_text(json.dumps(index))
            fixture = {f.name: file_hash(f) for f in folder.iterdir()}

            def pins(path):
                if path.name == 'model_pins.json':
                    return [dict(path='/models/Qwen3-1.7B', hashes=fixture)]
                if path.name == 'qwen3_14b_source.json':
                    return {k: dict(sha256=v) for k, v in fixture.items()}
                return read(path)

            with patch('prepare.read', pins), patch.dict(prepare.PARAMETERS, {'1.7B': 6, '14B': 6}):
                for profile in prepare.PARAMETERS:
                    result = prepare.preflight(profile, folder)
                    self.assertEqual(result['sha256'], fixture)
                    self.assertEqual(result['parameters'], 6)
                trusted = folder / 'inventory.json'
                trusted.write_text(json.dumps(prepare.preflight('14B', folder)))
                prepare.preflight('14B', folder, trusted)
                (folder / 'tokenizer.json').write_text('{"changed":true}')
                with self.assertRaisesRegex(ValueError, 'Changed model or tokenizer'):
                    prepare.preflight('14B', folder, trusted)
                with self.assertRaisesRegex(ValueError, 'pinned sources'):
                    prepare.preflight('1.7B', folder)
                save_file({'t': torch.zeros(2, 3)}, weights)
                with self.assertRaisesRegex(ValueError, 'dtype'):
                    prepare.preflight('14B', folder)
