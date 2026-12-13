import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import build_data
from build_data import MODELS, record, sha, validate_model
from verify_archive import restore_data


class PosttrainedInputs(unittest.TestCase):
    def test_input_snapshot(self):
        root = Path(__file__).resolve().parents[1]
        pins = json.loads((root / 'code/model_pins.json').read_text())
        with TemporaryDirectory() as temp:
            restore_data(root, Path(temp))
            data = Path(temp) / 'data'
            weights = json.loads((data / 'weights.json').read_text())
            self.assertEqual(tuple(weights), ('Qwen3-0.6B', 'Qwen3-1.7B'))
            for name, pin in zip(MODELS, pins, strict=True):
                self.assertEqual(weights[name]['path'], pin['path'])
                self.assertEqual(weights[name]['sha256'], pin['hashes'])
                meta = json.loads((data / f'{name}.json').read_text())
                self.assertEqual((meta['eos'], meta['im_end']), (151645, 151645))

    def test_shard_set_and_index(self):
        with TemporaryDirectory() as temp, patch.object(build_data, 'STORAGE', Path(temp)):
            model = Path(temp) / 'models' / MODELS[1]
            model.mkdir(parents=True)
            record(model / 'config.json', dict(model_type='qwen3', vocab_size=151936, eos_token_id=151645))
            index = model / 'model.safetensors.index.json'
            first, second = 'first.safetensors', 'second.safetensors'
            record(index, dict(weight_map={'a': first, 'b': second}))
            (model / first).write_bytes(b'a')
            pin = dict(path=str(model), hashes={p.name: sha(p) for p in model.iterdir()})
            with self.assertRaisesRegex(ValueError, 'Incomplete shard index'):
                validate_model(pin)
            (model / second).write_bytes(b'b')
            pin['hashes'][second] = sha(model / second)
            self.assertEqual(validate_model(pin)['sha256'], pin['hashes'])
            (model / second).write_bytes(b'c')
            with self.assertRaisesRegex(ValueError, 'Changed model input'):
                validate_model(pin)
