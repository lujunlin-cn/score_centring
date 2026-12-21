import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import sys

CODE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))
import inputs14


class FakeTokenizer:
    eos_token_id = inputs14.EOS_TOKEN_ID
    chat_template = "fixture-template"

    def get_vocab(self):
        return {str(index): index for index in range(inputs14.VOCAB_SIZE)}

    def convert_tokens_to_ids(self, token):
        return inputs14.EOS_TOKEN_ID

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        assert kwargs["add_generation_prompt"] is True
        return [11, 12, 13]


def make_fixture(root: Path, count: int = 256):
    model = root / "model"
    model.mkdir()
    files = {}
    names = [
        "config.json", "generation_config.json", "merges.txt",
        "model.safetensors.index.json", "tokenizer.json",
        "tokenizer_config.json", "vocab.json",
        *[f"model-{i:05d}-of-00008.safetensors" for i in range(1, 9)],
    ]
    for index, name in enumerate(names):
        if name == "config.json":
            payload = json.dumps({"model_type": "qwen3", "vocab_size": inputs14.VOCAB_SIZE}).encode()
        else:
            payload = f"EXP003 fixture {index} {name}\n".encode()
        path = model / name
        path.write_bytes(payload)
        files[name] = {"size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    (root / "pins.json").write_text(json.dumps({
        "revision": inputs14.MODEL_REVISION, "files": files,
    }), encoding="utf-8")

    rows = []
    for index in range(count):
        numbers = [1, 2, 3, 4]
        target = 10 + index
        sid = inputs14.digest([sorted(numbers), target])
        rows.append({
            "semantic_id": sid, "numbers": numbers, "target": target,
            "interface": "tags", "proof": "1 + 2 + 3 + 4",
        })
    train = root / "train.jsonl"
    train.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    ids = [row["semantic_id"] for row in rows]
    seeds = {}
    for seed in inputs14.SEEDS:
        selected = sorted(ids, key=lambda sid: inputs14.digest(["v1.0", seed, "schedule", sid]))[:256]
        seeds[str(seed)] = {"count": 256, "ids": selected,
                            "ids_sha256": inputs14.digest(selected)}
    (root / "table.json").write_text(json.dumps({
        "schema": 1, "source": "author_train",
        "rule": "sort SHA256([v1.0, seed, schedule, semantic_id]) and take first 256",
        "seeds": seeds,
    }), encoding="utf-8")
    return model, root / "pins.json", train, root / "table.json"


class Inputs14Test(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.model, self.pin, self.train, self.table = make_fixture(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def configured(self):
        table = json.loads(self.table.read_text(encoding="utf-8"))
        pins = {}
        for seed in inputs14.SEEDS:
            ids = table["seeds"][str(seed)]["ids"]
            pins[seed] = (
                inputs14.digest([[11, 12, 13] for _ in ids]),
                inputs14.digest([inputs14.train_keys(seed, sid) for sid in ids]),
            )
        return patch.multiple(
            inputs14, MODEL_PATH=self.model, PIN_PATH=self.pin,
            TABLE_PATH=self.table, TRAIN_PATH=self.train,
            PIN_SHA256=hashlib.sha256(self.pin.read_bytes()).hexdigest(),
            TABLE_SHA256=hashlib.sha256(self.table.read_bytes()).hexdigest(),
            TRAIN_SHA256=hashlib.sha256(self.train.read_bytes()).hexdigest(),
            TEMPLATE_SHA256=hashlib.sha256(FakeTokenizer.chat_template.encode()).hexdigest(),
            SCHEDULE_PINS=pins,
        )

    def test_prepare_reconstructs_all_three_schedules_and_binding(self):
        with self.configured():
            tokenizer, schedule, binding = inputs14.prepare(inputs14.SEEDS[0], FakeTokenizer())
        self.assertIsInstance(tokenizer, FakeTokenizer)
        self.assertEqual(len(schedule), 256)
        self.assertEqual(schedule[0][1], [11, 12, 13])
        self.assertTrue(all(len(question["semantic_id"]) == 64 for question, _ in schedule))
        for key in ("model_sha256", "tokenizer_sha256", "data_sha256", "schedule_sha256"):
            self.assertRegex(binding[key], r"^[0-9a-f]{64}$")
        self.assertEqual(binding["seed"], inputs14.SEEDS[0])

    def test_prompt_is_exact_author_d_prompt(self):
        question = {"numbers": [68, 76, 74, 42], "target": 108}
        messages = inputs14.prompt_messages(question)
        self.assertEqual(messages[0]["content"], inputs14.SYSTEM)
        self.assertEqual(
            messages[1]["content"],
            "Using the numbers [68, 76, 74, 42], create an equation that equals 108. "
            "You can use basic arithmetic operations (+, -, *, /) and each number can "
            "only be used once. Show your work in <think> </think> tags. And return the "
            "final answer in <answer> </answer> tags, for example <answer> (1 + 2) / 3 </answer>.",
        )

    def test_changed_table_rule_is_rejected(self):
        table = json.loads(self.table.read_text(encoding="utf-8"))
        table["rule"] = "changed"
        self.table.write_text(json.dumps(table), encoding="utf-8")
        with self.configured(), self.assertRaisesRegex(ValueError, "rule changed"):
            inputs14.prepare(inputs14.SEEDS[0], FakeTokenizer())

    def test_duplicate_train_semantic_id_is_rejected(self):
        with self.train.open("a", encoding="utf-8") as stream:
            stream.write(self.train.read_text(encoding="utf-8").splitlines()[0] + "\n")
        with self.configured(), self.assertRaisesRegex(ValueError, "Duplicate"):
            inputs14.prepare(inputs14.SEEDS[0], FakeTokenizer())

    def test_model_file_size_or_hash_mismatch_is_rejected(self):
        path = self.model / "config.json"
        path.write_bytes(path.read_bytes() + b"tampered")
        with self.configured(), self.assertRaisesRegex(ValueError, "size changed|hash changed"):
            inputs14.prepare(inputs14.SEEDS[0], FakeTokenizer())


if __name__ == "__main__":
    unittest.main()
