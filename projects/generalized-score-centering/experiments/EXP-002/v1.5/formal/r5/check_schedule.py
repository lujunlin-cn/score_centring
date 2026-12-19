"""Check the frozen R5 schedule with archived CPU inputs, or live offline tokenizer in a flat release."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import unittest
from unittest.mock import patch

import data17


HERE = Path(__file__).resolve().parent
EXP = HERE.parents[2]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def key(seed, domain, sid, offset):
    raw = json.dumps([*domain[:1], seed, domain[-1], sid, offset], separators=(",", ":")).encode()
    return int(sha(raw)[:16], 16) & ((1 << 63) - 1)


class ArchivedSchedule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(EXP / "v1.1/code"))
        cls.addClassCleanup(sys.path.pop, 0)
        cls.table = json.loads((EXP / "v1.4/engineering/arm17/question_table.json").read_bytes())
        pins = json.loads((EXP / "v0.6/code/input_pins.json").read_bytes())["manifests"]
        # Both tokenizer manifests have exactly the same pinned bytes. The CPU
        # archive contains only the smaller model's copy of those shared inputs.
        with tarfile.open(EXP / "v0.6/logs/formal_train_inputs_20261214.tar.gz") as archive:
            files = {name: archive.extractfile(name).read() for name in archive.getnames()}
        meta = files["Qwen3-0.6B.json"]
        if sha(meta) != pins["Qwen3-1.7B.json"] or sha(files["data_manifest.json"]) != pins["data_manifest.json"]:
            raise ValueError("Unpinned training manifests")
        cls.source = json.loads(files["data_manifest.json"])["splits"]["train"]
        encoded = json.loads(meta)["splits"]["train"]
        raw = files["train.jsonl"]
        tokens = files["Qwen3-0.6B_train.jsonl"]
        if sha(raw) != cls.source["sha256"] or sha(tokens) != encoded["sha256"]:
            raise ValueError("Unpinned training data or encoded prompts")
        cls.questions = [json.loads(line) for line in raw.splitlines()]
        cls.prompts = [json.loads(line) for line in tokens.splitlines()]

    def test_all_schedules_and_rng_keys(self):
        schedules = data17._schedules(self.table, self.questions, self.prompts, self.source)
        self.assertEqual(len(self.questions), 18897)
        self.assertEqual(set(schedules), {2026121401, 2026121402, 2026121403})
        for seed, entries in schedules.items():
            self.assertEqual(len(entries), 256)
            for row, prompt in entries:
                self.assertTrue(1 <= len(prompt) <= 512)
                self.assertEqual(row["interface"], "tags")
                sid = row["semantic_id"]
                self.assertEqual(data17.train_keys(seed, sid),
                                 [key(seed, ("v1.0", "train"), sid, j) for j in (0, 2, 4, 6)])

    def test_rejects_changed_table_prompt_and_domain(self):
        table = json.loads(json.dumps(self.table))
        table["seeds"]["2026121401"]["ids"].reverse()
        with self.assertRaisesRegex(ValueError, "order"):
            data17._schedules(table, self.questions, self.prompts, self.source)
        with self.assertRaisesRegex(ValueError, "Prompt digest"):
            data17._schedules(self.table, self.questions, self.prompts[::-1], self.source)
        with patch.object(data17, "train_keys", return_value=[0] * 4):
            with self.assertRaisesRegex(ValueError, "RNG domain"):
                data17._schedules(self.table, self.questions, self.prompts, self.source)


def verify_flat_inputs():
    from probe import DATASET, NAME, RELEASE, RELEASE_SHA
    if sha((RELEASE / "release.json").read_bytes()) != RELEASE_SHA:
        raise ValueError("Upstream release changed")
    sys.path.insert(0, str(RELEASE / "code"))
    from transformers import AutoTokenizer
    from runtime11 import digest
    from build_data import sha as file_hash
    weights = DATASET / "data/weights.json"
    pins = json.loads((RELEASE / "code/input_pins.json").read_bytes())["manifests"]
    if file_hash(weights) != pins["weights.json"]:
        raise ValueError("Unpinned tokenizer location")
    tokenizer = AutoTokenizer.from_pretrained(json.loads(weights.read_bytes())[NAME]["path"],
                                               local_files_only=True)
    for seed in data17.SCHEDULE_PINS:
        schedule = data17.load_schedule(seed, tokenizer)
        print(seed, len(schedule), digest([prompt for _, prompt in schedule]), flush=True)


if __name__ == "__main__":
    if data17.TABLE.is_file():
        verify_flat_inputs()
    else:
        unittest.main()
