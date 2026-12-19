"""CPU-only regressions for the r4 final checkpoint selector."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from checkpoint17 import R4_TRAINING_FREEZE, select_a32

SEED = 2026121401
TABLE = Path(__file__).resolve().parents[2] / "v1.4/engineering/arm17/question_table.json"


def publish(path, data):
    raw = json.dumps(data, separators=(",", ":")).encode() + b"\n"
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


class CheckpointSelectionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.case = Path(temp.name)
        self.folder = self.case / "checkpoints"
        self.folder.mkdir()
        logs = self.case / "logs"
        logs.mkdir()
        ids = json.loads(TABLE.read_bytes())["seeds"][str(SEED)]["ids"]
        plan = [{"index": i, "semantic_id": sid} for i, sid in enumerate(ids)]
        publish(self.case / "schedule.json", plan)
        config = {"protocol": "EXP-002/v1.5", "model": "Qwen3-1.7B", "seed": SEED,
                  "width": 2, "updates": 32, "groups_per_step": 8,
                  "responses_per_group": 8, "execution_sha256": R4_TRAINING_FREEZE}
        identity = hashlib.sha256(json.dumps([config, plan], separators=(",", ":")).encode()).hexdigest()
        self.manifest = {"shared0": {"path": "/models/Qwen3-1.7B"}}
        publish(self.folder / "initial.json", self.manifest["shared0"])
        traces = []
        for step in range(1, 33):
            hashes = [publish(logs / f"group_{i:03d}.json", plan[i])
                      for i in range((step - 1) * 8, step * 8)]
            update = dict(model=config["model"], seed=SEED, step=step,
                          arms={"A": {}}, groups_sha256=hashes)
            traces.append(publish(logs / f"update_{step:02d}.json", update))
            if step % 8 == 0:
                path = f"step_{step:02d}_{step:032x}/A.pt"
                self.candidate = self.folder / path
                self.candidate.parent.mkdir()
                payload = f"stub weight bytes at {step}".encode()
                self.candidate.write_bytes(payload)
                metadata = dict(identity=identity, arm="A", step=step, traces=traces.copy())
                entry = dict(path=path, sha256=hashlib.sha256(payload).hexdigest(),
                             metadata=metadata, bf16="1" * 64)
                self.manifest[str(step)] = {"A": entry}
                publish(self.folder / f"step_{step:02d}.json", {"A": entry})
        self.manifest_path = self.case / "checkpoint_manifest.json"
        publish(self.manifest_path, self.manifest)

    def test_uses_committed_a32_even_with_newer_orphan(self):
        orphan = self.folder / ("step_32_" + "f" * 32) / "A.pt"
        orphan.parent.mkdir()
        orphan.write_bytes(b"unpublished save")
        expected = hashlib.sha256(self.candidate.read_bytes()).hexdigest()
        self.assertEqual(select_a32(self.case, SEED), (self.candidate, expected))

    def test_rejects_missing_or_unbound_receipts(self):
        with self.assertRaisesRegex(ValueError, "schedule"):
            select_a32(self.case, SEED + 1)
        self.manifest["32"]["A"]["metadata"]["identity"] = "0" * 64
        publish(self.manifest_path, self.manifest)
        with self.assertRaisesRegex(ValueError, "index"):
            select_a32(self.case, SEED)
        publish(self.folder / "step_32.json", self.manifest["32"])
        with self.assertRaisesRegex(ValueError, "identity"):
            select_a32(self.case, SEED)
        self.manifest.pop("32")
        publish(self.manifest_path, self.manifest)
        with self.assertRaisesRegex(ValueError, "manifest"):
            select_a32(self.case, SEED)

    def test_rejects_wrong_payload_or_changed_group(self):
        self.candidate.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            select_a32(self.case, SEED)
        (self.case / "logs/group_100.json").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "trace"):
            select_a32(self.case, SEED)

    def test_rejects_cross_step_path_even_if_manifests_agree(self):
        self.manifest["32"]["A"]["path"] = self.manifest["24"]["A"]["path"]
        publish(self.manifest_path, self.manifest)
        publish(self.folder / "step_32.json", self.manifest["32"])
        with self.assertRaisesRegex(ValueError, "path"):
            select_a32(self.case, SEED)


if __name__ == "__main__":
    unittest.main()
