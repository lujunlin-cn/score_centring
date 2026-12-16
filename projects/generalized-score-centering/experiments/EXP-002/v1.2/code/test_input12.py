import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import input12


class Input12Tests(unittest.TestCase):
    def test_manifest_digest_and_shape(self):
        manifest = input12.input_manifest()
        self.assertEqual(manifest["protocol"], "EXP-002/v1.2")
        self.assertEqual(len(manifest["questions"]["test"]), 120)
        self.assertEqual(len(manifest["questions"]["smoke"]), 1)
        self.assertEqual(len(manifest["snapshots"]), 3)
        with tempfile.TemporaryDirectory() as folder:
            altered = Path(folder) / "inputs.json"
            altered.write_bytes(input12.MANIFEST.read_bytes() + b" ")
            with patch.object(input12, "MANIFEST", altered), self.assertRaises(ValueError):
                input12.input_manifest()

    def test_partition_identity(self):
        original = input12.input_manifest()["questions"]["test"]
        for i, seed in enumerate(input12.SEEDS):
            for phase, start, count in (("cal", 416 + i * 8, 8), ("confirm", 448 + i * 32, 32)):
                rows = input12.cases(seed, phase)
                self.assertEqual(len(rows), count)
                for index, row in enumerate(rows, start=start):
                    expected = dict(original[str(index)], interface="tags",
                                    split=phase, split_index=index)
                    self.assertEqual(row, expected)
            smoke = input12.cases(seed, "smoke")
            self.assertEqual(len(smoke), 1)
            self.assertEqual(smoke[0]["split"], "smoke")
            self.assertEqual(smoke[0]["split_index"], 0)
            self.assertEqual(smoke[0]["source_index"], 8853)

    def test_phases_are_disjoint(self):
        rows = [row for seed in input12.SEEDS for phase in ("cal", "confirm")
                for row in input12.cases(seed, phase)]
        rows.extend(input12.cases(input12.SEEDS[0], "smoke"))
        self.assertEqual(len({r["semantic_id"] for r in rows}), 121)
        self.assertEqual(len({tuple(sorted(r["numbers"])) for r in rows}), 121)

    def test_invalid_input_rejected(self):
        seed = input12.SEEDS[0]
        for value in (0, float(seed), str(seed)):
            with self.assertRaises(ValueError):
                input12.cases(value, "smoke")
        with self.assertRaises(ValueError):
            input12.cases(seed, "unknown")
        with self.assertRaisesRegex(ValueError, "device"):
            input12.load_snapshot(seed, Path("does-not-exist.pt"), device=2)
        with self.assertRaisesRegex(ValueError, "size"):
            input12.load_snapshot(seed, Path("does-not-exist.pt"))

    def test_snapshot_loader_uses_only_requested_a32(self):
        import torch
        import train11

        def learner(device):
            return train11.TrialLearner(torch.nn.Linear(2, 1, dtype=torch.bfloat16).eval())

        seed = input12.SEEDS[0]
        record = input12.input_manifest()["snapshots"][str(seed)]
        original = learner(0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "detached.pt"
            record["sha256"] = original.save(path, record["metadata"])
            record["bytes"] = path.stat().st_size
            record["state"] = train11._model_receipt(original)
            manifest = {"snapshots": {str(seed): record}}
            with patch.object(input12, "input_manifest", return_value=manifest), \
                 patch.object(train11, "_learner", side_effect=learner) as factory, \
                 patch.object(train11, "_history", side_effect=AssertionError):
                for device in (0, 1):
                    model = input12.load_snapshot(seed, path, device)
                    factory.assert_called_with(device)
                    for actual, expected in zip(model.parameters(), original.model.parameters()):
                        self.assertTrue(torch.equal(actual, expected))
                for target, key in ((record, "sha256"), (record["metadata"], "seed"),
                                    (record["state"], "master_sha256"),
                                    (record["state"], "bf16_sha256"),
                                    (record["state"], "optimizer_sha256")):
                    with self.subTest(key=key), patch.dict(target, {key: "corrupt"}):
                        with self.assertRaises(ValueError):
                            input12.load_snapshot(seed, path)


if __name__ == "__main__":
    unittest.main()
