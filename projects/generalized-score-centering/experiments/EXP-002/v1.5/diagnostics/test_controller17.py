import json
from pathlib import Path
import tempfile
import unittest

import controller17


ROOT = Path(__file__).parent
MANIFEST = ROOT / "confirmation_inputs.json"


class ControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = controller17.load_confirmation_manifest(MANIFEST)

    def test_split_is_fixed_and_disjoint(self):
        groups = [controller17.seed_questions(self.manifest, seed)
                  for seed in controller17.SEEDS]
        self.assertEqual([len(group) for group in groups], [48, 48, 48])
        indices = [row["index"] for group in groups for row in group]
        self.assertEqual(indices, list(range(761, 905)))
        self.assertEqual(len({row["semantic_id"] for group in groups for row in group}), 144)

    def test_pair_binding(self):
        self.assertEqual([controller17.seed_pair(seed) for seed in controller17.SEEDS],
                         ["0,1", "2,3", "4,5"])

    def test_zero_gram_shape(self):
        gram = controller17.zero_gram()
        self.assertEqual(len(gram), 12)
        self.assertTrue(all(len(row) == 12 for row in gram))
        self.assertTrue(all(value == 0 for row in gram for value in row))

    def test_group_receipt_rejects_wrong_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "group.json"
            path.write_text(json.dumps({"labels": ["L0"], "gram": [[0.0]]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                controller17.validate_group(path)

    def test_manifest_is_immutable(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "confirmation.json"
            path.write_bytes(MANIFEST.read_bytes())
            altered = json.loads(path.read_bytes())
            altered["questions"][0]["semantic_id"] = "0" * 64
            path.write_text(json.dumps(altered), encoding="utf-8")
            with self.assertRaises(ValueError):
                controller17.load_confirmation_manifest(path)


if __name__ == "__main__":
    unittest.main()
