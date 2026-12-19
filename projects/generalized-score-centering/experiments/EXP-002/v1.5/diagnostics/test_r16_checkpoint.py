"""CPU-only tests for the R16b receipt adapter."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import unittest


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r16_checkpoint as r16  # noqa: E402


R16_ROOT = Path("D:/Score_centring/exp002-v15/r16b")


class R16ReceiptTests(unittest.TestCase):
    @unittest.skipUnless(R16_ROOT.exists(), "R16 archive unavailable")
    def test_frozen_schedule_and_first_group_are_accepted(self):
        for seed in r16.SEEDS:
            case = R16_ROOT / str(seed)
            identity, _config, schedule, _ = r16._load_identity(case, seed)
            self.assertEqual(identity["config"]["seed"], seed)
            group = json.loads((case / "logs/group_000.json").read_bytes())
            r16._validate_group(group, schedule[0], seed, 1, 0)

    @unittest.skipUnless(R16_ROOT.exists(), "R16 archive unavailable")
    def test_current_release_is_reported_as_failed_and_incomplete(self):
        for seed in r16.SEEDS:
            report = r16.audit_r16(R16_ROOT, seed)
            self.assertFalse(report["complete"])
            self.assertEqual(report["status"], "FAILED")
            self.assertGreaterEqual(report["steps_present"], 1)
            self.assertTrue(any("recovery" in error.lower() or "update" in error.lower()
                                for error in report["errors"]))
            with self.assertRaises(ValueError):
                r16.select_r16_a32(R16_ROOT, seed)

    @unittest.skipUnless(R16_ROOT.exists(), "R16 archive unavailable")
    def test_forged_reward_and_token_hash_fail(self):
        seed = r16.SEEDS[0]
        case = R16_ROOT / str(seed)
        _identity, _config, schedule, _ = r16._load_identity(case, seed)
        group = json.loads((case / "logs/group_000.json").read_bytes())
        forged = copy.deepcopy(group)
        forged["outcomes"][0]["reward"] = 1 - forged["outcomes"][0]["reward"]
        with self.assertRaisesRegex(ValueError, "reward"):
            r16._validate_group(forged, schedule[0], seed, 1, 0)
        forged = copy.deepcopy(group)
        forged["outcomes"][0]["token_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "token hash"):
            r16._validate_group(forged, schedule[0], seed, 1, 0)

    def test_nonfinite_values_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            r16._finite({"norm": float("nan")})
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            r16._finite({"nested": [1, float("inf")]})

    def test_failure_receipt_is_not_accepted_as_completion(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "stopped.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "failure receipt"):
                r16._reject_failure_receipts(root)

    def test_advantage_receipt(self):
        self.assertEqual(r16._advantages([1, 1, 1, 0, 1, 1, 0, 1]),
                         [0.5, 0.5, 0.5, -1.5, 0.5, 0.5, -1.5, 0.5])


if __name__ == "__main__":
    unittest.main()

