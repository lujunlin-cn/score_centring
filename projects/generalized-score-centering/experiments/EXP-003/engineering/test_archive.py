import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from archive import archive_metadata, archive_step


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source = Path(folder.name) / "step"
        self.dest = Path(folder.name) / "archive"
        self.target = self.dest / "14B/RUN-002/seeds/123/steps/000016"
        self.source.mkdir()
        self.manifest = self.source / "manifest.json"
        files = []
        for name in ("trace.json", "A_000.pt", "B_000.pt"):
            data = json.dumps({"file": name}).encode()
            (self.source / name).write_bytes(data)
            files.append(dict(path=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
        self.doc = dict(run_id="RUN-002", step=16, seed=123, model="14B", files=files, schema=1)
        self.write_manifest()

    def write_manifest(self):
        self.manifest.write_bytes(json.dumps(self.doc, indent=2).encode() + b"\n")
        self.checksum = hashlib.sha256(self.manifest.read_bytes()).hexdigest()

    def test_both_models_idempotent(self):
        for model in ("1.7B", "14B"):
            self.doc["model"] = model
            self.write_manifest()
            receipt = archive_step(self.source, self.dest, manifest_sha256=self.checksum)
            self.assertEqual(receipt, self.dest / model / "RUN-002/seeds/123/steps/000016/archive_receipt.json")
            for src in self.source.iterdir():
                self.assertEqual(src.read_bytes(), (receipt.parent / src.name).read_bytes())
            self.assertEqual(json.loads(receipt.read_bytes())["manifest_sha256"], self.checksum)
            self.assertEqual(json.loads(receipt.read_bytes())["files"], self.doc["files"])
            self.assertEqual(receipt, archive_step(self.source, self.dest))

    def test_rank_manifest_requires_complete_sealed_pair(self):
        self.doc["ranks"] = 2
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "Incomplete paired"):
            archive_step(self.source, self.dest)
        self.doc["ranks"] = 1
        self.write_manifest()
        seal = self.source / "seal.json"
        seal.write_bytes(json.dumps("0" * 64).encode())
        with self.assertRaisesRegex(ValueError, "seal"):
            archive_step(self.source, self.dest)
        seal.write_bytes(json.dumps(self.checksum).encode())
        receipt = archive_step(self.source, self.dest)
        self.assertEqual((receipt.parent / "seal.json").read_bytes(), seal.read_bytes())

    def test_expected_identity_before_creating_archive(self):
        self.doc["ranks"] = 1
        self.write_manifest()
        for identity in ({"step": 12}, {"ranks": True}, {"seed": 321}, {"missing": None}):
            with self.subTest(identity=identity), self.assertRaisesRegex(ValueError, "identity"):
                archive_step(self.source, self.dest, expected_identity=identity)
            self.assertFalse(self.dest.exists())

    def test_binding_matches_and_is_not_a_payload(self):
        self.doc["binding"] = "d" * 64
        self.write_manifest()
        binding = self.source / "binding.json"
        binding.write_bytes(json.dumps("0" * 64).encode())
        with self.assertRaisesRegex(ValueError, "binding"):
            archive_step(self.source, self.dest)
        self.assertFalse(self.dest.exists())
        binding.write_bytes(json.dumps(self.doc["binding"]).encode())
        receipt = archive_step(self.source, self.dest, expected_identity={"step": 16, "seed": 123})
        self.assertEqual((receipt.parent / binding.name).read_bytes(), binding.read_bytes())
        self.assertEqual(json.loads(receipt.read_bytes())["files"], self.doc["files"])

    def test_archive_metadata_preserves_bytes_and_rejects_conflicts(self):
        target = self.dest / "history" / "manifest.json"
        self.assertEqual(archive_metadata(self.manifest, target), target)
        raw = target.read_bytes()
        self.assertEqual(raw, self.manifest.read_bytes())
        archive_metadata(self.manifest, target)
        self.manifest.write_bytes(raw.rstrip())
        with self.assertRaises(FileExistsError):
            archive_metadata(self.manifest, target)
        self.assertEqual(target.read_bytes(), raw)
        self.manifest.write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            archive_metadata(self.manifest, target.with_name("bad.json"))
        with self.assertRaises(ValueError):
            archive_metadata(self.manifest, self.dest / ".." / "bad.json")

    def test_hx_archive_metadata(self):
        def fetch(profile, project, remote, dest, checksum):
            self.assertEqual((profile, project, str(remote)), ("shared", "ckpt", "history/trace.json"))
            dest.write_bytes(b'"verified"')

        with patch("archive._hx_get", side_effect=fetch):
            path = archive_metadata("history/trace.json", self.dest / "trace.json", profile="shared", project="ckpt")
            self.assertEqual(path.read_bytes(), b'"verified"')
            with self.assertRaises(ValueError):
                archive_metadata("../trace.json", path, profile="shared", project="ckpt")

    def test_local_cli_and_source_separation(self):
        with self.assertRaises(ValueError):
            archive_step(self.source, self.source)
        result = subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("archive.py")),
                                 "--source", str(self.source), "--dest", str(self.dest),
                                 "--manifest-sha256", self.checksum], capture_output=True, text=True, check=True)
        self.assertEqual(Path(result.stdout.strip()), self.target / "archive_receipt.json")
        self.assertFalse((self.source / "archive_receipt.json").exists())

    def test_corrupt_source_never_committed_and_retry(self):
        bad = self.source / "B_000.pt"
        original = bad.read_bytes()
        bad.write_bytes(b"0" * len(original))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            archive_step(self.source, self.dest)
        self.assertTrue((self.target / "A_000.pt").exists())
        self.assertFalse((self.target / "B_000.pt").exists())
        self.assertFalse((self.target / "archive_receipt.json").exists())
        bad.write_bytes(original)
        self.assertTrue(archive_step(self.source, self.dest).exists())

    def test_recheck_rejects_changed_archive(self):
        receipt = archive_step(self.source, self.dest)
        edited = receipt.parent / "A_000.pt"
        edited.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            archive_step(self.source, self.dest)
        self.assertEqual(edited.read_bytes(), b"changed")

    def test_conflict_and_expected_manifest(self):
        with self.assertRaises(ValueError):
            archive_step(self.source, self.dest, manifest_sha256="0" * 64)
        self.assertFalse(self.dest.exists())
        receipt = archive_step(self.source, self.dest)
        self.doc["extra"] = "new source with same step"
        self.write_manifest()
        with self.assertRaises(FileExistsError):
            archive_step(self.source, self.dest)
        self.assertNotEqual(self.manifest.read_bytes(), (receipt.parent / "manifest.json").read_bytes())

    def test_untrusted_names(self):
        for name in ("../B_000.pt", "..\\esc", ":ads", "NUL.txt", "manifest.json", "archive_receipt.JSON", "a_000.pt"):
            self.doc["files"][0]["path"] = name
            self.write_manifest()
            with self.subTest(name=name), self.assertRaises(ValueError):
                archive_step(self.source, self.dest)
        self.doc["files"][0]["path"] = "trace.json"
        self.doc["run_id"] = ".."
        self.write_manifest()
        with self.assertRaises(ValueError):
            archive_step(self.source, self.dest)
        self.assertFalse(self.dest.exists())

    def test_low_space_keeps_source(self):
        with patch("archive.shutil.disk_usage", return_value=SimpleNamespace(free=1)):
            with self.assertRaisesRegex(OSError, "Insufficient"):
                archive_step(self.source, self.dest)
        self.assertTrue((self.source / "trace.json").exists())
        self.assertFalse((self.target / "archive_receipt.json").exists())

    def test_hx_interrupt_and_retry(self):
        requests = []

        def fake_hx(args, **kwargs):
            self.assertEqual(args[:2], ["hx", "get"])
            self.assertEqual(args[args.index("--profile") + 1], "shared")
            self.assertEqual(args[args.index("--project") + 1], "ckpt")
            self.assertIn("--resume", args)
            self.assertNotIn("--overwrite", args)
            remote, dest = args[2], Path(args[3])
            requests.append(remote)
            data = (self.source / Path(remote).name).read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            self.assertEqual(args[args.index("--sha256") + 1], sha)
            if requests == ["step/manifest.json", "step/trace.json", "step/A_000.pt"]:
                self.assertEqual(dest, self.target / "A_000.pt")
                return SimpleNamespace(returncode=125)
            dest.write_bytes(data)
            return SimpleNamespace(returncode=0, stdout=json.dumps({"ok": True, "data": {"sha256": sha}}).encode())

        options = dict(profile="shared", project="ckpt", manifest_sha256=self.checksum)
        with patch("archive.subprocess.run", side_effect=fake_hx):
            with self.assertRaisesRegex(RuntimeError, "125"):
                archive_step("step", self.dest, **options)
            self.assertFalse((self.target / "archive_receipt.json").exists())
            self.assertTrue(archive_step("step", self.dest, **options).exists())
        self.assertEqual(requests.count("step/trace.json"), 1)
        self.assertEqual(requests.count("step/A_000.pt"), 2)

    def test_hx_rejects_traversal_and_missing_profile(self):
        with patch("archive.subprocess.run") as call:
            with self.assertRaises(ValueError):
                archive_step("../step", self.dest, project="ckpt", profile="shared")
            with self.assertRaises(ValueError):
                archive_step("step", self.dest, project="ckpt")
            call.assert_not_called()


if __name__ == "__main__":
    unittest.main()
