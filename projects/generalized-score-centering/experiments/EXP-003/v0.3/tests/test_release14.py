"""CPU-only negative tests for the EXP-003 v0.3 release seal."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT / "code"), *sys.path]):
    import release14


def put(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        path.write_text(data, encoding="utf-8")
    else:
        path.write_bytes(release14.canonical(data))


class Release14Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.root / "base"
        self.source = self.root / "source"
        self.output = self.root / "release"
        self.git_sha = hashlib.sha1(b"test source commit").hexdigest()
        upstream = self.base / "code/runtime11.py"
        put(upstream, "runtime = True\n")
        self.base_manifest = {
            "protocol": "EXP-002/v1.1",
            "files": {"code/runtime11.py": release14.sha256(upstream)},
        }
        put(self.base / "release.json", self.base_manifest)
        self.enterContext(patch.multiple(
            release14, BASE_RELEASE=self.base,
            BASE_RELEASE_SHA256=release14.sha256(self.base / "release.json"),
        ))
        self.packages = dict(release14.DEFAULT_RUNTIME["packages"])
        self.enterContext(patch.object(release14.platform, "python_version", return_value="3.12.13"))
        self.version = self.enterContext(patch.object(
            release14.importlib.metadata, "version", side_effect=self.packages.__getitem__,
        ))
        put(self.source / "protocol_freeze.md", f"# EXP-003 v0.3\n{release14.MODEL_PATH}\n")
        self.seeds = release14.read_json(ROOT / "seed_manifest.json")
        put(self.source / "seed_manifest.json", self.seeds)
        for name in release14.CODE_FILES:
            put(self.source / "code" / name, f"# {name}\n")
        put(self.source / "code/paired14.py", "# engineering only\n")
        table = release14.read_json(ROOT / "code/question_table.json")
        put(self.source / "code/question_table.json", table)
        self.bindings = {
            str(seed): {
                "protocol": release14.PROTOCOL,
                "model_revision": release14.MODEL_REVISION,
                "seed": seed,
                "model_sha256": "a" * 64,
                "tokenizer_sha256": "b" * 64,
                "data_sha256": "c" * 64,
                "schedule_sha256": table["seeds"][str(seed)]["ids_sha256"],
                "prompt_sha256": hashlib.sha256(str(seed).encode()).hexdigest(),
            }
            for seed in release14.SEEDS
        }
        put(self.source / "input_bindings.json", self.bindings)

    def build(self):
        release14.build_manifest(self.source, self.output, git_sha=self.git_sha)
        self.seal = release14.sha256(self.output / "release.json")

    def verify(self):
        return release14.validate_release(self.output, expected_sha256=self.seal)

    def test_same_audited_files_for_gate_and_formal(self):
        self.build()
        manifest = self.verify()["manifest"]
        self.assertEqual(self.git_sha, manifest["git_sha"])
        self.assertEqual(manifest["input_bindings"], self.bindings)
        self.assertEqual(len(manifest["code_files"]), 19)
        self.assertFalse((self.output / "code/paired14.py").exists())
        self.assertEqual(manifest["topology"]["cards_per_instance"], 2)
        self.assertEqual(manifest["topology"]["instances"], 1)
        self.assertEqual(manifest["topology"]["platform_tasks"], 3)
        self.assertIn("--release-sha <SHA256> --seed <SEED>", manifest["command"])
        self.assertIn("--gate", manifest["gate_command"])
        self.assertEqual(self.version.call_count, len(self.packages) * 2)
        copy = self.root / "second"
        release14.build_manifest(self.source, copy, git_sha=self.git_sha)
        self.assertEqual(self.seal, release14.sha256(copy / "release.json"))

    def test_refuse_overwrite_and_missing_commit(self):
        for sha in (None, "", "bad", "0" * 40, "a" * 64):
            with self.subTest(sha=sha), self.assertRaisesRegex(ValueError, "git_sha"):
                release14.build_manifest(self.source, self.output, git_sha=sha)
        self.build()
        with self.assertRaises(FileExistsError):
            self.build()
        self.verify()

    def test_reject_wrong_seed_or_optimizer(self):
        self.seeds["seeds"].reverse()
        put(self.source / "seed_manifest.json", self.seeds)
        with self.assertRaisesRegex(ValueError, "Seed manifest"):
            self.build()
        self.seeds["seeds"].reverse()
        self.seeds["optimizer"]["lr"] *= 2
        put(self.source / "seed_manifest.json", self.seeds)
        with self.assertRaisesRegex(ValueError, "SGD"):
            self.build()

    def test_reject_missing_or_swapped_schedule(self):
        first, second, last = map(str, release14.SEEDS)
        self.bindings[first]["schedule_sha256"] = self.bindings[second]["schedule_sha256"]
        put(self.source / "input_bindings.json", self.bindings)
        with self.assertRaisesRegex(ValueError, "Schedule"):
            self.build()
        del self.bindings[last]
        put(self.source / "input_bindings.json", self.bindings)
        with self.assertRaisesRegex(ValueError, "three"):
            self.build()

    def test_reject_modified_or_added_code(self):
        self.build()
        extra = self.output / "code/obsolete.py"
        put(extra, "pass")
        with self.assertRaisesRegex(ValueError, "code members"):
            self.verify()
        extra.unlink()
        put(self.output / "code/long14.py", "pass")
        with self.assertRaisesRegex(ValueError, "member"):
            self.verify()

    def test_reject_updated_manifest_even_if_member_hashes_match(self):
        self.build()
        path = self.output / "release.json"
        manifest = release14.read_json(path)
        manifest["topology"]["instances"] = 2
        put(path, manifest)
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            self.verify()
        self.seal = release14.sha256(path)
        with self.assertRaisesRegex(ValueError, "binding mismatch"):
            self.verify()

    def test_reject_untracked_and_altered_upstream_modules(self):
        self.build()
        extra = self.base / "code/extra.py"
        put(extra, "pass")
        with self.assertRaisesRegex(ValueError, "Upstream Python"):
            self.verify()
        extra.unlink()
        put(self.base / "code/runtime11.py", "runtime = False")
        with self.assertRaisesRegex(ValueError, "Upstream file"):
            self.verify()

    def test_reject_path_traversal_even_in_pinned_base(self):
        self.base_manifest["files"]["../source/code/paired14.py"] = release14.sha256(
            self.source / "code/paired14.py")
        path = self.base / "release.json"
        put(path, self.base_manifest)
        with patch.object(release14, "BASE_RELEASE_SHA256", release14.sha256(path)):
            with self.assertRaisesRegex(ValueError, "member path"):
                self.build()

    def test_reject_changed_installed_runtime(self):
        self.build()
        self.packages["safetensors"] = "0.8.1"
        with self.assertRaisesRegex(ValueError, "runtime mismatch"):
            self.verify()

    def test_reject_duplicate_seed_binding(self):
        path = self.source / "input_bindings.json"
        seed = str(release14.SEEDS[0])
        duplicate = '{"' + seed + '":{},' + json.dumps(self.bindings)[1:]
        put(path, duplicate)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.build()


if __name__ == "__main__":
    unittest.main()
