"""Check that artifact verification catches inconsistent incremental receipts."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest

import replay_run as replay


class BundleTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)

    def bundle(self, names, payload=b"group", *, digest=None):
        path = self.path/"groups_001.tar.gz"
        sha = digest or hashlib.sha256(payload).hexdigest()
        index = dict(root="RUN-001", at="2026-12-16", counts=[1, 0, 0],
                     starts=[0, 0, 0], final=False,
                     files={name: [len(payload), sha] for name in names})
        with tarfile.open(path, mode="w:gz") as archive:
            def add(name, content):
                member = tarfile.TarInfo(name)
                member.size = len(content)
                archive.addfile(member, io.BytesIO(content))
            for name in names:
                add(name, payload)
            add("bundle_index.json", json.dumps(index).encode())
        return dict(index, archive=path.name, size=path.stat().st_size, sha256=replay.file_sha(path),
                    files=len(names))

    def install(self, info):
        replay.install_bundle(self.path, self.path/"receipts", info)

    def test_repeated_seal_must_be_identical(self):
        path = "seeds/2026121401/policies.json"
        info = self.bundle([path])
        self.install(info)
        self.install(info)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.install(self.bundle([path], b"modified"))
        self.assertEqual((self.path/"receipts"/path).read_bytes(), b"group")

    def test_untrusted_members(self):
        for names in (["../bad"], ["/bad"], ["a", "a"], [r"bad\file"], ["d/./test"]):
            with self.subTest(names=names), self.assertRaisesRegex(ValueError, "archive member"):
                self.install(self.bundle(names))

    def test_bad_bundle_or_member_hash(self):
        info = self.bundle(["a"])
        with self.assertRaisesRegex(ValueError, "Archive digest"):
            self.install(dict(info, sha256="0"*64))
        with self.assertRaisesRegex(ValueError, "Invalid receipt"):
            self.install(self.bundle(["a"], digest="0"*64))

    def test_cut_and_bundle_must_agree(self):
        info = self.bundle(["a"])
        for change in (dict(counts=[2, 0, 0]), dict(final=True), dict(root="smoke-r1")):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "identity"):
                self.install(dict(info, **change))
        self.assertFalse((self.path/"receipts"/"a").exists())

    def test_nonmatching_precision_or_coverage_is_rejected(self):
        reference = dict(ids=[1, 2], point=1.0, complete=False)
        replay.same_value(reference, dict(reference, point=1.0+1e-15), "test")
        for change in (dict(ids=[2, 1]), dict(complete=0), dict(point=1.00001)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replay.same_value(reference, dict(reference, **change), "test")


if __name__ == "__main__":
    unittest.main()
