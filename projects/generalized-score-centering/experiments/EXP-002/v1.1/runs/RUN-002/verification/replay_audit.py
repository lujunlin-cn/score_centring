"""Verify and replay RUN-002 from a full Git checkout on the CPU."""
import gzip
import hashlib
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "archive"
MANIFEST = "73fceb04e9d20c7759847962381cbe6f8d4792adb3506c0b86dc5bafbb347508"
BOOTSTRAP = "RUN-002/result/logs/bootstrap.json"


def restore(root):
    manifest = (ARCHIVE / "hashes.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST:
        raise ValueError("Unrecognized source manifest")
    inventory = json.loads(manifest)
    wanted = {
        item["path"]: item for item in inventory["files"]
        if item["path"].startswith(("RUN-002/", "qualification-six-001/"))
        and not item["path"].endswith(".pt")
    }
    count = len(wanted)

    def write(name, stream):
        item = wanted.pop(name)
        data = stream.read(item["size"] + 1)
        if len(data) != item["size"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise ValueError(f"Evidence digest mismatch for {name}")
        path = root / name
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"Unexpected name {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write(data)

    for label in ("execution", "2026121401", "2026121402", "2026121403"):
        path = ARCHIVE / f"evidence_{label}.tar.gz"
        with tarfile.open(path, "r|gz") as archive:
            for member in archive:
                if not member.isfile() or member.size != wanted[member.name]["size"]:
                    raise ValueError(f"Unexpected member {member.name}")
                with archive.extractfile(member) as stream:
                    write(member.name, stream)
    with gzip.open(HERE.parent / "logs/bootstrap.json.gz", "rb") as stream:
        write(BOOTSTRAP, stream)
    if wanted:
        raise ValueError(f"Missing {len(wanted)} evidence files")
    # Restore the five result aliases without needing symlink privileges on Windows.
    for name, relative in inventory["links"].items():
        alias = root / name
        target = alias.parent / relative
        if target.is_dir():
            alias.mkdir()
            for child in target.iterdir():
                (alias / child.name).hardlink_to(child)
        else:
            alias.hardlink_to(target)
    return count


def audit():
    with tempfile.TemporaryDirectory(prefix="gsc11-") as tmp:
        root = Path(tmp).resolve()
        files = restore(root)
        print(f"{files} source files matched SHA-256", file=sys.stderr, flush=True)
        summary = {"verified_files": files}
        for program in ("provenance/check_provenance.py", "independent/recompute.py"):
            cmd = [sys.executable, "-B", str(HERE / program), str(root / "RUN-002")]
            data = json.loads(subprocess.check_output(cmd))
            if data["status"] != "PASS":
                raise ValueError(f"{program} failed")
            summary[Path(program).stem] = data
    print(json.dumps(summary, ensure_ascii=True, allow_nan=False, indent=2))


if __name__ == "__main__":
    audit()
