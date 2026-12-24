"""Create an immutable, self-contained v0.6 runner release from this checkout."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tarfile

BASE = Path(__file__).resolve().parents[1]
PROJECT = Path(__file__).resolve().parents[4]
DATASET = PROJECT / "experiments/EXP-002/v0.5/logs/dataset.tar.gz"
DATASET_SHA256 = "1b791b01354a46555606d80691b75d6fc96fa0b3d009c9b4623268d73db740c0"
AUTHOR_TEST_SHA256 = "32cc59dcc0a66e0d77150c2ba6462276ce64c1f9445a3610b62bbed082c60e31"
AUTHOR_SMOKE_SHA256 = "89abaa2500fd3ad088b41af183afda9547348cb6ef3dd1842c573437627f2fd2"
SOURCE_FILES = (
    BASE / "protocol_freeze.md",
    BASE / "implementation_audit.md",
    BASE / "dispatch/execution_freeze.md",
    BASE / "code/bindings.py",
    BASE / "code/engine.py",
    BASE / "code/analysis06.py",
    BASE / "code/messages.py",
    BASE / "code/nested_messages.py",
    BASE / "code/run.py",
    BASE / "dispatch/launch_seed.sh",
)


def sha256_bytes(data):
    return sha256(data).hexdigest()


def build(output, commit):
    output = Path(output).resolve()
    revision = subprocess.check_output(
        ["git", "rev-parse", "--verify", commit + "^{commit}"], text=True).strip()
    if output.exists():
        raise FileExistsError(f"Release output already exists: {output}")
    if sha256_bytes(DATASET.read_bytes()) != DATASET_SHA256:
        raise ValueError("The source dataset archive differs from the v0.5 freeze")
    files = {}
    for path in SOURCE_FILES:
        relative = (Path("projects/generalized-score-centering")
                    / path.resolve().relative_to(PROJECT.resolve())).as_posix()
        source_bytes = path.read_bytes()
        pinned_bytes = subprocess.check_output(["git", "show", f"{revision}:{relative}"])
        if source_bytes.replace(b"\r\n", b"\n") != pinned_bytes.replace(b"\r\n", b"\n"):
            raise ValueError(f"Working source differs from the requested commit: {relative}")
        files[path.name] = source_bytes
    with tarfile.open(DATASET, "r:gz") as archive:
        member = archive.extractfile("author_test.jsonl")
        if member is None:
            raise ValueError("Missing author_test.jsonl in the frozen data archive")
        author_test = member.read()
        author_smoke = archive.extractfile("author_smoke.jsonl").read()
    if sha256_bytes(author_test) != AUTHOR_TEST_SHA256:
        raise ValueError("The extracted test split differs from the v0.5 freeze")
    files["author_test.jsonl"] = author_test
    if sha256_bytes(author_smoke) != AUTHOR_SMOKE_SHA256:
        raise ValueError("The extracted smoke split differs from the v0.5 freeze")
    files["author_smoke.jsonl"] = author_smoke
    manifest = dict(
        protocol="EXP-003/v0.6",
        commit=revision,
        files={name: sha256_bytes(data) for name, data in sorted(files.items())},
    )
    manifest_bytes = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    output.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        (output / name).write_bytes(data)
    (output / "manifest.json").write_bytes(manifest_bytes)
    print(json.dumps(dict(
        output=str(output), commit=revision,
        manifest_sha256=sha256_bytes(manifest_bytes),
        files={name: sha256_bytes(data) for name, data in sorted(files.items())},
    ), sort_keys=True, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--commit", default="HEAD")
    args = parser.parse_args()
    build(args.output, args.commit)
