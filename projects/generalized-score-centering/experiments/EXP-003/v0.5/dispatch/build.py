"""Build an immutable D14-A runner from a committed tree and the frozen author data."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tarfile

BASE = Path(__file__).resolve().parents[1]
BANK = BASE.parents[1] / "EXP-002/v0.5/logs/dataset.tar.gz"
SOURCE = "1b791b01354a46555606d80691b75d6fc96fa0b3d009c9b4623268d73db740c0"


def build(path, commit):
    root = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())
    revision = subprocess.check_output(["git", "rev-parse", "--verify", commit + "^{commit}"],
                                       text=True).strip()
    files = {}
    for name in ("code/bindings.py", "code/engine.py", "code/messages.py", "code/original_sc.py",
                 "code/run.py", "analysis/stats.py", "protocol_freeze.md"):
        relative = (BASE / name).relative_to(root).as_posix()
        raw = subprocess.check_output(["git", "show", revision + ":" + relative])
        if (BASE / name).read_bytes().replace(b"\r\n", b"\n") != raw:
            raise ValueError(f"Changed runner component {name}")
        files[Path(name).name] = raw
    if sha256(BANK.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("Changed Countdown archive")
    with tarfile.open(BANK) as dataset:
        for name in ("author_test.jsonl", "author_smoke.jsonl"):
            files[name] = dataset.extractfile(name).read()
    manifest = dict(commit=revision, protocol="EXP-003/v0.5",
                    files={name: sha256(value).hexdigest() for name, value in files.items()})
    data = json.dumps(manifest, sort_keys=True, indent=2).encode() + b"\n"
    path.mkdir(parents=True, exist_ok=False)
    for name, value in files.items():
        (path / name).write_bytes(value)
    (path / "manifest.json").write_bytes(data)
    print(json.dumps(dict(commit=revision, manifest=sha256(data).hexdigest(),
                          entry=manifest["files"]["run.py"], files=len(files)+1)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--commit", default="HEAD")
    args = parser.parse_args()
    build(args.output, args.commit)
