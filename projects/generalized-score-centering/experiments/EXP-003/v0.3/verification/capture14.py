"""Capture immutable 14B receipts for an inclusive prefix of each formal seed."""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import tarfile


WORK = Path("/root/work")
STORE = WORK / "filestorage"
FORMAL = STORE / "ckpt/exp003-v03-14b"
GATE = STORE / "ckpt/exp003-v03-gate-20261221-r4/2026121401"
RELEASE = WORK / "hajimi2026/releases/gsc14-formal-16ebf7c"
DISPATCH = WORK / "hajimi2026/dispatch/exp003-v03-20261221"
JOBS = {
    "gate": "j-80a0fcd78388b56bc17b29543832",
    "reload": "j-8023f5a49874efaea10ba430bfae",
    "gate_check": "j-9ae5f88725c3350a542015337cd8",
    "legacy_compare": "j-b41b4e2f2effe1f331298aa71eb2",
    "compare_step_one": "j-a0d093162e789bf72b3a1793b683",
}
SEEDS = (2026121401, 2026121402, 2026121403)
SAVE = {1, 8, 16, 24, 32}


def add_file(archive, index, source, name):
    if (name in index or source.is_symlink() or source.resolve() != source
            or not source.is_file() or source.stat().st_size > 8 << 20):
        raise ValueError(f"Invalid receipt {source}")
    data = source.read_bytes()
    if re.search(rb"(?i)(?:[?&]token=|authorization:\s*bearer|\bcookie:|password=)", data):
        raise ValueError(f"Unexpected credential in {source}")
    if source.suffix == ".json":
        json.loads(data)
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mtime = int(source.stat().st_mtime)
    archive.addfile(info, io.BytesIO(data))
    index[name] = dict(sha256=hashlib.sha256(data).hexdigest(), size=len(data),
                       mtime_ns=source.stat().st_mtime_ns)


def capture_steps(archive, index, root, prefix, first, last, target):
    def record(rel):
        add_file(archive, index, root / rel, f"{prefix}/{rel}")

    for rel in ("identity.json", "identity_sha256.json", "replay_step_01.json"):
        record(rel)
    for number in range(first, last + 1):
        step = f"step_{number:02d}"
        record(f"metric_{number:02d}.json")
        directory = root / "steps" / step
        names = ["complete.json", "update.json", "draw.json"]
        names.extend(f"group_{i:02d}.json" for i in range(8))
        for stage in range(4):
            names.extend([f"forward_{stage}.json", f"back_{stage}.json"])
        if set(names) != {p.name for p in directory.glob("*.json")}:
            raise ValueError(f"Incomplete or unexpected step receipts in {directory}")
        for name in names:
            record(f"steps/{step}/{name}")
        if number in SAVE:
            for name in ("binding.json", "checkpoint.json", "seal.json"):
                record(f"checkpoints/{step}/{name}")
    if last == target:
        record("complete.json")


def capture_gate(archive, index):
    capture_steps(archive, index, GATE, "gate", 1, 1, 1)
    add_file(archive, index, RELEASE / "release.json", "gate/release.json")
    for name in ("restore_step_01.json", "check_gate14.json", "compare_step_one.json"):
        add_file(archive, index, DISPATCH / "r4-audit" / name, f"verification/{name}")
    for label, job in JOBS.items():
        directory, = (WORK / "hx-state").glob(f"*/jobs/{job}")
        for item in ("status.json", "stdout.log", "stderr.log"):
            add_file(archive, index, directory / item, f"logs/{label}/{item}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first", nargs=3, type=int, default=[1, 1, 1])
    parser.add_argument("--last", nargs=3, type=int, required=True)
    parser.add_argument("--gate", action="store_true")
    args = parser.parse_args()
    if not STORE.is_mount() or args.out.exists() or args.out.is_symlink():
        raise ValueError("Check shared storage and select a fresh output file")
    index = {}
    with tarfile.open(args.out, mode="x:gz", compresslevel=3) as archive:
        if args.gate:
            capture_gate(archive, index)
        for seed, first, last in zip(SEEDS, args.first, args.last, strict=True):
            if not 1 <= first <= last + 1 <= 33:
                raise ValueError("Invalid step interval")
            if first <= last:
                capture_steps(archive, index, FORMAL / str(seed), str(seed), first, last, 32)
        meta = dict(captured_at=datetime.now(timezone.utc).isoformat(), files=index,
                    free_bytes=shutil.disk_usage(STORE).free, first=args.first, last=args.last)
        body = json.dumps(meta, sort_keys=True, indent=2).encode() + b"\n"
        info = tarfile.TarInfo("inventory.json")
        info.size = len(body)
        archive.addfile(info, io.BytesIO(body))
    with args.out.open("rb") as stream:
        print(json.dumps(dict(path=str(args.out), size=args.out.stat().st_size,
                              sha256=hashlib.file_digest(stream, "sha256").hexdigest(),
                              files=len(index), first=args.first, last=args.last)))


if __name__ == "__main__":
    main()
