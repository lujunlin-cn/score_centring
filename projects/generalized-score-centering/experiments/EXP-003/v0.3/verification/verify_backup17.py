"""Read-only comparison of R16b training files, remote backup and Windows copy."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile


MANIFEST_HASH = "8eff8f4a33d71e13c6550fde91c865e6464cb5b7c674fe775caa2e1937b184da"
CONFIRM_HASH = "f66e16af1af8527292a0837788249ce61b887b97587e747060df8304615556dc"
PREFIX = "raw/exp002-v16-r16b/"
SEEDS = ("2026121401", "2026121402", "2026121403")
STEPS = (1, 8, 16, 24, 32)


def digest(stream):
    total = hashlib.sha256()
    while chunk := stream.read(8 << 20):
        total.update(chunk)
    return total.hexdigest()


def fingerprint(path):
    info = path.stat()
    if path.is_symlink() or not path.is_file() or path.resolve() != path.absolute():
        raise ValueError(f"Expected a regular file at {path}")
    with path.open("rb") as stream:
        result = {"bytes": info.st_size, "sha256": digest(stream)}
    after = path.stat()
    if (info.st_size, info.st_mtime_ns, info.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise ValueError(f"Changed during verification: {path}")
    return result


def validate_members(rows):
    if len(rows) != 909 or sum(row["bytes"] for row in rows.values()) != 103373261446:
        raise ValueError("Remote training archive coverage mismatch")
    expected = set()
    for seed in SEEDS:
        for step in STEPS:
            parent = "recovery" if step == 1 else "checkpoints"
            expected.add(f"Qwen3-1.7B/{seed}/{parent}/step_{step:02}_A.pt")
    if {key for key in rows if key.endswith(".pt")} != expected:
        raise ValueError("R16b checkpoint inventory mismatch")
    for name in rows:
        path = PurePosixPath(name)
        if (path.is_absolute() or path.as_posix() != name or ".." in path.parts
                or "\\" in name or len(path.parts) < 3 or path.parts[0] != "Qwen3-1.7B"
                or path.parts[1] not in SEEDS):
            raise ValueError(f"Unsafe archive path: {name}")


def checkpoint_receipts(root, rows):
    for seed in SEEDS:
        folder = root / "Qwen3-1.7B" / seed
        for step in STEPS:
            filename = "recovery_step_01.json" if step == 1 else f"checkpoint_{step:02}.json"
            receipt = json.loads((folder / filename).read_bytes())["A"]
            parent = "recovery" if step == 1 else "checkpoints"
            name = f"{parent}/step_{step:02}_A.pt"
            record = rows[f"Qwen3-1.7B/{seed}/{name}"]
            if (receipt["path"] != name or receipt["metadata"]["step"] != step
                    or receipt["sha256"] != record["sha256"]):
                raise ValueError(f"Checkpoint disagrees with receipt for {seed} at {step}")


def remote(volume):
    archive = volume / "backups/exp002-v16-r16b-20261219.tar"
    original = volume / "ckpt/exp002-v16-r16b"
    before = archive.stat()
    if (before.st_size != 103373998080 or archive.resolve() != archive.absolute()
            or original.resolve() != original.absolute()):
        raise ValueError("Unexpected R16b archive or training directory")
    rows = {}
    with tarfile.open(archive, "r:") as stream:
        for member in stream:
            if member.isdir():
                continue
            if not member.isfile() or member.name in rows:
                raise ValueError(f"Unsupported or duplicate archive entry {member.name}")
            with stream.extractfile(member) as source:
                rows[member.name] = {"bytes": member.size, "sha256": digest(source)}
            if member.name.endswith(".pt"):
                print("Read archive member", member.name, flush=True)
    validate_members(rows)
    if any(p.is_symlink() for p in original.rglob("*")):
        raise ValueError("Unexpected symlink in training tree")
    paths = {p.relative_to(original).as_posix() for p in original.rglob("*") if p.is_file()}
    if paths != set(rows):
        raise ValueError(f"Unmatched training files: {sorted(paths.symmetric_difference(rows))}")
    for name in sorted(rows):
        if fingerprint(original / name) != rows[name]:
            raise ValueError(f"Archive differs from training tree at {name}")
        if name.endswith(".pt"):
            print("Verified raw", name, flush=True)
    checkpoint_receipts(original, rows)
    after = archive.stat()
    for field in ("st_mtime_ns", "st_ino", "st_size"):
        if getattr(before, field) != getattr(after, field):
            raise ValueError("Remote archive changed during verification")
    return dict(members=rows, source=str(original), archive=str(archive),
                archive_bytes=before.st_size, archive_mtime_ns=before.st_mtime_ns,
                archive_inode=before.st_ino, archive_matches_training_tree=True)


def local(root, inventory):
    report = json.loads(inventory.read_bytes())
    rows = report["members"]
    validate_members(rows)
    if report["archive_matches_training_tree"] is not True:
        raise ValueError("Unverified training tree")
    manifest = root / "backup_manifest_local.json"
    if fingerprint(manifest)["sha256"] != MANIFEST_HASH:
        raise ValueError("Metadata manifest changed")
    files = json.loads(manifest.read_bytes())
    metadata = {name for name in rows if not name.endswith(".pt")}
    if {e["relative"][len(PREFIX):] for e in files if e["relative"].startswith(PREFIX)} != metadata:
        raise ValueError("Training metadata coverage mismatch")
    for entry in files:
        actual = fingerprint(root / entry["relative"])
        expected = {k: entry[k] for k in ("bytes", "sha256")}
        if actual != expected:
            raise ValueError(f"Metadata mismatch: {entry['relative']}")
        if entry["relative"].startswith(PREFIX) and actual != rows[entry["relative"][len(PREFIX):]]:
            raise ValueError(f"Archive metadata mismatch: {entry['relative']}")
    checkpoint_receipts(root / PREFIX, rows)
    payloads = root / "verified_payloads"
    confirmation = fingerprint(payloads / "exp002-v16-r16b-confirm-final.tar.gz")
    if confirmation != {"bytes": 159293996, "sha256": CONFIRM_HASH}:
        raise ValueError("Final confirmation archive mismatch")
    verified = {}
    for name, expected in sorted(rows.items()):
        if not name.endswith(".pt"):
            continue
        verified[name] = fingerprint(payloads / name)
        if verified[name] != expected:
            raise ValueError(f"Checkpoint mismatch: {name}")
        print("Verified D: checkpoint", name, flush=True)
    return dict(remote_inventory_sha256=fingerprint(inventory)["sha256"],
                metadata_files=len(files), metadata_manifest_sha256=MANIFEST_HASH,
                metadata_bytes=sum(entry["bytes"] for entry in files),
                training_files=len(rows), checkpoint_files=len(verified), checkpoints=verified,
                checkpoint_bytes=sum(entry["bytes"] for entry in verified.values()),
                confirmation=confirmation, training_archive_members_verified=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    opts = parser.add_mutually_exclusive_group(required=True)
    opts.add_argument("--volume", type=Path)
    opts.add_argument("--local", type=Path)
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.local and not args.inventory:
        parser.error("--local needs the verified --inventory from --volume")
    data = remote(args.volume) if args.volume else local(args.local, args.inventory)
    data["verified_at"] = datetime.now(timezone.utc).isoformat()
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print("Verified", args.out.name, fingerprint(args.out)["sha256"], flush=True)


if __name__ == "__main__":
    main()
