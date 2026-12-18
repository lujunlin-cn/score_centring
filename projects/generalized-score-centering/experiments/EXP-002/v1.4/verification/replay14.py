"""Verify a Linux evidence export, then reproduce it on CPU without Ascend or JAX."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
from tempfile import TemporaryDirectory

from check_receipts14 import audit, digest, read, require, sha


def unpack(archive, target, pin):
    with archive.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == pin, "Archive pin mismatch")
    with tarfile.open(archive, "r:gz") as tf:
        index = json.load(tf.extractfile("index.json"))
        names = tf.getnames()
        require(set(names) == set(index) | {"index.json"} and len(names) == len(index)+1,
                "Unexpected evidence member")
        for name, spec in index.items():
            path = PurePosixPath(name)
            info = tf.getmember(name)
            require(info.isfile() and info.size == spec["bytes"] and not path.is_absolute()
                    and ".." not in path.parts and "\\" not in name and ":" not in name,
                    f"Invalid member {name}")
            data = tf.extractfile(info).read()
            require(sha(data) == spec["sha256"], f"Member digest mismatch {name}")
            dest = target / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as f:
                f.write(data)
    return index


def verify_run(root, release, out, tokenizer=None):
    complete = read(root / "complete.json")
    freeze = read(root / "execution_freeze.json")
    log = root / "logs" / complete["attempt"]
    require(complete == read(log / "success.json") and complete["execution"] == digest(freeze)
            and not (root / "stopped.json").exists()
            and complete["at"] <= freeze["deadline_epoch"], "Missing success or contradictory stop")
    source = {"protocol": freeze["protocol"], "git_sha": freeze["git_sha"], "files": freeze["files"]}
    require(sha((json.dumps(source, sort_keys=True, indent=2) + "\n").encode()) == freeze["release_sha256"],
            "Release manifest digest mismatch")
    require(complete["summary_sha256"] == sha((log / "analysis/summary.json").read_bytes()),
            "Summary digest mismatch")
    stages = ("initial", "replay") if freeze["mode"] == "smoke" else ("development",)
    for stage in stages:
        require(read(log / f"{stage}_exits.json")["exits"] == [0, 0, 0], "Nonzero worker exit")
        for i, seed in enumerate(freeze["seed_slots"]):
            desc = read(log / f"slot_{i}_{stage}.json")
            require(desc["pair"] == freeze["pairs"][i] and desc["execution"] == digest(freeze)
                    and desc["seed"] == seed, "Invalid pair execution")
    result = audit(root, release, freeze["mode"], out, tokenizer)
    require(result["status"] == "COMPLETE" and result["groups"] == complete["rows"],
            "Unexpected number of sealed rows")
    for saved in (log / "analysis").glob("*"):
        actual = out / saved.name
        require(actual.is_file(), f"Missing derived file {actual.name}")
        if saved.read_bytes() != actual.read_bytes():
            # Floating point libraries can give different final bits on the two hosts.
            from math import isclose
            import csv
            def equivalent(x, y):
                if x == y:
                    return True
                if type(x) != type(y):
                    return False
                if isinstance(x, dict):
                    return x.keys() == y.keys() and all(equivalent(x[k], y[k]) for k in x)
                if isinstance(x, list):
                    return len(x) == len(y) and all(equivalent(a, b) for a, b in zip(x, y))
                if not isinstance(x, (str, float)):
                    return False
                try:
                    return isclose(float(x), float(y), rel_tol=1e-12, abs_tol=1e-15)
                except ValueError:
                    return False
            def load(path):
                if path.suffix == ".json":
                    return read(path)
                with path.open(encoding="utf-8", newline="") as f:
                    return list(csv.reader(f))
            require(equivalent(load(saved), load(actual)), f"Statistics differ {saved.name}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--release", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--extract", type=Path, help="Persist a fresh copy of the checked members")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        dest = args.extract or Path(tmp)
        if args.extract:
            dest.mkdir(parents=True, exist_ok=False)
        members = unpack(args.archive, dest, args.sha256)
        root, = dest.glob("RUN-*")
        result = verify_run(root, args.release, args.out, args.tokenizer)
        print(json.dumps(dict(result, archived_files=len(members)), sort_keys=True))


if __name__ == "__main__":
    main()
