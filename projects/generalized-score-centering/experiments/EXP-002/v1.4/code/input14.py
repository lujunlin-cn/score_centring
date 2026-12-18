"""Rebuild the authorized development slice, keeping the original test order."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT.parent
VERSION = "EXP-002/v1.4"
SEEDS = (2026121401, 2026121402, 2026121403)
UPSTREAM = Path("/root/work/hajimi2026/exp002-v12-1216/r1")
BASE_SHA = "bb070322973bcffa77a0c35cd42a1f667134133286d5e09495a71544fd54e8cc"
PRIOR = "754355bea0df35d6bb5eb90d0e9ad3e50fb2dc77ea3fc5e214216168848c80ce"
BANK = "1b791b01354a46555606d80691b75d6fc96fa0b3d009c9b4623268d73db740c0"
DEVELOPMENT_IDS = "ec2ec34fb64c2b93c0f5a36f5fd726de786557a4b8592bb98de1548a29caf7fe"
AUTHOR = UPSTREAM.parent / "tail-check-1217-a/losses.py"
LOSS_SHA = "c9094e9663d1770badcfc0327c41aa201e408dd0b868d6656444c4f497b04820"
SNAPSHOTS = Path("/root/work/filestorage/ckpt/exp002-v12/inputs")


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def indices(seed, phase):
    if seed not in SEEDS or type(seed) is not int:
        raise ValueError("Unexpected learner seed")
    if phase == "smoke":
        return range(1)
    if phase != "development":
        raise ValueError("Unexpected phase")
    start = 544 + 8 * SEEDS.index(seed)
    return range(start, start + 8)


def rebuild():
    """Use the pinned bank and cross-check contamination and exact witnesses offline."""
    sys.path.append(str(EXP / "v0.6/code"))
    from countdown import score

    bank = EXP / "v0.5/logs/dataset.tar.gz"
    prior = (EXP / "v1.2/inputs.json").read_bytes().replace(b"\r\n", b"\n")
    if file_hash(bank) != BANK or hashlib.sha256(prior).hexdigest() != PRIOR:
        raise ValueError("Previous snapshot or question bank changed")
    old = json.loads(prior)
    manifest = json.loads((EXP / "v0.5/data_manifest.json").read_bytes())
    seen, source = set(), {}
    with tarfile.open(bank) as archive:
        for name, pin in manifest["splits"].items():
            raw = archive.extractfile(name + ".jsonl").read()
            if hashlib.sha256(raw).hexdigest() != pin["sha256"]:
                raise ValueError(f"Bad split {name}")
            rows = list(map(json.loads, raw.splitlines()))
            if name in ("author_smoke", "author_test"):
                source[name] = rows
            if name == "author_test":
                rows = rows[:544]
            seen.update(tuple(sorted(row["numbers"])) for row in rows)
    if len(source["author_test"]) != 1000 or len(source["author_smoke"]) != 1:
        raise ValueError("Unexpected split size")
    selected = {}
    for i in range(544, 568):
        question = source["author_test"][i]
        nums = tuple(sorted(question["numbers"]))
        if nums in seen or digest([nums, question["target"]]) != question["semantic_id"]:
            raise ValueError(f"Repeated question or mismatched identity {i}")
        for field in ("proof", "reference"):
            if score(question[field], question["numbers"], question["target"]) != (1, "correct"):
                raise ValueError(f"Bad witness for question {i}")
        seen.add(nums)
        selected[str(i)] = question
    if digest([row["semantic_id"] for row in selected.values()]) != DEVELOPMENT_IDS:
        raise ValueError("Changed development IDs")
    if old["questions"]["smoke"]["0"] != source["author_smoke"][0]:
        raise ValueError("Smoke changed")
    return dict(version=VERSION, seeds=list(SEEDS), upstream_release=BASE_SHA, prior_manifest=PRIOR,
                bank=BANK, development_ids=DEVELOPMENT_IDS, sources=old["sources"],
                snapshots=old["snapshots"], smoke=old["questions"]["smoke"], development=selected,
                author="fdca22b19793babdf08e33e5ba51537e82cbed2f", loss_file=LOSS_SHA)


def cases(seed, phase):
    pin = json.loads((ROOT / "inputs.json").read_bytes())
    return [dict(pin[phase][str(i)], split=phase, split_index=i, interface="tags")
            for i in indices(seed, phase)]


def snapshot(seed):
    return SNAPSHOTS / f"A32_{seed}.pt"


def verify_upstream():
    if file_hash(UPSTREAM / "release.json") != BASE_SHA or file_hash(AUTHOR) != LOSS_SHA:
        raise ValueError("Changed v1.2 release or pinned author file")
    registry = json.loads((UPSTREAM / "release.json").read_bytes())
    if registry["files"]["inputs.json"] != PRIOR:
        raise ValueError("Unexpected snapshot manifest pin")
    for path, expected in registry["files"].items():
        if (UPSTREAM / path).is_symlink() or file_hash(UPSTREAM / path) != expected:
            raise ValueError(f"Upstream hash mismatch for {path}")
    actual = {p.relative_to(UPSTREAM).as_posix() for p in (UPSTREAM/"code").rglob("*.py")}
    if actual != {p for p in registry["files"] if p.endswith(".py")}:
        raise ValueError("Unexpected Python file in base release")
    pin = json.loads((ROOT / "inputs.json").read_bytes())
    old = json.loads((UPSTREAM / "inputs.json").read_bytes())
    if pin["snapshots"] != old["snapshots"] or pin["seeds"] != list(SEEDS):
        raise ValueError("Learner sources changed")


if __name__ == "__main__":
    path = ROOT / "inputs.json"
    info = rebuild()
    if sys.argv[1:] == ["--write"]:
        with path.open("x", encoding="utf-8", newline="\n") as output:
            json.dump(info, output, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
            output.write("\n")
    elif sys.argv[1:] or info != json.loads(path.read_bytes()):
        raise ValueError("Expected --write or exact agreement with the published inputs.json")
    print(info["development_ids"], file_hash(path))
