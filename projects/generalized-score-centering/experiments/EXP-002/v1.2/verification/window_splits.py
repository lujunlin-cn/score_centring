"""Derive candidate index ranges and encounter checks without applying a training protocol."""
import hashlib
import json
import re
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

VERSION = Path(__file__).resolve().parents[1]
EXP = VERSION.parent
sys.path.insert(0, str(EXP / "v1.1"))
from check_split import check_history, check_source, describe, digest

WINDOWS = [
    ("development_06", 544, 568, 24),
    ("confirmation_06", 568, 761, 192),
    ("confirmation_17", 761, 905, 144),
    ("conditional_14", 905, 977, 72),
    ("reserve", 977, 1000, 23),
]


def check_receipts(ids):
    """Scan direct text receipts and inner log members, excluding the source question banks."""
    look_for = {sid.encode() for sid in ids}
    pattern = re.compile(rb"[0-9a-f]{64}")
    scanned = defaultdict(int)
    touched = set()

    def inspect(raw, category):
        touched.update(look_for.intersection(pattern.findall(raw)))
        scanned[category] += 1

    for folder in (EXP/"v1.1/runs", VERSION/"runs"):
        for p in sorted(folder.rglob("*")):
            if not p.is_file():
                continue
            if p.suffix in {".json", ".jsonl", ".csv", ".log", ".md"}:
                inspect(p.read_bytes(), folder.parent.name + "/plain")
            elif p.name.endswith(".tar.gz"):
                with tarfile.open(p, "r|gz") as bundle:
                    for item in bundle:
                        if item.isfile() and Path(item.name).suffix in {".json", ".jsonl", ".csv", ".log"}:
                            inspect(bundle.extractfile(item).read(), folder.parent.name + "/tar")
    return dict(files=dict(scanned), literal_matches=len(touched))


def build():
    train, test, _ = check_source()
    history = check_history(train, test)
    with tarfile.open(EXP/"v0.5/logs/dataset.tar.gz") as bundle:
        splits = json.loads((EXP/"v0.5/data_manifest.json").read_bytes())["splits"]
        rows = {}
        for name, info in splits.items():
            data = bundle.extractfile(name + ".jsonl").read()
            if hashlib.sha256(data).hexdigest() != info["sha256"]:
                raise ValueError(name)
            rows[name] = list(map(json.loads, data.splitlines()))
    known = defaultdict(list)
    for name, items in rows.items():
        for index, record in enumerate(items):
            if name == "author_test" and index >= 544:
                continue
            known[tuple(sorted(record["numbers"]))].append((name, index))
    ids, collisions, groups = [], {}, {}
    for name, start, stop, count in WINDOWS:
        selected = []
        for index in range(start, stop):
            record = rows["author_test"][index]
            key = tuple(sorted(record["numbers"]))
            if test[index] != digest([list(key), record["target"]]):
                raise ValueError(f"Unexpected identity for {index}")
            if known[key]:
                collisions[index] = known[key]
                continue
            known[key].append(("author_test", index))
            selected.append(index)
        if len(selected) != count:
            raise ValueError(f"Expected {count} candidates for {name}")
        batch = [test[i] for i in selected]
        ids.extend(batch)
        width = count if name == "reserve" else count//3
        groups[name] = dict(start=start, stop=stop, **describe(batch), ordered_slots=[
            dict(first=selected[i], last_inclusive=selected[i+width-1],
                 **describe(batch[i:i+width])) for i in range(0, count, width)])
    if len(set(ids)) != 455 or collisions != {644: [("author_train", 9735)]}:
        raise ValueError("Unexpected overlap")
    archived = check_receipts(ids)
    return dict(status="Planning candidates only. Zero-based, half-open ranges, exclusions precede slicing.",
                source="EXP-002/v0.5/author_test", candidate_count=len(ids), excluded=collisions,
                candidate_ids_sha256=digest(ids), windows=groups, history_v06=history,
                direct_text_and_single_level_tar_search=archived,
                scope="Semantic IDs and number multisets. No guarantee about unlogged access or pretraining.")


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, allow_nan=False))
