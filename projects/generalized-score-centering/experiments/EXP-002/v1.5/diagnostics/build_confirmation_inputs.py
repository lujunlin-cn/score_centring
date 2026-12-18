"""Freeze the v1.5 1.7B held-out author-test slice.

The source archive and interval are protocol inputs. This script only derives a
portable manifest. It never samples, reorders, or rewrites question content.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path


START = 761
STOP = 905
SOURCE_NAME = "author_test.jsonl"
EXPECTED_COUNT = 1000
EXPECTED_IDS_SHA256 = (
    "2f50ff8ff2ac23d018f2bf171aaf3d05d2d3a07a2967858ebfd332ff879bae41"
)


def digest(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def build(archive: Path) -> dict:
    with tarfile.open(archive, "r:*") as bundle:
        member = bundle.getmember(SOURCE_NAME)
        raw = bundle.extractfile(member).read()
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != EXPECTED_COUNT:
        raise ValueError(f"Expected {EXPECTED_COUNT} source rows, got {len(rows)}")
    selected = rows[START:STOP]
    if len(selected) != STOP - START:
        raise ValueError("Confirmation interval is incomplete")
    ids = [row["semantic_id"] for row in selected]
    if len(set(ids)) != len(ids):
        raise ValueError("Confirmation semantic IDs are duplicated")
    ids_sha256 = digest(ids)
    if ids_sha256 != EXPECTED_IDS_SHA256:
        raise ValueError(f"Confirmation ID hash changed: {ids_sha256}")
    questions = []
    for index, row in enumerate(selected, START):
        questions.append({
            "index": index,
            "source_index": row["source_index"],
            "numbers": row["numbers"],
            "target": row["target"],
            "semantic_id": row["semantic_id"],
            "proof": row["proof"],
            "reference": row["reference"],
        })
    return {
        "protocol": "EXP-002/v1.5",
        "source": SOURCE_NAME,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "source_count": len(rows),
        "interval": [START, STOP],
        "count": len(questions),
        "semantic_ids_sha256": ids_sha256,
        "questions": questions,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = build(args.archive)
    if args.output.exists():
        existing = json.loads(args.output.read_bytes())
        if existing != manifest:
            raise ValueError(f"Refusing to overwrite changed manifest: {args.output}")
        return
    args.output.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True,
                                      indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
