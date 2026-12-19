"""Read-only comparison of r4 training receipts to EXP-002 v1.5."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from checkpoint17 import SCHEDULE_HASHES


def stream_id(*keys):
    data = json.dumps(keys, ensure_ascii=False, separators=(",", ":")).encode()
    return int(hashlib.sha256(data).hexdigest()[:16], 16) & ((1 << 63) - 1)


def inspect_case(case: Path, seed: int) -> dict:
    """Match only committed groups to both rules. Do not read a partial next update."""
    logs = case / "logs"
    steps = sorted(logs.glob("update_??.json"))
    if [p.name for p in steps] != [f"update_{i:02d}.json" for i in range(1, len(steps) + 1)]:
        raise ValueError("Noncontiguous update journal")
    if len(steps) > 32:
        raise ValueError("Unexpected extra training updates")
    schedule = json.loads((case / "schedule.json").read_bytes())
    ids = [row["semantic_id"] for row in schedule]
    if hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest() != SCHEDULE_HASHES[seed]:
        raise ValueError("Question schedule differs from the frozen table")
    frozen = legacy = streams = correct = mixed = positive = 0
    first = None
    for step, path in enumerate(steps, 1):
        update = json.loads(path.read_bytes())
        if update["step"] != step or update["seed"] != seed or len(update["groups_sha256"]) != 8:
            raise ValueError(f"Incorrect update binding at step {step}")
        correct += update["correct"]
        mixed += update["mixed_groups"]
        info = update["arms"]["A"]
        positive += int(math.isfinite(info["norm"]) and 0 < info["delta_l2"] < math.inf)
        for group, pin in enumerate(update["groups_sha256"]):
            index = 8 * (step - 1) + group
            raw = (logs / f"group_{index:03d}.json").read_bytes()
            if hashlib.sha256(raw).hexdigest() != pin:
                raise ValueError(f"Group {index} changed")
            trace = json.loads(raw)
            sid = ids[index]
            if trace["semantic_id"] != sid or trace["position"] != index:
                raise ValueError(f"Wrong group identity at {index}")
            for offset, actual in zip(range(0, 8, 2), trace["seeds"], strict=True):
                expected = stream_id("v1.0", seed, "train", sid, offset)
                prior = stream_id(seed, "training", sid, offset)
                if first is None:
                    first = dict(actual=actual, frozen=expected, legacy=prior)
                streams += 1
                frozen += int(actual == expected)
                legacy += int(actual == prior)
    indices = sorted(f.name for f in (case / "checkpoints").glob("step_??.json"))
    return dict(seed=seed, steps=len(steps), streams=streams, frozen_matches=frozen,
                legacy_matches=legacy, correct=correct, mixed_groups=mixed,
                finite_norm_positive_delta_steps=positive, first_stream=first, indices=indices)


def check_streams(checkpoint: Path, seed: int) -> None:
    audit = inspect_case(checkpoint, seed)
    if audit["steps"] != 32 or audit["frozen_matches"] != 1024:
        raise ValueError(f"Unqualified sampling streams for {seed}: {audit}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Training directory containing all three seed folders")
    args = parser.parse_args()
    records = [inspect_case(args.root / str(seed), seed) for seed in SCHEDULE_HASHES]
    print(json.dumps(records, indent=2))
    if any(r["steps"] != 32 or r["frozen_matches"] != 1024 for r in records):
        raise SystemExit(1)
