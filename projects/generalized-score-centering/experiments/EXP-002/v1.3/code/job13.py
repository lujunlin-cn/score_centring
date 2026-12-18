"""Development runner contract for EXP-002 v1.3.

This module preserves the v1.2 launcher shape but fails closed before a real
learner run. v1.3 has a different seed set, question window and Gram schema,
and C23 has not yet been wired into the worker.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time


RELEASE = Path(__file__).resolve().parents[1]
VERSION = "EXP-002/v1.3"
SEEDS = (2026121401, 2026121402, 2026121403)
MODEL = "Qwen3-0.6B"
GROUPS_PER_SEED = 8
RESPONSES_PER_GROUP = 8
VOCABULARY = 151936
MAX_RESPONSE_TOKENS = 1024
ROW_SUM_TOLERANCE = 2e-6
BASE = Path("/root/work/filestorage/ckpt/exp002-v13")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def digest(value) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def read(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def publish(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False,
                      allow_nan=False) + "\n"
    temporary = path.with_name(path.name + ".pending")
    temporary.write_text(data, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def planned_configuration(*, smoke: bool) -> dict:
    """Return the frozen v1.3 boundary without importing model code."""
    return {
        "protocol": VERSION,
        "model": MODEL,
        "seeds": list(SEEDS),
        "groups_per_seed": GROUPS_PER_SEED,
        "responses_per_group": RESPONSES_PER_GROUP,
        "planned_groups": len(SEEDS) * GROUPS_PER_SEED,
        "main_stream": ["v1.0", "probe"],
        "aux_stream": VERSION + "/independent_aux",
        "main_settings": {
            "temperature": 1,
            "vocabulary": VOCABULARY,
            "width": 2,
            "group": RESPONSES_PER_GROUP,
            "limit": MAX_RESPONSE_TOKENS,
            "template": "D",
            "enable_thinking": False,
            "updates": 0,
        },
        "methods": ["L0", "MC6", "Ptail", "C23", "TOP32", "DMC6", "DC23"],
        "gram_labels": [
            "L0", "MC6.0", "MC6.1", "Ptail.0", "Ptail.1", "C23.0",
            "C23.1", "TOP32.0", "DMC6.0", "DMC6.1", "DC23.0", "DC23.1",
        ],
        "precision": {
            "learner": "BF16", "accumulator": "FP32", "gram": "FP64",
            "row_sum": ROW_SUM_TOLERANCE, "mass": 1e-12, "split": 8,
            "tile": 128,
        },
        "smoke": bool(smoke),
        "c23_integration": "PENDING_IMPLEMENTATION_AUDIT",
    }


def verify_release(release_sha: str | None = None) -> dict:
    """Verify a v1.3 manifest when one exists.

    The current development tree intentionally has no release.json. A check
    returns an explicit pending status instead of treating v1.2 as v1.3.
    """
    manifest = RELEASE / "release.json"
    if not manifest.is_file():
        return {
            "protocol": VERSION,
            "release": "UNPACKAGED_DEVELOPMENT_TREE",
            "c23_integration": "PENDING_IMPLEMENTATION_AUDIT",
        }
    actual = sha(manifest)
    if release_sha is not None and actual != release_sha:
        raise ValueError("Release SHA mismatch")
    config = read(manifest)
    if config.get("protocol") != VERSION:
        raise ValueError("Release protocol mismatch")
    for name, value in config.get("files", {}).items():
        if sha(RELEASE / name) != value:
            raise ValueError(f"Source changed: {name}")
    return config


def dry_run(*, mode: str, root: Path | None = None) -> dict:
    """Write no scientific rows, only the runner plan and pending boundary."""
    record = planned_configuration(smoke=mode == "smoke")
    record.update({
        "mode": mode,
        "status": "DRY_RUN",
        "root": str(root or BASE),
        "runner_sha256": sha(Path(__file__)),
        "utc_start": time.time(),
    })
    return record


def run_development(*, mode: str, root: Path) -> None:
    """Fail closed until the C23 learner adapter is reviewed and released."""
    raise RuntimeError(
        "EXP-002/v1.3 C23 runner is not executable yet. "
        "Add the reviewed worker13/measure13 adapter before starting a real run."
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "smoke", "run"))
    parser.add_argument("release", nargs="?", default=None)
    parser.add_argument("--name", default="RUN-001")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    config = verify_release(args.release)
    if args.mode == "check" or args.dry_run:
        record = dry_run(mode=args.mode, root=BASE / args.name)
        record["release"] = config
        print(json.dumps(record, sort_keys=True, indent=2), flush=True)
        return 0
    root = BASE / args.name
    if args.mode == "smoke" and not re.fullmatch(r"smoke-[a-z0-9-]+", args.name):
        raise ValueError("Use a separate smoke root")
    if args.mode == "run" and args.name != "RUN-001":
        raise ValueError("Scientific development run must use RUN-001")
    run_development(mode=args.mode, root=root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
