"""Bind the v0.6 runner to the sealed v0.5 data and runtime releases."""
import hashlib
import json
import os
from pathlib import Path
import sys

WORK = Path("/root/work")
STORE = WORK / "filestorage"
PROJECT = WORK / "hajimi2026"
BUNDLE = Path(__file__).resolve().parent
BASE = PROJECT / "releases/gsc14-formal-16ebf7c"
UPSTREAM = PROJECT / "releases/gsc11-six-6486504be6"
WIRE = PROJECT / "releases/gsc14-7f8a90178d68/code"
MODEL = STORE / "models/Qwen3-14B"

BASE_SHA = "a1f5d19a25150e60bbb4af67aec39f5210dd219c47ef14b19e5be74eab661d19"
UPSTREAM_SHA = "76c83fe4c2c66cd63b2e502e386a20fb8db2878e26f2975152e3e61788527c4e"
LOSS_SHA = "c9094e9663d1770badcfc0327c41aa201e408dd0b868d6656444c4f497b04820"
TEST_SHA = "32cc59dcc0a66e0d77150c2ba6462276ce64c1f9445a3610b62bbed082c60e31"
IDS_SHA = "58cf0f0c363add3ff025724c6d5cadfcebd8d7dbb0ce44d2a776a0b2940fb18a"
MODEL_SHA = "ac9b0ab101227bae581ffc422e462418b832db680e94d194deb99110ff9c870b"
DATASET_ARCHIVE_SHA = "1b791b01354a46555606d80691b75d6fc96fa0b3d009c9b4623268d73db740c0"
PINS = {
    "c23.py": "0d28593a533cadec3215ae1d92b38175a3bb5489aa1951d7b134ef92d35ce13e",
    "gradient_c23.py": "a8a8de2a0f44e7bee3b3a060d3dcadefe75d27674d60e4e08251226963f748ba",
    "packet_codec.py": "93f9ccd0c5c7a9841571cfbb82a03de70c0eb5b5ab8ba660cfe3abbfa48327d2",
    "wires14.py": "e0c6adc3ee5786448c49e15262cd5764c048ded45e59738f0e947217b349bb2a",
}


def file_hash(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected regular file: {path}")
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def checked(path, expected):
    if file_hash(path) != expected:
        raise ValueError(f"Pinned digest mismatch: {path}")
    return path.read_bytes()


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def bind():
    sys.dont_write_bytecode = True
    if not STORE.is_mount():
        raise RuntimeError("Persistent filestorage mount is missing")
    if MODEL.is_symlink() or not MODEL.is_dir():
        raise RuntimeError("Pinned Qwen3-14B model directory is missing or redirected")
    checked(BASE / "release.json", BASE_SHA)
    checked(UPSTREAM / "release.json", UPSTREAM_SHA)
    for name, pin in PINS.items():
        checked(WIRE / name, pin)
    losses = PROJECT / "exp002-v12-1216/tail-check-1217-a/losses.py"
    checked(losses, LOSS_SHA)
    os.environ.update(
        EXP002_LOSSES=str(losses), EXP002_PAIR="0,1",
        EXP002_JAX_ROOT=str(STORE / "hajimi2026/runtime-v14-jax072/jax_cpu"),
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="6",
        OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
    )
    sys.path[:0] = [str(BUNDLE), str(BASE / "code"), str(UPSTREAM / "code"), str(WIRE)]
    import release14
    release14.validate_release(BASE, expected_sha256=BASE_SHA)


def questions(seed):
    """Load the exact 24-question seed block from the v0.5 held-out split."""
    from messages import SEEDS

    if seed not in SEEDS:
        raise ValueError("Seed is outside the frozen v0.5 allocation")
    raw = checked(BUNDLE / "author_test.jsonl", TEST_SHA)
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != 1000:
        raise ValueError("Unexpected v0.5 held-out data length")
    all_ids = [row["semantic_id"] for row in rows[905:977]]
    if len(set(all_ids)) != 72 or digest(all_ids) != IDS_SHA:
        raise ValueError("The 72-question seed allocation changed")
    start = 905 + SEEDS.index(seed) * 24
    selected = []
    for index in range(start, start + 24):
        row = rows[index]
        if digest([sorted(row["numbers"]), row["target"]]) != row["semantic_id"]:
            raise ValueError(f"Invalid frozen question at data index {index}")
        selected.append(dict(row, interface="tags", split_index=index,
                             split="author_test"))
    return selected
