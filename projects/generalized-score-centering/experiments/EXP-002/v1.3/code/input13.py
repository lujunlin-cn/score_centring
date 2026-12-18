"""Frozen-input boundary for EXP-002 v1.3.

This module deliberately does not reuse the v1.2 manifest as a scientific
input. It exposes only the approved development windows and fails closed until
an independently hashed v1.3 input manifest is created and reviewed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SEEDS = (2026121401, 2026121402, 2026121403)
MODEL = "Qwen3-0.6B"
GROUPS_PER_SEED = 8
RESPONSES_PER_GROUP = 8
WINDOW_STARTS = (544, 552, 560)
WINDOW_SIZE = 8
VOCABULARY = 151936
MAX_RESPONSE_TOKENS = 1024
MANIFEST_NAME = "inputs_v13.json"


def question_indices(seed: int) -> tuple[int, ...]:
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError(f"Unknown seed {seed}")
    start = WINDOW_STARTS[SEEDS.index(seed)]
    return tuple(range(start, start + WINDOW_SIZE))


def planned_windows() -> dict[str, list[int]]:
    return {str(seed): list(question_indices(seed)) for seed in SEEDS}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_frozen(path: Path) -> dict:
    """Load only a reviewed v1.3 manifest and reject unbound files."""
    path = Path(path)
    if path.name != MANIFEST_NAME or not path.is_file() or path.is_symlink():
        raise ValueError("Missing independent v1.3 input manifest")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("protocol") != "EXP-002/v1.3":
        raise ValueError("Wrong protocol in v1.3 input manifest")
    if manifest.get("model") != MODEL or manifest.get("seeds") != list(SEEDS):
        raise ValueError("Model or seed set mismatch")
    if manifest.get("windows") != planned_windows():
        raise ValueError("Question windows mismatch")
    if manifest.get("vocabulary") != VOCABULARY or manifest.get("max_response_tokens") != MAX_RESPONSE_TOKENS:
        raise ValueError("Generation limits mismatch")
    if not isinstance(manifest.get("manifest_sha256"), str):
        raise ValueError("Unbound manifest hash")
    unsigned = dict(manifest)
    observed = unsigned.pop("manifest_sha256")
    canonical = json.dumps(unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    expected = hashlib.sha256(canonical).hexdigest()
    if observed != expected:
        raise ValueError("Manifest self-hash mismatch")
    return manifest


if __name__ == "__main__":
    print(json.dumps({"protocol": "EXP-002/v1.3", "status": "PLANNED", "windows": planned_windows()}, indent=2))
