"""Read-only selection of an r4 training snapshot, separate from protocol qualification."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

# train_a32.py passes this Git SHA through config["execution_sha256"].
R4_TRAINING_FREEZE = "23868f2edbe4675797268543623f33e228a90840"
MODEL = "Qwen3-1.7B"
# v1.4/engineering/arm17/question_table.json, in original training order.
SCHEDULE_HASHES = {
    2026121401: "4e17957f7b3565954be375b86da51188c2fb1360c9ab89779939fa4d3d54b496",
    2026121402: "a26d201503927fb1390463fcba4ca1937db16f6e3c4f7c1c6e0039a3cac535e0",
    2026121403: "a2d53224f71db8fc1753aee8db1b82a55d1b475a947b8d36e6da6cb083d714d3",
}


def _digest(value):
    # Match build_data.encode. The training identity preserves insertion order.
    data = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _identity(case, seed):
    plan = json.loads((case / "schedule.json").read_bytes())
    if _digest([row["semantic_id"] for row in plan]) != SCHEDULE_HASHES[seed]:
        raise ValueError("Training schedule differs from the frozen seed order")
    config = dict(protocol="EXP-002/v1.5", model=MODEL, seed=seed, width=2,
                  updates=32, groups_per_step=8, responses_per_group=8,
                  execution_sha256=R4_TRAINING_FREEZE)
    return _digest([config, plan])


def _history(case, seed):
    logs = case / "logs"
    if (logs / "stopped.json").exists():
        raise ValueError("Stopped training case")
    traces = []
    for step in range(1, 33):
        raw = (logs / f"update_{step:02d}.json").read_bytes()
        update = json.loads(raw)
        if ((update["model"], update["seed"], update["step"]) != (MODEL, seed, step)
                or set(update["arms"]) != {"A"}):
            raise ValueError(f"Wrong model, seed, step or arm at update {step}")
        hashes = [
            hashlib.sha256((logs / f"group_{i:03d}.json").read_bytes()).hexdigest()
            for i in range((step - 1) * 8, step * 8)
        ]
        if hashes != update["groups_sha256"]:
            raise ValueError(f"Changed training trace at update {step}")
        traces.append(hashlib.sha256(raw).hexdigest())
    return traces


def select_a32(checkpoint: Path, seed: int) -> tuple[Path, str]:
    """Resolve the committed A32 from a seed directory. Ignore orphan save attempts."""
    if type(seed) is not int or seed not in SCHEDULE_HASHES:
        raise ValueError("Unexpected training seed")
    folder = checkpoint / "checkpoints"
    manifest = json.loads((checkpoint / "checkpoint_manifest.json").read_bytes())
    if set(manifest) != {"shared0", "8", "16", "24", "32"}:
        raise ValueError("Incomplete r4 checkpoint manifest")
    if manifest["shared0"] != json.loads((folder / "initial.json").read_bytes()):
        raise ValueError("Changed initial training checkpoint")
    identity = _identity(checkpoint, seed)
    traces = _history(checkpoint, seed)
    for step in (8, 16, 24, 32):
        index = json.loads((folder / f"step_{step:02d}.json").read_bytes())
        if index != manifest[str(step)] or set(index) != {"A"}:
            raise ValueError(f"Conflicting A-arm index for step {step}")
        expected = dict(identity=identity, step=step, arm="A", traces=traces[:step])
        if index["A"]["metadata"] != expected:
            raise ValueError(f"Checkpoint identity or history mismatch at step {step}")

    entry = manifest["32"]["A"]
    if (not re.fullmatch(r"step_32_[a-f0-9]{32}/A\.pt", entry["path"])
            or not re.fullmatch("[a-f0-9]{64}", entry["bf16"])):
        raise ValueError("Invalid A32 path or BF16 digest")
    candidate = folder / entry["path"]
    if folder.is_symlink() or candidate.parent.is_symlink() or candidate.is_symlink():
        raise ValueError("Unexpected symlink in A32 path")
    with candidate.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    if checksum != entry["sha256"]:
        raise ValueError("A32 SHA-256 mismatch")
    return candidate, checksum


R16_EXECUTION_SHA = "cdf51c1787a0580b70654e93f20a30cd140222e7"


def select_r16_a32(checkpoint: Path, seed: int) -> tuple[Path, str, dict]:
    """Select a sealed R16b A32 checkpoint without accepting the old R4 schema."""
    if type(seed) is not int or seed not in SCHEDULE_HASHES:
        raise ValueError("Unexpected training seed")
    checkpoint = Path(checkpoint)
    identity = json.loads((checkpoint / "identity.json").read_bytes())
    config = identity.get("config", {})
    if (config.get("protocol") != "EXP-002/v1.5"
            or config.get("model") != MODEL
            or config.get("seed") != seed
            or config.get("execution_sha256") != R16_EXECUTION_SHA
            or config.get("acceleration_path") != "fast_learner.tail_vector_b"):
        raise ValueError("R16 identity mismatch")
    schedule = json.loads((checkpoint / "schedule.json").read_bytes())
    if _digest([row["semantic_id"] for row in schedule]) != SCHEDULE_HASHES[seed]:
        raise ValueError("R16 schedule differs from frozen seed order")
    logs = checkpoint / "logs"
    updates = sorted(logs.glob("update_??.json"))
    if len(updates) != 32:
        raise ValueError("R16 A32 is incomplete")
    update_hashes = []
    for step, path in enumerate(updates, 1):
        update = json.loads(path.read_bytes())
        if (update.get("step"), update.get("seed"), update.get("model")) != (step, seed, MODEL):
            raise ValueError(f"R16 update {step} identity mismatch")
        groups = update.get("groups_sha256")
        if not isinstance(groups, list) or len(groups) != 8:
            raise ValueError(f"R16 update {step} missing group hashes")
        for offset, expected in enumerate(groups):
            group = logs / f"group_{(step - 1) * 8 + offset:03d}.json"
            if not group.is_file() or hashlib.file_digest(group.open("rb"), "sha256").hexdigest() != expected:
                raise ValueError(f"R16 group receipt mismatch at step {step}")
        update_hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
    marker = checkpoint / "checkpoint_32.json"
    if not marker.is_file():
        raise ValueError("Missing R16 checkpoint_32.json")
    entry = json.loads(marker.read_bytes()).get("A")
    if not isinstance(entry, dict):
        raise ValueError("Missing R16 A checkpoint entry")
    metadata = entry.get("metadata")
    expected_metadata = dict(identity=identity["identity"], step=32, arm="A", traces=update_hashes)
    if metadata != expected_metadata:
        raise ValueError("R16 checkpoint metadata mismatch")
    relative = entry.get("path")
    if not isinstance(relative, str) or relative != "checkpoints/step_32_A.pt":
        raise ValueError("Unexpected R16 checkpoint path")
    candidate = checkpoint / relative
    if candidate.is_symlink() or not candidate.is_file():
        raise ValueError("Missing R16 checkpoint payload")
    checksum = hashlib.file_digest(candidate.open("rb"), "sha256").hexdigest()
    if checksum != entry.get("sha256"):
        raise ValueError("R16 checkpoint SHA-256 mismatch")
    return candidate, checksum, entry
