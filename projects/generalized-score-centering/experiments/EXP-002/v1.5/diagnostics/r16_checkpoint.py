"""Read-only audit and loader for the R16b 1.7B A32 training receipts.

The R16b runner stores one ordinary-score learner (arm A) per seed.  This
module deliberately follows the receipts produced by ``r5.py``.  It does not
repair, complete, or rewrite a training case.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any


MODEL = "Qwen3-1.7B"
PROTOCOL = "EXP-002/v1.5"
SEEDS = (2026121401, 2026121402, 2026121403)
UPDATES = 32
GROUPS_PER_UPDATE = 8
RESPONSES_PER_GROUP = 8
TOTAL_GROUPS = UPDATES * GROUPS_PER_UPDATE
PARAMETERS = 1_720_574_976
EOS = 151645
VOCAB_SIZE = 151936

# R16b is the release used by the archived receipts.  This is the Git identity
# recorded in release/release.json and in each seed's immutable config.
R16_EXECUTION_SHA = "cdf51c1787a0580b70654e93f20a30cd140222e7"
R16_RELEASE_REVISION = "r16"
SCHEDULE_HASHES = {
    2026121401: "4e17957f7b3565954be375b86da51188c2fb1360c9ab89779939fa4d3d54b496",
    2026121402: "a26d201503927fb1390463fcba4ca1937db16f6e3c4f7c1c6e0039a3cac535e0",
    2026121403: "a2d53224f71db8fc1753aee8db1b82a55d1b475a947b8d36e6da6cb083d714d3",
}
CHECKPOINT_STEPS = (8, 16, 24, 32)


def _digest(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def _hex(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _finite(value: Any, where: str = "receipt") -> None:
    """Reject NaN and infinity recursively, including values hidden in lists."""
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite value in {where}")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            _finite(item, f"{where}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _finite(item, f"{where}[{index}]")


def _regular(path: Path) -> None:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Missing or redirected file: {path}")
    try:
        if path.stat().st_nlink != 1:
            raise ValueError(f"Shared checkpoint file: {path}")
    except OSError as error:
        raise ValueError(f"Cannot stat receipt: {path}") from error


def _safe_child(root: Path, relative: str, *, expected: str | None = None) -> Path:
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise ValueError("Invalid checkpoint path")
    path = root / relative
    if path.resolve() != path or path.is_symlink():
        raise ValueError("Redirected checkpoint path")
    if expected is not None and relative.replace("\\", "/") != expected:
        raise ValueError(f"Unexpected checkpoint path, expected {expected}")
    _regular(path)
    return path


def _seed_case(case: Path, seed: int) -> Path:
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError(f"Unexpected R16 seed: {seed}")
    raw_root = Path(case)
    if raw_root.is_symlink():
        raise ValueError(f"Redirected R16 case root: {case}")
    root = raw_root.resolve()
    candidate = root / str(seed)
    if candidate.is_dir() and not candidate.is_symlink():
        return candidate
    if root.is_dir() and not root.is_symlink():
        identity = root / "identity.json"
        if identity.is_file():
            value = _read(identity)
            if value.get("config", {}).get("seed") == seed:
                return root
    raise ValueError(f"Cannot resolve R16 seed directory for {seed}: {case}")


def _release_json(seed_case: Path) -> dict | None:
    locations = []
    for value in (
        os.environ.get("GSC_R16_RELEASE"),
        os.environ.get("R16_RELEASE"),
        str(seed_case.parent / "release"),
        str(seed_case / "release"),
    ):
        if value:
            locations.append(Path(value))
    for folder in locations:
        path = folder if folder.name == "release.json" else folder / "release.json"
        if path.is_file() and not path.is_symlink():
            release = _read(path)
            files = release.get("files")
            if not isinstance(files, dict):
                raise ValueError("R16 release file manifest missing")
            for name, expected in files.items():
                if (not isinstance(name, str) or Path(name).is_absolute()
                        or not _hex(expected)):
                    raise ValueError("Invalid R16 release file manifest")
                member = path.parent / name
                _regular(member)
                if _file_hash(member) != expected:
                    raise ValueError(f"R16 release member hash mismatch: {name}")
            return release
    return None


def _expected_keys(seed: int, semantic_id: str) -> list[int]:
    return [
        int(_digest(["v1.0", seed, "train", semantic_id, offset])[:16], 16)
        & ((1 << 63) - 1)
        for offset in range(0, 8, 2)
    ]


def _reject_failure_receipts(seed_case: Path) -> None:
    forbidden = []
    for path in seed_case.rglob("*.json"):
        if not path.is_file() or path.is_symlink():
            continue
        name = path.name.lower()
        if (name.startswith("stopped") or name.startswith("failed")
                or name.startswith("failure") or name.startswith("error")) \
                and name.endswith(".json"):
            forbidden.append(path.name)
    if forbidden:
        raise ValueError(f"R16 failure receipt present: {sorted(forbidden)}")


def _advantages(rewards: list[int]) -> list[float]:
    if len(rewards) != RESPONSES_PER_GROUP or any(
            type(value) is not int or value not in (0, 1) for value in rewards):
        raise ValueError("Reward receipt must contain eight binary values")
    signed = [2 * value - 1 for value in rewards]
    mean = sum(signed) / RESPONSES_PER_GROUP
    return [value - mean for value in signed]


def _same_float_list(left: Any, right: list[float]) -> bool:
    return isinstance(left, list) and len(left) == len(right) and all(
        isinstance(a, (int, float)) and math.isfinite(float(a)) and float(a) == b
        for a, b in zip(left, right, strict=True)
    )


def _load_identity(seed_case: Path, seed: int) -> tuple[dict, dict, list[dict], str]:
    _reject_failure_receipts(seed_case)
    identity_path = seed_case / "identity.json"
    schedule_path = seed_case / "schedule.json"
    _regular(identity_path)
    _regular(schedule_path)
    identity = _read(identity_path)
    schedule = _read(schedule_path)
    _finite(identity, "identity")
    _finite(schedule, "schedule")
    if not isinstance(identity, dict) or not isinstance(schedule, list):
        raise ValueError("Invalid R16 identity or schedule")
    config = identity.get("config")
    if not isinstance(config, dict):
        raise ValueError("Missing R16 config")
    expected_config = {
        "protocol": PROTOCOL,
        "model": MODEL,
        "seed": seed,
        "width": 2,
        "updates": UPDATES,
        "groups_per_step": GROUPS_PER_UPDATE,
        "responses_per_group": RESPONSES_PER_GROUP,
        "arms": ["A"],
        "execution_sha256": R16_EXECUTION_SHA,
        "acceleration_path": "fast_learner.tail_vector_b",
    }
    if config != expected_config:
        raise ValueError("R16 identity config differs from the release")
    if identity.get("identity") != _digest([config, schedule]):
        raise ValueError("R16 identity digest mismatch")
    if identity.get("pair") != "0,1":
        raise ValueError("R16 logical pair identity changed")
    if len(schedule) != 256:
        raise ValueError("R16 schedule must contain 256 rows")
    ids = []
    for index, row in enumerate(schedule):
        if (not isinstance(row, dict) or set(row) != {"index", "semantic_id"}
                or row["index"] != index or not isinstance(row["semantic_id"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", row["semantic_id"])):
            raise ValueError(f"Invalid R16 schedule row {index}")
        ids.append(row["semantic_id"])
    if len(set(ids)) != len(ids) or _digest(ids) != SCHEDULE_HASHES[seed]:
        raise ValueError("R16 schedule order or digest changed")
    release = _release_json(seed_case)
    if release is not None:
        if (release.get("protocol") != PROTOCOL or release.get("revision") != R16_RELEASE_REVISION
                or release.get("model") != MODEL or release.get("git_sha") != R16_EXECUTION_SHA):
            raise ValueError("R16 release identity mismatch")
    return identity, config, schedule, _file_hash(identity_path)


def _receipt_hashes(seed_case: Path, schedule: list[dict], seed: int,
                    *, allow_partial: bool = False) -> tuple[list[dict], list[str]]:
    logs = seed_case / "logs"
    if not logs.is_dir() or logs.is_symlink():
        raise ValueError("Missing or redirected R16 logs directory")
    update_paths = [logs / f"update_{step:02d}.json" for step in range(1, UPDATES + 1)]
    group_paths = [logs / f"group_{index:03d}.json" for index in range(TOTAL_GROUPS)]
    if allow_partial:
        present_steps = []
        for step, path in enumerate(update_paths, 1):
            if path.exists():
                _regular(path)
                present_steps.append(step)
        if present_steps and (present_steps[0] != 1
                              or present_steps != list(range(1, present_steps[-1] + 1))):
            raise ValueError("R16 update history has a gap")
        update_paths = update_paths[:present_steps[-1] if present_steps else 0]
        group_paths = group_paths[:len(update_paths) * GROUPS_PER_UPDATE]
    else:
        for path in [*update_paths, *group_paths]:
            _regular(path)
    extras = [path.name for path in logs.iterdir() if path.is_file() and (
        path.name.startswith("update_") or path.name.startswith("group_"))
              and path.name not in {p.name for p in [*update_paths, *group_paths]}]
    if extras:
        raise ValueError(f"Unexpected R16 log files: {sorted(extras)}")

    updates: list[dict] = []
    update_hashes: list[str] = []
    previous_empty = 0
    for step, path in enumerate(update_paths, 1):
        update = _read(path)
        _finite(update, f"update_{step:02d}")
        if not isinstance(update, dict) or update.get("model") != MODEL \
                or update.get("seed") != seed or update.get("step") != step \
                or update.get("prompt_groups") != GROUPS_PER_UPDATE \
                or update.get("responses") != GROUPS_PER_UPDATE * RESPONSES_PER_GROUP:
            raise ValueError(f"R16 update {step} identity changed")
        groups = []
        for offset in range(GROUPS_PER_UPDATE):
            index = (step - 1) * GROUPS_PER_UPDATE + offset
            path_group = group_paths[index]
            group = _read(path_group)
            _validate_group(group, schedule[index % len(schedule)], seed, step, index)
            groups.append(group)
        expected_group_hashes = [_file_hash(group_paths[(step - 1) * GROUPS_PER_UPDATE + i])
                                 for i in range(GROUPS_PER_UPDATE)]
        if update.get("groups_sha256") != expected_group_hashes:
            raise ValueError(f"R16 group hash seal mismatch at update {step}")
        rewards = [reward for group in groups for reward in group["rewards"]]
        mixed = sum(len(set(group["rewards"])) > 1 for group in groups)
        correct = sum(rewards)
        valid_tokens = sum(group["valid_tokens"] for group in groups)
        collapsed = sum(len({item["token_sha256"] for item in group["outcomes"]}) == 1
                        for group in groups)
        expected = {
            "correct": correct,
            "positive_rate": correct / 64,
            "mixed_groups": mixed,
            "collapse_rate": collapsed / GROUPS_PER_UPDATE,
            "valid_tokens": valid_tokens,
            "mean_length": valid_tokens / 64,
            "q_sha256": _digest([group["q_sha256"] for group in groups]),
            "empty_streak": 0 if mixed else previous_empty + 1,
        }
        previous_empty = expected["empty_streak"]
        if previous_empty >= 4:
            raise ValueError(f"R16 four consecutive zero-advantage updates at step {step}")
        for key, value in expected.items():
            if update.get(key) != value:
                raise ValueError(f"R16 update {step} aggregate mismatch in {key}")
        arms = update.get("arms")
        if not isinstance(arms, dict) or set(arms) != {"A"}:
            raise ValueError(f"R16 update {step} arm receipt changed")
        arm = arms["A"]
        if (not isinstance(arm, dict) or type(arm.get("valid_tokens")) is not int
                or arm["valid_tokens"] != valid_tokens
                or type(arm.get("bf16_changes")) is not int or arm["bf16_changes"] < 0
                or not isinstance(arm.get("norm"), (int, float))
                or not isinstance(arm.get("delta_l2"), (int, float))
                or not math.isfinite(float(arm["norm"]))
                or not math.isfinite(float(arm["delta_l2"]))):
            raise ValueError(f"R16 update {step} numerical receipt changed")
        if mixed and (arm["norm"] <= 0 or arm["delta_l2"] <= 0):
            raise ValueError(f"R16 update {step} mixed batch has no update signal")
        if not mixed and (arm["norm"] != 0 or arm["delta_l2"] != 0 or arm["bf16_changes"] != 0):
            raise ValueError(f"R16 zero-advantage update changed parameters")
        updates.append(update)
        update_hashes.append(_file_hash(path))
    return updates, update_hashes


def _validate_group(group: Any, schedule_row: dict, seed: int, step: int, index: int) -> None:
    if not isinstance(group, dict):
        raise ValueError(f"Invalid R16 group {index}")
    if (group.get("step") != step or group.get("position") != index
            or group.get("semantic_id") != schedule_row["semantic_id"]):
        raise ValueError(f"R16 group {index} identity changed")
    if group.get("seeds") != _expected_keys(seed, schedule_row["semantic_id"]):
        raise ValueError(f"R16 group {index} random domain changed")
    outcomes = group.get("outcomes")
    if not isinstance(outcomes, list) or len(outcomes) != RESPONSES_PER_GROUP:
        raise ValueError(f"R16 group {index} response count changed")
    rewards = []
    lengths = []
    for item in outcomes:
        if not isinstance(item, dict):
            raise ValueError(f"R16 group {index} invalid outcome")
        reward = item.get("reward")
        if type(reward) is not int or reward not in (0, 1):
            raise ValueError(f"R16 group {index} invalid reward")
        rewards.append(reward)
        tokens = item.get("tokens")
        if (not isinstance(tokens, list) or not 1 <= len(tokens) <= 1024
                or any(type(token) is not int or not 0 <= token < VOCAB_SIZE for token in tokens)
                or not _hex(item.get("token_sha256")) or not _hex(item.get("q_sha256"))):
            raise ValueError(f"R16 group {index} invalid token or probability receipt")
        if item["token_sha256"] != _digest(tokens):
            raise ValueError(f"R16 group {index} token hash changed")
        if EOS in tokens[:-1] or (tokens[-1] != EOS and len(tokens) != 1024):
            raise ValueError(f"R16 group {index} EOS/truncation receipt changed")
        if item.get("truncated") != (tokens[-1] != EOS):
            raise ValueError(f"R16 group {index} truncation receipt changed")
        lengths.append(len(tokens))
    if group.get("rewards") != rewards or not _same_float_list(group.get("advantages"), _advantages(rewards)):
        raise ValueError(f"R16 group {index} reward or advantage receipt changed")
    if group.get("valid_tokens") != sum(lengths):
        raise ValueError(f"R16 group {index} token denominator changed")
    if group.get("q_sha256") != _digest([item["q_sha256"] for item in outcomes]):
        raise ValueError(f"R16 group {index} probability digest changed")
    if not isinstance(group.get("row_error"), (int, float)) or not math.isfinite(float(group["row_error"])) \
            or not 0 <= group["row_error"] <= 2e-6:
        raise ValueError(f"R16 group {index} probability normalization changed")
    normalization = group.get("normalization")
    streams = group.get("rng", {}).get("streams") if isinstance(group.get("rng"), dict) else None
    if not isinstance(normalization, list) or len(normalization) != 4 \
            or not isinstance(streams, list) or len(streams) != 4:
        raise ValueError(f"R16 group {index} microbatch receipt missing")
    keys = group["seeds"]
    for micro, (part, stream) in enumerate(zip(normalization, streams, strict=True)):
        pair = lengths[micro * 2:micro * 2 + 2]
        max_length = max(pair)
        if (not isinstance(part, dict) or part.get("lengths") != pair
                or part.get("shape") != [max_length, 2, VOCAB_SIZE]
                or not _hex(part.get("raw_sha256")) or not _hex(part.get("effective_sha256"))):
            raise ValueError(f"R16 group {index} normalization shape changed")
        for name in ("normalization_error", "rounding_error"):
            errors = part.get(name)
            if (not isinstance(errors, list) or len(errors) != max_length
                    or any(not isinstance(row, list) or len(row) != 2
                           or any(not isinstance(value, (int, float))
                                  or not math.isfinite(float(value)) or abs(float(value)) > 2e-6
                                  for value in row) for row in errors)):
                raise ValueError(f"R16 group {index} invalid {name}")
        if (not isinstance(stream, dict) or stream.get("seed") != keys[micro]
                or stream.get("device") != "npu:0"
                or stream.get("draws") != 16 * ((max_length + 15) // 16)
                or not isinstance(stream.get("start"), str) or not isinstance(stream.get("end"), str)
                or stream["start"] == stream["end"]
                or re.fullmatch(r"(?:[0-9a-f]{2})+", stream["start"]) is None
                or re.fullmatch(r"(?:[0-9a-f]{2})+", stream["end"]) is None):
            raise ValueError(f"R16 group {index} RNG stream changed")


def _validate_checkpoint_receipt(seed_case: Path, step: int, identity: str,
                                 update_hashes: list[str]) -> tuple[Path, str, dict]:
    receipt_path = seed_case / f"checkpoint_{step:02d}.json"
    _regular(receipt_path)
    receipt = _read(receipt_path)
    if not isinstance(receipt, dict) or set(receipt) != {"A"} or not isinstance(receipt["A"], dict):
        raise ValueError(f"Invalid R16 checkpoint receipt at step {step}")
    entry = receipt["A"]
    expected_metadata = dict(identity=identity, step=step, arm="A", traces=update_hashes[:step])
    if entry.get("metadata") != expected_metadata:
        raise ValueError(f"R16 checkpoint {step} identity or history mismatch")
    expected_path = f"checkpoints/step_{step:02d}_A.pt"
    candidate = _safe_child(seed_case, entry.get("path", ""), expected=expected_path)
    checkpoint_dir = seed_case / "checkpoints"
    expected_payloads = {f"step_{item:02d}_A.pt" for item in CHECKPOINT_STEPS}
    extras = sorted(path.name for path in checkpoint_dir.iterdir()
                    if path.name not in expected_payloads)
    if extras:
        raise ValueError(f"Unexpected R16 checkpoint payloads: {extras}")
    checksum = _file_hash(candidate)
    if entry.get("sha256") != checksum or not _hex(entry.get("bf16")):
        raise ValueError(f"R16 checkpoint {step} SHA-256 or BF16 receipt mismatch")
    return candidate, checksum, entry


def _validate_recovery(seed_case: Path, identity: str, update_hashes: list[str]) -> dict:
    recovery_path = seed_case / "recovery_step_01.json"
    restart_path = seed_case / "restart_receipt.json"
    replay_path = seed_case / "replay_step_01.json"
    for path in (recovery_path, restart_path, replay_path):
        _regular(path)
    recovery = _read(recovery_path)
    entry = recovery.get("A") if isinstance(recovery, dict) else None
    expected_metadata = dict(identity=identity, step=1, arm="A", traces=update_hashes[:1])
    if (not isinstance(entry, dict) or entry.get("metadata") != expected_metadata
            or entry.get("path") != "recovery/step_01_A.pt" or not _hex(entry.get("bf16"))):
        raise ValueError("R16 recovery receipt identity or history mismatch")
    candidate = _safe_child(seed_case, entry["path"], expected="recovery/step_01_A.pt")
    if entry.get("sha256") != _file_hash(candidate):
        raise ValueError("R16 recovery checkpoint SHA-256 mismatch")
    if _read(restart_path) != {"fresh_process": True, "step": 1}:
        raise ValueError("R16 forced restart receipt missing")
    if _read(replay_path) != {"groups": 8, "replayed": True, "step": 1}:
        raise ValueError("R16 first-step replay receipt missing")
    for path in seed_case.glob("replay_step_*.json"):
        value = _read(path)
        if (not isinstance(value, dict) or type(value.get("step")) is not int
                or not 1 <= value["step"] <= UPDATES or value.get("groups") != 8
                or value.get("replayed") is not True):
            raise ValueError(f"Invalid R16 replay receipt: {path.name}")
    return {"recovery": True, "restart": True, "replay": True}


def _audit_case(case: Path, seed: int) -> dict:
    seed_case = _seed_case(case, seed)
    identity, config, schedule, identity_file_sha = _load_identity(seed_case, seed)
    release = _release_json(seed_case)
    updates, update_hashes = _receipt_hashes(seed_case, schedule, seed)
    recovery = _validate_recovery(seed_case, identity["identity"], update_hashes)
    checkpoints = {}
    for step in CHECKPOINT_STEPS:
        candidate, checksum, entry = _validate_checkpoint_receipt(
            seed_case, step, identity["identity"], update_hashes)
        checkpoints[str(step)] = {"path": str(candidate), "sha256": checksum,
                                  "bf16": entry["bf16"]}
    complete_path = seed_case / "complete.json"
    _regular(complete_path)
    complete = _read(complete_path)
    if complete != {"protocol": PROTOCOL, "seed": seed, "steps": UPDATES,
                    "identity": identity["identity"]}:
        raise ValueError("R16 complete receipt missing or changed")
    rewards = [reward for update in updates for group_index in range(GROUPS_PER_UPDATE)
               for reward in _read(seed_case / "logs" /
                                   f"group_{(update['step'] - 1) * GROUPS_PER_UPDATE + group_index:03d}.json")["rewards"]]
    mixed_groups = sum(update["mixed_groups"] for update in updates)
    return {
        "protocol": PROTOCOL,
        "model": MODEL,
        "seed": seed,
        "status": "COMPLETE",
        "complete": True,
        "identity_sha256": identity_file_sha,
        "identity": identity["identity"],
        "execution_sha256": config["execution_sha256"],
        "release_revision": release.get("revision") if release else R16_RELEASE_REVISION,
        "schedule": {"count": len(schedule), "sha256": _digest([row["semantic_id"] for row in schedule])},
        "steps": UPDATES,
        "groups": TOTAL_GROUPS,
        "responses": len(rewards),
        "correct": sum(rewards),
        "positive_rate": sum(rewards) / len(rewards),
        "mixed_groups": mixed_groups,
        "empty_streak_final": updates[-1]["empty_streak"],
        "valid_tokens": sum(update["valid_tokens"] for update in updates),
        "checkpoints": checkpoints,
        "recovery": recovery,
        "nonfinite": False,
    }


def select_r16_a32(case: Path, seed: int) -> tuple[Path, str]:
    """Return the committed R16 A32 path and its SHA-256 after static audit."""
    seed_case = _seed_case(case, seed)
    identity, _config, schedule, _identity_file_sha = _load_identity(seed_case, seed)
    _updates, update_hashes = _receipt_hashes(seed_case, schedule, seed)
    _validate_recovery(seed_case, identity["identity"], update_hashes)
    candidate, checksum, _entry = _validate_checkpoint_receipt(
        seed_case, 32, identity["identity"], update_hashes)
    complete_path = seed_case / "complete.json"
    _regular(complete_path)
    complete = _read(complete_path)
    if complete != {"protocol": PROTOCOL, "seed": seed, "steps": UPDATES,
                    "identity": identity["identity"]}:
        raise ValueError("R16 A32 requires an exact complete receipt")
    return candidate, checksum


def _find_policy_module(seed_case: Path):
    existing = sys.modules.get("policy")
    if existing is not None and callable(getattr(existing, "load", None)):
        return existing
    paths = []
    for value in (
        os.environ.get("GSC_R16_RELEASE_CODE"),
        os.environ.get("R16_RELEASE_CODE"),
        os.environ.get("GSC_R16_UPSTREAM_CODE"),
        str(seed_case.parent / "release" / "code"),
        str(seed_case.parent / "code"),
    ):
        if value:
            paths.append(Path(value))
    for folder in paths:
        if (folder / "policy.py").is_file() and str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    try:
        module = importlib.import_module("policy")
    except ImportError as error:
        raise RuntimeError("R16 model loader requires the pinned policy module") from error
    if not callable(getattr(module, "load", None)):
        raise RuntimeError("Pinned policy module has no load() entry point")
    return module


def _tensor_digest(parameters: dict, torch) -> str:
    digest = hashlib.sha256()
    for name, value in parameters.items():
        digest.update(name.encode())
        raw = value.detach().to(device="cpu", dtype=torch.bfloat16).contiguous().view(torch.uint8).numpy()
        digest.update(memoryview(raw).cast("B"))
    return digest.hexdigest()


def _validate_payload(payload: Any, entry: dict, checksum: str, torch) -> dict:
    if (not isinstance(payload, dict) or set(payload) != {"master", "optimizer", "metadata"}
            or payload["metadata"] != entry["metadata"]):
        raise ValueError("R16 A32 payload metadata changed")
    master = payload["master"]
    if not isinstance(master, dict) or not master:
        raise ValueError("R16 A32 checkpoint lacks FP32 master parameters")
    count = 0
    for name, value in master.items():
        if (not isinstance(name, str) or not name or not isinstance(value, torch.Tensor)
                or value.dtype != torch.float32 or value.device.type != "cpu"
                or value.layout != torch.strided or not value.is_contiguous()
                or not torch.isfinite(value).all().item()):
            raise ValueError(f"Invalid R16 FP32 master parameter: {name}")
        count += value.numel()
    if count != PARAMETERS:
        raise ValueError(f"R16 parameter count mismatch: {count} != {PARAMETERS}")
    optimizer = payload["optimizer"]
    if (not isinstance(optimizer, dict) or optimizer.get("state") != {}
            or not isinstance(optimizer.get("param_groups"), list)
            or len(optimizer["param_groups"]) != 1):
        raise ValueError("R16 optimizer state is not stateless SGD")
    group = optimizer["param_groups"][0]
    expected = {"lr": 0.01, "momentum": 0, "weight_decay": 0, "nesterov": False}
    if any(group.get(key) != value for key, value in expected.items()):
        raise ValueError("R16 optimizer configuration changed")
    params = group.get("params")
    if params != list(range(len(master))):
        raise ValueError("R16 optimizer parameter order changed")
    if _tensor_digest(master, torch) != entry["bf16"]:
        raise ValueError("R16 BF16 projection digest changed")
    return master


def load_r16_learner(case: Path, seed: int, device):
    """Load the committed FP32 master into a BF16 Qwen3 learner."""
    import torch

    candidate, checksum = select_r16_a32(case, seed)
    seed_case = _seed_case(case, seed)
    entry = _read(seed_case / "checkpoint_32.json")["A"]
    payload = torch.load(candidate, map_location="cpu", weights_only=True, mmap=True)
    master = _validate_payload(payload, entry, checksum, torch)
    policy = _find_policy_module(seed_case)
    device_index = int(device.index) if isinstance(device, torch.device) and device.index is not None else int(device)
    if hasattr(torch, "npu") and callable(getattr(torch.npu, "set_device", None)):
        torch.npu.set_device(device_index)
    model = policy.load(MODEL, device_index, learner=True)
    model.eval()
    model.requires_grad_(True)
    named = dict(model.named_parameters())
    if list(named) != list(master) or len(named) != 310:
        raise ValueError("R16 model parameter layout differs from the FP32 master")
    if sum(parameter.numel() for parameter in named.values()) != PARAMETERS:
        raise ValueError("R16 learner parameter count mismatch")
    with torch.no_grad():
        for name, parameter in named.items():
            value = master[name]
            if parameter.dtype != torch.bfloat16 or parameter.shape != value.shape:
                raise ValueError(f"R16 learner dtype or shape mismatch: {name}")
            parameter.copy_(value)
    if _tensor_digest(named, torch) != entry["bf16"]:
        raise ValueError("R16 loaded BF16 learner differs from receipt")
    return model, checksum, candidate


def audit_r16(case: Path, seed: int) -> dict:
    """Return a JSON-serializable R16 training summary, retaining failure facts."""
    try:
        return _audit_case(case, seed)
    except Exception as error:
        # A real interrupted R16 case has a valid contiguous prefix but lacks
        # later updates and A32 receipts.  Preserve that fact as PARTIAL while
        # retaining FAILED for malformed evidence in the prefix.
        try:
            partial = _audit_partial(case, seed)
            return partial
        except Exception:
            pass
        try:
            seed_case = _seed_case(case, seed)
        except Exception:
            seed_case = Path(case)
        errors = [f"{type(error).__name__}: {error}"]
        try:
            identity, _config, schedule, _ = _load_identity(seed_case, seed)
            updates, update_hashes = _receipt_hashes(seed_case, schedule, seed,
                                                     allow_partial=True)
            if (seed_case / "recovery_step_01.json").is_file():
                try:
                    _validate_recovery(seed_case, identity["identity"], update_hashes)
                except Exception as recovery_error:
                    errors.append(f"{type(recovery_error).__name__}: {recovery_error}")
            if len(updates) < UPDATES:
                errors.append(f"ValueError: Missing R16 updates {len(updates)}/{UPDATES}")
        except Exception as detail_error:
            if str(detail_error) not in errors[0]:
                errors.append(f"{type(detail_error).__name__}: {detail_error}")
        summary = {
            "protocol": PROTOCOL,
            "model": MODEL,
            "seed": seed,
            "status": "FAILED" if isinstance(error, (ValueError, RuntimeError)) else "BLOCKED",
            "complete": False,
            "errors": errors,
            "steps_present": len(list((seed_case / "logs").glob("update_[0-9][0-9].json")))
            if (seed_case / "logs").is_dir() else 0,
            "groups_present": len(list((seed_case / "logs").glob("group_[0-9][0-9][0-9].json")))
            if (seed_case / "logs").is_dir() else 0,
            "checkpoints_present": sorted(path.stem.removeprefix("checkpoint_")
                                           for path in seed_case.glob("checkpoint_[0-9][0-9].json")),
        }
        return summary


def _audit_partial(case: Path, seed: int) -> dict:
    seed_case = _seed_case(case, seed)
    identity, config, schedule, identity_file_sha = _load_identity(seed_case, seed)
    updates, update_hashes = _receipt_hashes(seed_case, schedule, seed, allow_partial=True)
    if not updates:
        raise ValueError("No R16 update receipt")
    steps = len(updates)
    recovery = {"recovery": False, "restart": False, "replay": False}
    if all((seed_case / name).is_file() for name in
           ("recovery_step_01.json", "restart_receipt.json", "replay_step_01.json")):
        recovery = _validate_recovery(seed_case, identity["identity"], update_hashes)
    checkpoints = {}
    for step in CHECKPOINT_STEPS:
        receipt = seed_case / f"checkpoint_{step:02d}.json"
        if receipt.exists():
            if step > steps:
                raise ValueError(f"Checkpoint {step} exceeds recorded training steps")
            candidate, checksum, entry = _validate_checkpoint_receipt(
                seed_case, step, identity["identity"], update_hashes)
            checkpoints[str(step)] = {"path": str(candidate), "sha256": checksum,
                                      "bf16": entry["bf16"]}
    if (seed_case / "complete.json").exists():
        raise ValueError("Complete receipt exists for an incomplete R16 history")
    rewards = [reward for update in updates for group_index in range(GROUPS_PER_UPDATE)
               for reward in _read(seed_case / "logs" /
                                   f"group_{(update['step'] - 1) * GROUPS_PER_UPDATE + group_index:03d}.json")["rewards"]]
    return {
        "protocol": PROTOCOL,
        "model": MODEL,
        "seed": seed,
        "status": "PARTIAL",
        "complete": False,
        "identity_sha256": identity_file_sha,
        "identity": identity["identity"],
        "execution_sha256": config["execution_sha256"],
        "schedule": {"count": len(schedule), "sha256": _digest([row["semantic_id"] for row in schedule])},
        "steps": steps,
        "groups": steps * GROUPS_PER_UPDATE,
        "responses": len(rewards),
        "correct": sum(rewards),
        "positive_rate": sum(rewards) / len(rewards),
        "mixed_groups": sum(update["mixed_groups"] for update in updates),
        "empty_streak_final": updates[-1]["empty_streak"],
        "valid_tokens": sum(update["valid_tokens"] for update in updates),
        "checkpoints": checkpoints,
        "recovery": recovery,
        "nonfinite": False,
        "missing": {
            "updates": list(range(steps + 1, UPDATES + 1)),
            "checkpoints": [str(step) for step in CHECKPOINT_STEPS if str(step) not in checkpoints],
            "complete": True,
        },
    }

