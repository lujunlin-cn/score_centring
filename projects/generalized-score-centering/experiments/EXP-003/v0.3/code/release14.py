"""Build a sealed A32 release or check it on the machine that will run it.

Use Python -B for both commands. A single release digest binds the first-seed
gate and all three platform launches. Run records belong outside the release.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path, PurePosixPath
import platform
import re


PROTOCOL = "EXP-003/v0.3"
MODEL = "Qwen3-14B"
MODEL_REVISION = "40c069824f4251a91eefaf281ebe4c544efd3e18"
SEEDS = (2026121401, 2026121402, 2026121403)
BASE_RELEASE = Path("/root/work/hajimi2026/releases/gsc11-six-6486504be6")
BASE_RELEASE_SHA256 = "76c83fe4c2c66cd63b2e502e386a20fb8db2878e26f2975152e3e61788527c4e"
MODEL_PATH = "/root/work/filestorage/models/Qwen3-14B"
IMAGE = "rlinfra:V4"
DEFAULT_RUNTIME = {
    "python": "3.12.13",
    "packages": {
        "torch": "2.10.0+cpu",
        "torch-npu": "2.10.0",
        "transformers": "5.5.4",
        "numpy": "1.26.4",
        "verl": "0.9.1",
        "safetensors": "0.8.0",
    },
}
PROTOCOL_FILES = ("protocol_freeze.md", "seed_manifest.json", "input_bindings.json")
CODE_FILES = (
    "long14.py", "stage14.py", "layer14.py", "sampler14.py", "probe.py", "chain14.py", "parity14.py",
    "fast_learner.py", "kv_five.py", "learner_state.py", "model_layout.py",
    "checkpoints.py", "policy_storage.py", "state14.py", "inputs14.py", "release14.py",
    "question_table.json", "qwen3_14b_pins.json", "launch_long14.sh", "linked_sampling.py",
)
COMMAND = (
    "bash code/launch_long14.sh --release-sha <SHA256> --seed <SEED> "
    "--run-id run-001 --root /root/work/filestorage/ckpt/exp003-v03-14b"
)
TRAINING = {
    "protocol": PROTOCOL,
    "model_revision": MODEL_REVISION,
    "seeds": list(SEEDS),
    "training_arm": "A",
    "updates_per_seed": 32,
    "prompt_groups_per_update": 8,
    "group_size": 8,
    "groups_per_seed": 256,
    "responses_per_seed": 2048,
    "checkpoint_updates": [8, 16, 24, 32],
}
OPTIMIZER = {"type": "SGD", "lr": 0.01, "momentum": 0.0, "weight_decay": 0.0}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":"), allow_nan=False) + "\n").encode()


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def read_json(path: Path) -> dict:
    item = json.loads(path.read_bytes(), object_pairs_hook=_unique_fields)
    if not isinstance(item, dict):
        raise ValueError(f"Expected a JSON object at {path}")
    return item


def _directory(path: Path) -> None:
    if not path.is_dir() or path.is_symlink():
        raise ValueError(f"Missing or redirected directory: {path}")


def _file_hashes(root: Path, members) -> dict[str, str]:
    _directory(root)
    hashes = {}
    for name in members:
        relative = PurePosixPath(name)
        if (not relative.parts or relative.is_absolute() or ".." in relative.parts
                or "\\" in name or ":" in name or relative.as_posix() != name):
            raise ValueError(f"Invalid release member path: {name}")
        path = root / relative
        if (not path.is_file() or path.is_symlink()
                or path.resolve() != root.resolve() / relative):
            raise ValueError(f"Missing or redirected release member: {name}")
        hashes[name] = sha256(path)
    return hashes


def verify_base(base: Path | None = None) -> dict:
    base = BASE_RELEASE if base is None else base
    actual = _file_hashes(base, ["release.json"])["release.json"]
    if actual != BASE_RELEASE_SHA256:
        raise ValueError(f"Upstream release SHA mismatch: {actual}")
    manifest = read_json(base / "release.json")
    files = manifest.get("files")
    if manifest.get("protocol") != "EXP-002/v1.1" or not isinstance(files, dict):
        raise ValueError("Unexpected upstream release")
    code = base / "code"
    _directory(code)
    observed = {p.relative_to(base).as_posix() for p in code.rglob("*.py")}
    expected = {name for name in files if name.startswith("code/") and name.endswith(".py")}
    if "code/runtime11.py" not in expected or expected != observed:
        raise ValueError("Upstream Python module set changed")
    if any(p.is_symlink() for p in code.rglob("*")) or _file_hashes(base, files) != files:
        raise ValueError("Upstream file mismatch")
    return {"release_sha256": actual, "manifest": manifest}


def verify_runtime() -> dict:
    observed = {
        "python": platform.python_version(),
        "packages": {name: importlib.metadata.version(name) for name in DEFAULT_RUNTIME["packages"]},
    }
    if observed != DEFAULT_RUNTIME:
        raise ValueError(f"rlinfra V4 runtime mismatch: {observed}")
    return observed


def _check_inputs(root: Path) -> dict:
    protocol = (root / "protocol_freeze.md").read_text(encoding="utf-8")
    if not re.search(r"EXP-003[ /]v0\.3\b", protocol) or MODEL_PATH not in protocol:
        raise ValueError("Protocol does not bind the Qwen3-14B release")
    seeds = read_json(root / "seed_manifest.json")
    if any(seeds.get(k) != v for k, v in TRAINING.items()):
        raise ValueError("Seed manifest changed")
    optimizer = seeds.get("optimizer")
    if not isinstance(optimizer, dict) or any(optimizer.get(k) != v for k, v in OPTIMIZER.items()):
        raise ValueError("SGD settings changed")

    bindings = read_json(root / "input_bindings.json")
    table = read_json(root / "code" / "question_table.json")["seeds"]
    if set(bindings) != {str(seed) for seed in SEEDS} or set(table) != set(bindings):
        raise ValueError("Expected exactly three per-seed input bindings")
    shared = ("model_sha256", "tokenizer_sha256", "data_sha256")
    for seed in SEEDS:
        item = bindings[str(seed)]
        if (not isinstance(item, dict) or item.get("seed") != seed
                or item.get("protocol") != PROTOCOL or item.get("model_revision") != MODEL_REVISION):
            raise ValueError(f"Input identity changed for seed {seed}")
        for name in (*shared, "schedule_sha256", "prompt_sha256"):
            if not isinstance(item.get(name), str) or not re.fullmatch("[0-9a-f]{64}", item[name]):
                raise ValueError(f"Invalid {name} for seed {seed}")
        if item["schedule_sha256"] != table[str(seed)]["ids_sha256"]:
            raise ValueError(f"Schedule binding changed for seed {seed}")
        if any(item[name] != bindings[str(SEEDS[0])][name] for name in shared):
            raise ValueError(f"Model, tokenizer or data mismatch across seeds at {seed}")
    return bindings


def _manifest(root: Path, git_sha: str, base: Path | None) -> dict:
    if (not isinstance(git_sha, str) or not re.fullmatch("[0-9a-f]{40}", git_sha)
            or git_sha == "0" * 40):
        raise ValueError("git_sha must be a nonzero 40-character lowercase SHA-1")
    protocol_files = _file_hashes(root, PROTOCOL_FILES)
    code_files = _file_hashes(root / "code", CODE_FILES)
    bindings = _check_inputs(root)
    upstream = verify_base(base)
    return {
        **TRAINING,
        "model": MODEL,
        "model_path": MODEL_PATH,
        "groups_per_update": TRAINING["prompt_groups_per_update"],
        "optimizer": OPTIMIZER,
        "topology": {"instances": 1, "cards_per_instance": 2,
                     "sampler_logical_device": 0, "learner_logical_device": 1,
                     "platform_tasks": 3},
        "image": IMAGE,
        "runtime": verify_runtime(),
        "git_sha": git_sha,
        "upstream_release_sha256": upstream["release_sha256"],
        "upstream_files": upstream["manifest"]["files"],
        "protocol_files": protocol_files,
        "code_files": code_files,
        "input_bindings": bindings,
        "command": COMMAND,
        "gate_command": COMMAND + " --gate",
        "priority": "high",
        "resume": {"enabled": True, "max_retries": 20,
                   "checkpoints": TRAINING["checkpoint_updates"], "fresh_process_replay": True},
    }


def build_manifest(source: Path, output: Path, *, git_sha: str,
                   runtime: dict | None = None, base_release: Path | None = None) -> dict:
    """Write into a new directory. A partial copy has no release.json seal."""
    if runtime is not None and runtime != DEFAULT_RUNTIME:
        raise ValueError("Unexpected requested runtime")
    manifest = _manifest(source, git_sha, base_release)
    output.mkdir(parents=True, exist_ok=False)
    (output / "code").mkdir()
    for directory, members in (("", manifest["protocol_files"]), ("code", manifest["code_files"])):
        for name, checksum in members.items():
            data = (source / directory / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != checksum:
                raise ValueError(f"Source changed during build: {name}")
            with (output / directory / name).open("xb") as stream:
                stream.write(data)
    with (output / "release.json").open("xb") as stream:
        stream.write(canonical(manifest))
    return manifest


def validate_release(release: Path, *, expected_sha256: str,
                     base_release: Path | None = None) -> dict:
    """Reconstruct all bindings from the installed files and live runtime."""
    actual = _file_hashes(release, ["release.json"])["release.json"]
    if actual != expected_sha256:
        raise ValueError("Release manifest SHA mismatch")
    if {p.name for p in release.iterdir()} != {*PROTOCOL_FILES, "code", "release.json"}:
        raise ValueError("Unexpected release root members")
    code = release / "code"
    _directory(code)
    if {p.name for p in code.iterdir()} != set(CODE_FILES):
        raise ValueError("Unexpected release code members")
    manifest = read_json(release / "release.json")
    expected = _manifest(release, manifest.get("git_sha"), base_release)
    if canonical(expected) != canonical(manifest):
        raise ValueError("Release member or execution binding mismatch")
    return {"release_sha256": actual, "manifest": manifest}


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create")
    create.add_argument("--source", type=Path, required=True)
    create.add_argument("--output", type=Path, required=True)
    create.add_argument("--git-sha", required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--release", type=Path, required=True)
    verify.add_argument("--expected-sha256", required=True)
    args = parser.parse_args()
    if args.command == "create":
        result = build_manifest(args.source, args.output, git_sha=args.git_sha)
        print(json.dumps({"release": str(args.output / "release.json"),
                          "release_sha256": sha256(args.output / "release.json"),
                          "code_files": len(result["code_files"])}, sort_keys=True))
    else:
        result = validate_release(args.release, expected_sha256=args.expected_sha256)
        print(json.dumps({"release_sha256": result["release_sha256"],
                          "git_sha": result["manifest"]["git_sha"],
                          "runtime": result["manifest"]["runtime"]}, sort_keys=True))


if __name__ == "__main__":
    main()
