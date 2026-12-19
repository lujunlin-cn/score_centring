"""Controller for the v1.5 Qwen3-1.7B fixed-trajectory confirmation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any
from uuid import uuid4

import numpy as np

from checkpoint17 import select_r16_a32
from diag17 import METHODS, PARAMETERS, encode_parts, run_group

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import stats17

MODEL = "Qwen3-1.7B"
SEEDS = (2026121401, 2026121402, 2026121403)
PAIRS = ("0,1", "2,3", "4,5")
GROUPS_PER_SEED = 48
RESPONSES_PER_GROUP = 8
PHASE = "confirmation"
MANIFEST_DIGEST = "2648d035ab94ec32118fefab0c2fc38ce8a819e55d525f98fcf53928008920c4"
DEADLINE = 1797681572


def digest(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish(path: Path, value: Any) -> None:
    raw = (json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False) + "\n").encode()
    publish_bytes(path, raw)


def publish_bytes(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Conflicting receipt: {path}")
        return
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != raw:
                raise ValueError(f"Conflicting receipt: {path}")
    finally:
        temporary.unlink(missing_ok=True)


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def load_confirmation_manifest(path: Path) -> dict:
    manifest = read(path)
    if manifest.get("protocol") != "EXP-002/v1.5":
        raise ValueError("Wrong confirmation protocol")
    if manifest.get("interval") != [761, 905] or manifest.get("count") != 144:
        raise ValueError("Wrong confirmation interval")
    questions = manifest.get("questions")
    if not isinstance(questions, list) or len(questions) != 144:
        raise ValueError("Confirmation question count changed")
    if [row.get("index") for row in questions] != list(range(761, 905)):
        raise ValueError("Confirmation order changed")
    ids = [row.get("semantic_id") for row in questions]
    if any(not isinstance(value, str) or len(value) != 64 for value in ids):
        raise ValueError("Invalid semantic ID")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate confirmation semantic ID")
    expected = "2f50ff8ff2ac23d018f2bf171aaf3d05d2d3a07a2967858ebfd332ff879bae41"
    if digest(ids) != expected or manifest.get("semantic_ids_sha256") != expected:
        raise ValueError("Confirmation ID digest changed")
    if digest(manifest) != MANIFEST_DIGEST:
        raise ValueError("Confirmation data changed")
    return manifest


def seed_questions(manifest: dict, seed: int) -> list[dict]:
    if seed not in SEEDS:
        raise ValueError(f"Unknown seed {seed}")
    slot = SEEDS.index(seed)
    questions = manifest["questions"][slot * GROUPS_PER_SEED:(slot + 1) * GROUPS_PER_SEED]
    if len(questions) != GROUPS_PER_SEED:
        raise ValueError("Missing per-seed confirmation questions")
    return [dict(row, split="author_test", split_index=row["index"], interface="tags")
            for row in questions]


def seed_pair(seed: int) -> str:
    try:
        return PAIRS[SEEDS.index(seed)]
    except ValueError as error:
        raise ValueError(f"Unknown seed {seed}") from error


def zero_gram() -> list[list[float]]:
    return np.zeros((len(METHODS), len(METHODS)), dtype=np.float64).tolist()


def auxiliary_key(seed: int, question: dict, trace: dict) -> str:
    """Extend the frozen v1.3 domain to the independent confirmation phase."""
    index = question["split_index"]
    start = 761 + GROUPS_PER_SEED * SEEDS.index(seed)
    if question["split"] != "author_test" or not start <= index < start + GROUPS_PER_SEED:
        raise ValueError("Wrong confirmation split or seed")
    material = f"EXP-002/v1.3/key/{PHASE}/{seed}/{index}/{question['semantic_id']}"
    group_key = hashlib.sha256(material.encode("utf-8")).hexdigest()
    return digest([group_key, digest(trace)])


def save_packets(folder: Path, pairs: list, lengths: list[int]) -> dict:
    """Persist both packet replicas before any learner backward is started."""
    payload_root = folder / "packets"
    payload_root.mkdir(parents=True, exist_ok=True)
    receipt = {"lengths": lengths, "pairs": []}
    for index, pair in enumerate(pairs):
        pair_root = payload_root / f"pair_{index}"
        pair_root.mkdir(parents=True, exist_ok=True)
        wires = {}
        for label, payload in sorted(pair.wire.items()):
            path = pair_root / f"{label.replace('.', '_')}.bin"
            publish_bytes(path, payload)
            wires[label] = {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
        receipt["pairs"].append({"audit": pair.audit, "wire": wires})
    publish(folder / "packets.json", receipt)
    return receipt


def packet_receipt_matches(folder: Path, pairs: list, lengths: list[int]) -> bool:
    receipt = read(folder / "packets.json")
    if receipt["lengths"] != lengths or len(receipt["pairs"]) != len(pairs):
        return False
    for index, pair in enumerate(pairs):
        pair_receipt = receipt["pairs"][index]["wire"]
        if receipt["pairs"][index]["audit"] != pair.audit or pair_receipt.keys() != pair.wire.keys():
            return False
        for label, payload in pair.wire.items():
            expected = pair_receipt[label]
            if expected != {"bytes": len(payload),
                            "sha256": hashlib.sha256(payload).hexdigest()}:
                return False
            stored = folder / "packets" / f"pair_{index}" / f"{label.replace('.', '_')}.bin"
            if not stored.is_file() or stored.read_bytes() != payload:
                return False
    return True


def validate_group(path: Path) -> dict:
    value = read(path)
    stats17.validate_row(value)
    return value


def render_prompt(tokenizer, question: dict) -> list[int]:
    from interfaces import messages
    chat = messages("D", question)
    return tokenizer.apply_chat_template(chat, tokenize=True, enable_thinking=False,
                                         add_generation_prompt=True, return_dict=False)


def load_a32_learner(checkpoint: Path, seed: int, device: int):
    import torch
    import torch_npu  # noqa: F401
    from policy import load
    from recovery_gate import tensor_digest

    candidate, checksum, entry = select_r16_a32(checkpoint, seed)
    torch.npu.set_device(device)
    model = load(MODEL, device, learner=True)
    model.eval()
    model.requires_grad_(True)
    payload = torch.load(candidate, map_location="cpu", weights_only=True, mmap=True)
    if entry["sha256"] != checksum or payload["metadata"] != entry["metadata"]:
        raise ValueError("A32 checkpoint metadata changed")
    state = payload["master"]
    if not isinstance(state, dict):
        raise ValueError("Unsupported A32 checkpoint payload")
    names = dict(model.named_parameters())
    if set(state) != set(names):
        raise ValueError("A32 checkpoint parameter names differ")
    with torch.no_grad():
        for name, parameter in names.items():
            value = state[name]
            if (value.shape != parameter.shape or value.dtype != torch.float32
                    or parameter.dtype != torch.bfloat16 or not torch.isfinite(value).all()):
                raise ValueError(f"Invalid A32 parameter {name}")
            parameter.copy_(value)
    if sum(value.numel() for value in names.values()) != PARAMETERS:
        raise ValueError("Unexpected Qwen3-1.7B parameter count")
    if tensor_digest(names) != entry["bf16"]:
        raise ValueError("A32 BF16 projection changed")
    return model, checksum, candidate


def summarize(seed: int, rows: list[dict], checkpoint_sha256: str) -> dict:
    rewards = [reward for row in rows for reward in row["rewards"]]
    return {
        "protocol": "EXP-002/v1.5", "model": MODEL, "seed": seed,
        "groups": len(rows), "responses": len(rewards),
        "correct": sum(rewards),
        "mixed_groups": sum(len(set(row["rewards"])) > 1 for row in rows),
        "valid_tokens": sum(row["valid_tokens"] for row in rows),
        "checkpoint_sha256": checkpoint_sha256, "labels": list(METHODS),
    }


def run_seed(seed: int, manifest_path: Path, output: Path, release: Path,
             checkpoint: Path, deadline: float | None = None) -> dict:
    manifest = load_confirmation_manifest(manifest_path)
    pair = seed_pair(seed)
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != pair:
        raise RuntimeError(f"Expected logical pair {pair}")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    if str(release) not in sys.path:
        sys.path.insert(0, str(release))
    import torch
    import torch_npu  # noqa: F401
    from policy import load
    from runtime11 import draw
    from transformers import AutoTokenizer

    data_root = Path(os.environ.get("EXP002_DATA", "/root/work/filestorage/datasets/exp002-countdown-v0.6"))
    os.chdir(data_root)
    weights = read(data_root / "data" / "weights.json")[MODEL]
    tokenizer = AutoTokenizer.from_pretrained(weights["path"], local_files_only=True)
    valid = set(tokenizer.get_vocab().values())
    sampler = load(MODEL, 0, learner=False)
    learner, checkpoint_sha256, checkpoint_file = load_a32_learner(release, checkpoint, 1)
    seed_dir = output / str(seed)
    seed_dir.mkdir(parents=True, exist_ok=True)
    identity = {"protocol": "EXP-002/v1.5", "seed": seed, "pair": pair,
                "manifest_sha256": file_hash(manifest_path),
                "checkpoint_sha256": checkpoint_sha256,
                "checkpoint_file": str(checkpoint_file), "labels": list(METHODS)}
    publish(seed_dir / "identity.json", identity)
    rows = []
    for group, question in enumerate(seed_questions(manifest, seed)):
        if deadline is not None and time.time() >= deadline:
            raise TimeoutError("Confirmation deadline reached")
        group_started = time.perf_counter()
        prompt = render_prompt(tokenizer, question)
        sampled_started = time.perf_counter()
        trace, parts = draw(sampler, tokenizer, valid, question, prompt, seed, "probe")
        sample_s = time.perf_counter() - sampled_started
        trace_digest = digest(trace)
        publish(seed_dir / f"trace_{group:03d}.json", trace)
        if len(trace["outcomes"]) != RESPONSES_PER_GROUP:
            raise ValueError("Wrong response group size")
        group_path = seed_dir / f"group_{group:03d}.json"
        if group_path.exists():
            existing = validate_group(group_path)
            if existing["trace_sha256"] != trace_digest:
                raise ValueError("Replayed behavior trace changed")
            if not (seed_dir / f"group_{group:03d}" / "packets.json").is_file():
                raise ValueError("Missing committed packet receipt")
            rows.append(existing)
            del parts
            continue
        key = auxiliary_key(seed, question, trace)
        from diag17 import encode_parts
        pairs, lengths = encode_parts(parts, trace, key)
        serialization_started = time.perf_counter()
        packets = save_packets(seed_dir / f"group_{group:03d}", pairs, lengths)
        serialization_s = time.perf_counter() - serialization_started
        factors = [
            (reward - sum(trace["rewards"]) / RESPONSES_PER_GROUP) / 7
            for reward in trace["rewards"]
        ]
        gram_s = 0.0
        if len(set(trace["rewards"])) > 1:
            result = run_group(learner, prompt, parts, trace, key)
            gram = result["gram"]
            factors = result["coefficients"]
            gram_s = result.get("gram_s", 0.0)
        else:
            gram = zero_gram()
        from diag17 import encode_parts
        replay_pairs, replay_lengths = encode_parts(parts, trace, key)
        if replay_lengths != lengths or not packet_receipt_matches(
                seed_dir / f"group_{group:03d}", replay_pairs, lengths):
            raise ValueError("Packet replay differs from committed auxiliary receipt")
        total = sum(lengths)
        payload_bytes = {name: width * total for name, width in stats17.WIDTHS.items()}
        auxiliary_calls = {name: calls * total for name, calls in stats17.CALLS.items()}
        packet_folder = seed_dir / f"group_{group:03d}"
        row = {"phase": PHASE, "seed": seed, "group": group, "index": group,
               "split_index": question["index"],
               "semantic_id": question["semantic_id"], "trace_sha256": trace_digest,
               "rewards": trace["rewards"], "valid_tokens": trace["valid_tokens"],
               "lengths": lengths, "sample_s": sample_s,
               "coefficients": factors,
               "serialization_s": serialization_s,
               "elapsed_s": time.perf_counter() - group_started,
               "gram_s": gram_s,
               "payload_bytes": payload_bytes, "auxiliary_calls": auxiliary_calls,
               "conditional_resamples": 23 * total,
               "wire_bytes": 328 * total, "audit_replica_bytes": 36 * total,
               "audit_json_bytes": (packet_folder / "packets.json").stat().st_size,
               "labels": list(METHODS), "gram": gram,
               "packets_sha256": digest(packets),
               "manifest_digest": MANIFEST_DIGEST,
               "mixed": len(set(trace["rewards"])) > 1}
        publish(group_path, row)
        rows.append(row)
        del parts
    summary = summarize(seed, rows, checkpoint_sha256)
    if summary["correct"] == 0:
        raise RuntimeError(f"All-zero reward seed {seed}")
    publish(seed_dir / "summary.json", summary)
    publish(seed_dir / "complete.json", {"summary_sha256": digest(summary), "groups": 48})
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--deadline", type=float)
    args = parser.parse_args()
    print(json.dumps(run_seed(args.seed, args.manifest, args.output, args.release,
                              args.checkpoint, args.deadline), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
