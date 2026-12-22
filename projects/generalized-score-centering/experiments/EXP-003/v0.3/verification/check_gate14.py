"""Independent offline checker for the EXP-003/v0.3 14B one-step gate.

The checker validates receipts and hashes without importing the sampler, model,
torch-npu, or the training runner. A gate is PASS only when the complete gate
receipt, a sealed checkpoint, and a fresh-process replay/recovery receipt are
all present. Missing large checkpoint payloads therefore produce PARTIAL.
"""
from __future__ import annotations

import argparse
import ast
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any


SEEDS = (2026121401, 2026121402, 2026121403)
MODEL = "Qwen3-14B"
PROTOCOL = "EXP-003/v0.3"
PARAMETERS = 14_768_307_200
TENSORS = 443
VOCAB = 151936
EOS = 151645
REWARD_REASONS = {"format", "expression", "numbers", "math", "correct"}


def canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode()


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path: Path) -> Any:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"missing or redirected file: {path}")
    return json.loads(path.read_bytes())


def close(actual, expected, name: str, failures: list[str]) -> None:
    if isinstance(expected, float):
        if not isinstance(actual, (int, float)) or not math.isfinite(float(actual)):
            failures.append(f"{name}: non-finite")
        elif abs(float(actual) - expected) > 1e-12:
            failures.append(f"{name}: {actual!r} != {expected!r}")
    elif actual != expected:
        failures.append(f"{name}: {actual!r} != {expected!r}")


def train_keys(seed: int, semantic_id: str) -> list[int]:
    return [int(digest(["v1.0", seed, "train", semantic_id, offset])[:16], 16)
            & ((1 << 63) - 1) for offset in range(0, 8, 2)]


def grade(text: str, question: dict, invalid: bool) -> tuple[int, str, str]:
    if invalid:
        return 0, "format", "invalid_token"
    answers = re.findall(r"<answer>(.*?)</answer>", text or "", re.S)
    if not answers:
        return 0, "format", "missing_answer"
    expression = answers[-1].strip()
    if not re.fullmatch(r"[-0-9+*/() \t\r\n]+", expression):
        return 0, "format", "answer_format"
    operations = {ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b,
                  ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
                  ast.UAdd: lambda a: +a, ast.USub: lambda a: -a}
    numbers: list[int] = []

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            numbers.append(node.value)
            return Fraction(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
            return operations[type(node.op)](evaluate(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in (ast.Add, ast.Sub, ast.Mult, ast.Div):
            return operations[type(node.op)](evaluate(node.left), evaluate(node.right))
        raise ValueError("unsupported expression")

    try:
        value = evaluate(ast.parse(expression, mode="eval").body)
    except ZeroDivisionError:
        return 0, "expression", "division_by_zero"
    except (ValueError, SyntaxError, OverflowError, RecursionError):
        return 0, "expression", "syntax"
    if sorted(numbers) != sorted(question["numbers"]):
        return 0, "numbers", "number_multiset"
    if value != question["target"]:
        return 0, "math", "value"
    return 1, "correct", "correct"


def check_rng(trace: dict, seed: int, failures: list[str]) -> None:
    sid = trace.get("semantic_id")
    keys = train_keys(seed, sid)
    close(trace.get("seeds"), keys, "seeds", failures)
    streams = trace.get("rng", {}).get("streams")
    norms = trace.get("normalization")
    if not isinstance(streams, list) or len(streams) != 4:
        failures.append("rng.streams: expected four streams")
        return
    if not isinstance(norms, list) or len(norms) != 4:
        failures.append("normalization: expected four entries")
        return
    for index, (key, stream, norm) in enumerate(zip(keys, streams, norms, strict=True)):
        lengths = norm.get("lengths")
        if (not isinstance(lengths, list) or len(lengths) != 2 or
                any(type(value) is not int or not 1 <= value <= 1024 for value in lengths)):
            failures.append(f"normalization[{index}].lengths: invalid")
            continue
        initial = key.to_bytes(8, "little").hex()
        start = stream.get("start")
        end = stream.get("end")
        expected_draws = 16 * ((max(lengths) + 15) // 16)
        if (stream.get("device") != "npu:0" or stream.get("seed") != key or
                stream.get("draws") != expected_draws or
                start != initial + "0" * 16 or
                not isinstance(end, str) or not re.fullmatch(initial + r"[a-f0-9]{16}", end) or
                end == start):
            failures.append(f"rng.streams[{index}]: invalid native NPU state")
        shape = norm.get("shape")
        if shape != [max(lengths), 2, VOCAB]:
            failures.append(f"normalization[{index}].shape: {shape!r}")
        for field in ("raw_sha256", "effective_sha256"):
            if not isinstance(norm.get(field), str) or not re.fullmatch(r"[0-9a-f]{64}", norm[field]):
                failures.append(f"normalization[{index}].{field}: invalid hash")
        for field in ("normalization_error", "rounding_error"):
            values = norm.get(field)
            if (not isinstance(values, list) or len(values) != max(lengths) or
                    any(not isinstance(row, list) or len(row) != 2 or
                        any(not isinstance(x, (int, float)) or not math.isfinite(float(x))
                            for x in row) for row in values)):
                failures.append(f"normalization[{index}].{field}: invalid shape")
            elif max(abs(float(x)) for row in values for x in row) > 2e-6:
                failures.append(f"normalization[{index}].{field}: tolerance exceeded")


def check_trace(path: Path, expected_seed: int, expected_position: int,
                failures: list[str]) -> dict:
    trace = read(path)
    if trace.get("step") != 1 or trace.get("position") != expected_position:
        failures.append(f"{path.name}: step or position changed")
    question = trace.get("question")
    if not isinstance(question, dict) or not isinstance(question.get("numbers"), list):
        failures.append(f"{path.name}: missing question")
        question = {"numbers": [], "target": 0}
    expected_sid = digest([sorted(question["numbers"]), question.get("target")])
    close(trace.get("semantic_id"), expected_sid, f"{path.name}.semantic_id", failures)
    prompt = trace.get("prompt")
    if (not isinstance(prompt, list) or not 1 <= len(prompt) <= 512 or
            any(type(token) is not int or not 0 <= token < VOCAB for token in prompt)):
        failures.append(f"{path.name}.prompt: invalid token list")
    if trace.get("width") != 2 or not isinstance(trace.get("outcomes"), list) or len(trace["outcomes"]) != 8:
        failures.append(f"{path.name}: expected eight width-two outcomes")
    rewards = []
    lengths = []
    for index, item in enumerate(trace.get("outcomes", [])):
        tokens = item.get("tokens")
        if (not isinstance(tokens, list) or not 1 <= len(tokens) <= 1024 or
                any(type(token) is not int or not 0 <= token < VOCAB for token in tokens) or
                EOS in tokens[:-1] or (tokens[-1] != EOS and len(tokens) != 1024) or
                item.get("truncated") is not (tokens[-1] != EOS) or
                digest(tokens) != item.get("token_sha256")):
            failures.append(f"{path.name}.outcomes[{index}]: token receipt invalid")
        invalid = bool(item.get("invalid_token"))
        reward, reason, detail = grade(item.get("text", ""), question, invalid)
        if (item.get("reward"), item.get("reason"), item.get("detail")) != (reward, reason, detail):
            failures.append(f"{path.name}.outcomes[{index}]: reward regrade mismatch")
        rewards.append(reward)
        lengths.append(len(tokens) if isinstance(tokens, list) else 0)
        if not isinstance(item.get("q_sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", item["q_sha256"]):
            failures.append(f"{path.name}.outcomes[{index}]: q hash invalid")
    close(trace.get("rewards"), rewards, f"{path.name}.rewards", failures)
    close(trace.get("valid_tokens"), sum(lengths), f"{path.name}.valid_tokens", failures)
    close(trace.get("q_sha256"), digest([item.get("q_sha256") for item in trace.get("outcomes", [])]),
          f"{path.name}.q_sha256", failures)
    signed = [2 * reward - 1 for reward in rewards]
    expected_advantages = [value - sum(signed) / len(signed) for value in signed] if signed else []
    close(trace.get("advantages"), expected_advantages, f"{path.name}.advantages", failures)
    check_rng(trace, expected_seed, failures)
    return trace


def check_checkpoint(folder: Path, failures: list[str]) -> bool:
    required = {"binding.json", "checkpoint.json", "seal.json",
                "A_000.pt", "A_001.pt", "A_002.pt", "A_003.pt"}
    if not folder.is_dir() or {path.name for path in folder.iterdir()} != required:
        failures.append("checkpoint: missing strict four-shard payload")
        return False
    receipt = read(folder / "checkpoint.json")
    seal = read(folder / "seal.json")
    if seal != digest(receipt) or file_hash(folder / "checkpoint.json") != seal:
        failures.append("checkpoint: receipt seal mismatch")
    if receipt.get("step") != 1 or receipt.get("protocol") != PROTOCOL:
        failures.append("checkpoint: protocol or step mismatch")
    context = {k: v for k, v in receipt.items() if k not in ("files", "binding")}
    if receipt.get("binding") != digest(context) or read(folder / "binding.json") != digest(context):
        failures.append("checkpoint: incorrect binding")
    files = receipt.get("files", [])
    if len(files) != 4 or sum(x["numel"] for x in files) != PARAMETERS or sum(x["tensors"] for x in files) != TENSORS:
        failures.append("checkpoint: invalid shard counts")
        return False
    for index, item in enumerate(files):
        path = folder / f"A_{index:03d}.pt"
        if (item["stage"] != index or item["path"] != path.name or path.is_symlink()
                or not path.is_file() or path.stat().st_size != item["bytes"]
                or file_hash(path) != item.get("sha256")):
            failures.append(f"checkpoint: hash mismatch {path.name}")
    return not failures


def check(root: Path, seed: int, expected_release_sha: str | None,
          restore_release_sha: str | None, recovery: Path | None = None) -> dict:
    failures: list[str] = []
    warnings: list[str] = []
    root = root.resolve()
    identity = read(root / "identity.json")
    if identity.get("protocol") != PROTOCOL or identity.get("model") != MODEL or identity.get("seed") != seed:
        failures.append("identity: protocol, model or seed mismatch")
    expected_identity_sha = digest(identity)
    if read(root / "identity_sha256.json") != expected_identity_sha:
        failures.append("identity_sha256: mismatch")
    if expected_release_sha:
        release = root / "release_sha256.json"
        if (identity.get("release_sha256") != expected_release_sha
                or release.is_file() and read(release) != expected_release_sha):
            failures.append("release_sha256: mismatch")

    step = root / "steps" / "step_01"
    traces = []
    for index in range(8):
        path = step / f"group_{index:02d}.json"
        if not path.is_file():
            failures.append(f"missing {path.name}")
            continue
        traces.append(check_trace(path, seed, index, failures))
    draw = step / "draw.json"
    if draw.is_file():
        receipt = read(draw)
        close(receipt.get("step"), 1, "draw.step", failures)
        close(receipt.get("valid_tokens"), sum(item.get("valid_tokens", 0) for item in traces),
              "draw.valid_tokens", failures)
        close(receipt.get("trace_sha256"), digest(traces), "draw.trace_sha256", failures)
    else:
        failures.append("missing draw.json")

    checked = 0
    max_error = 0.0
    for stage in range(4):
        path = step / f"forward_{stage}.json"
        if not path.is_file():
            failures.append(f"missing forward_{stage}.json")
            continue
        rows = read(path)
        if not isinstance(rows, list) or len(rows) != 32:
            failures.append(f"forward_{stage}: expected 32 microbatches")
        if [entry.get("index") for entry in rows] != list(range(32)):
            failures.append(f"forward_{stage}: microbatch order changed")
        if stage == 3:
            for row in rows:
                parity = row.get("parity", {})
                error = parity.get("max_error")
                if (parity.get("passed") is not True or parity.get("mode") != "same_weights"
                        or not isinstance(error, (float, int)) or not 0 <= error <= 2e-6):
                    failures.append("forward_3: probability parity failed")
                else:
                    max_error = max(error, max_error)
                checked += parity.get("checked", 0)
    if checked != sum(item.get("valid_tokens", 0) for item in traces):
        failures.append("forward_3: checked token count mismatch")

    total_parameters = total_tensors = 0
    for stage in range(4):
        path = step / f"back_{stage}.json"
        if not path.is_file():
            failures.append(f"missing back_{stage}.json")
            continue
        row = read(path)
        total_parameters += row.get("parameters", 0)
        total_tensors += row.get("tensors", 0)
        if not isinstance(row.get("grad_sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", row["grad_sha256"]):
            failures.append(f"back_{stage}: invalid gradient digest")
    if (total_parameters, total_tensors) != (PARAMETERS, TENSORS):
        failures.append(f"back: totals {(total_parameters, total_tensors)}")

    update = step / "update.json"
    correct = sum(sum(t["rewards"]) for t in traces)
    mixed = sum(len(set(t["rewards"])) > 1 for t in traces)
    if update.is_file():
        row = read(update)
        for key, value in dict(correct=correct, mixed_groups=mixed, positive_rate=correct/64,
                               seed=seed, step=1, parameters=PARAMETERS, tensors=TENSORS).items():
            close(row.get(key), value, f"update.{key}", failures)
        if row != read(root / "metric_01.json") or not 0 < row.get("bf16_changes", 0) <= PARAMETERS:
            failures.append("update: changed metric or missing BF16 displacement")
        if not math.isfinite(float(row.get("norm", math.nan))) or float(row.get("norm", 0)) <= 0:
            failures.append("update.norm: not finite and positive")
        if not math.isfinite(float(row.get("delta_l2", math.nan))) or float(row.get("delta_l2", 0)) <= 0:
            failures.append("update.delta_l2: not finite and positive")
        if row.get("valid_tokens") != sum(item.get("valid_tokens", 0) for item in traces):
            failures.append("update.valid_tokens: mismatch")
    else:
        failures.append("missing update.json")

    checkpoint_ok = check_checkpoint(root / "checkpoints" / "step_01", failures)
    replay = root / "replay_step_01.json"
    recovery = recovery or root / "recovery" / "restore_step_01.json"
    if not replay.is_file():
        warnings.append("missing replay_step_01.json")
    else:
        item = read(replay)
        if item != {"groups": 8, "replayed": True, "step": 1}:
            failures.append("replay_step_01: receipt mismatch")
    recovery_ok = recovery.is_file()
    if not recovery_ok:
        warnings.append("missing recovery/restore_step_01.json")
    else:
        item = read(recovery)
        if item.get("step") != 1 or item.get("seed") != seed:
            failures.append("restore_step_01: seed or step mismatch")
        if restore_release_sha and item.get("restore_release_sha256") != restore_release_sha:
            failures.append("restore_step_01: release SHA mismatch")
        if (not isinstance(item.get("bf16_sha256"), list) or len(item["bf16_sha256"]) != 4
                or not all(re.fullmatch("[0-9a-f]{64}", name) for name in item["bf16_sha256"])):
            failures.append("restore_step_01: four-stage BF16 receipt missing")
        if item.get("original_pid") == item.get("restore_pid"):
            failures.append("independent reload used the original process")
        if checkpoint_ok and replay.is_file() and update.is_file():
            cp = read(root / "checkpoints/step_01/checkpoint.json")
            ends = [s["end"] for trace in traces for s in trace["rng"]["streams"]]
            expected = dict(identity=expected_identity_sha, seed=seed, trace_sha256=digest(traces),
                            history=[digest(traces)], rng_streams=ends, arm="A", parameters=PARAMETERS,
                            tensors=TENSORS, stages=4)
            for key, value in expected.items():
                close(cp.get(key), value, "checkpoint." + key, failures)
            expected_restore = dict(seal=digest(cp), binding=cp["binding"], rng_streams=ends,
                                    trace_sha256=digest(traces), replay_sha256=digest(read(replay)),
                                    release_sha256=identity["release_sha256"],
                                    master_sha256=[r["master_sha256"] for r in read(update)["state"]])
            for key, value in expected_restore.items():
                close(item.get(key), value, "restore." + key, failures)
            if read(step / "complete.json") != dict(step=1, checkpoint=cp, trace_sha256=digest(traces)):
                failures.append("step completion does not bind checkpoint and group traces")
    if read(root / "complete.json") != dict(updates=1, target_updates=32, checkpoints=[],
                                             protocol=PROTOCOL, seed=seed):
        failures.append("gate completion mismatch")
    status = "COMPLETE" if not failures and checkpoint_ok and recovery_ok and replay.is_file() else "PARTIAL"
    return {"status": status, "protocol": PROTOCOL, "model": MODEL, "seed": seed,
            "root": str(root), "failures": failures, "warnings": warnings,
            "verified": {"groups": len(traces), "correct": correct, "mixed_groups": mixed,
                         "valid_tokens": checked, "max_error": max_error, "checkpoint": checkpoint_ok,
                         "replay": replay.is_file(), "fresh_process_restore": recovery_ok,
                         "parameters": total_parameters, "tensors": total_tensors}}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEEDS[0], choices=SEEDS)
    parser.add_argument("--release-sha")
    parser.add_argument("--restore-release-sha")
    parser.add_argument("--recovery", type=Path, help="Independent readback proof outside the run tree")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = check(args.root, args.seed, args.release_sha, args.restore_release_sha, args.recovery)
    payload = json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    print(payload, end="")
    return 0 if result["status"] == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
