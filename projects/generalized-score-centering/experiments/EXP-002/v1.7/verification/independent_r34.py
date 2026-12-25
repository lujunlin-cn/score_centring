"""Independent D22-C audit of sealed R3 and R4 receipts.

Use Python 3.11+ with tokenizers installed. The verifier reads an evidence tar
without extracting it and uses the frozen prompts and tokenizer to grade raw
tokens. The archive carries CPU tensor-verification receipts, while optional
NPU replay receipts verify the probability and packet regeneration separately.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import csv
from datetime import datetime
from fractions import Fraction
from functools import cache
import hashlib
import io
import json
import math
import operator
from pathlib import Path, PurePosixPath
import re
import statistics
import tarfile


SEEDS = (2026121401, 2026121402, 2026121403)
ARMS = ("L0", "MC6", "C23")
MODEL = "Qwen3-1.7B"
PARAMETERS = 1720574976
EOS = 151645
VOCAB = 151936
COMMIT = "466c30b094b913745a5de95a41b285d873df7cbe"
BUNDLE_SHA = "e3555af87cd766410a5f6f4bdcb8558c0ac4be2ad2277c5ca5247ca47f632dc7"
BASE_SHA = "c41b25a55b2da7b11882da5951db5508681556d188e6bbe874d3ed560fe8a00e"
PINS = {
    "weights.json": "5c16d9d026dde271187fb560aabe06d061ed55140e8c59fa4b86d418c291326c",
    "data_manifest.json": "54d900ae021eace76db1b5c39e7f0103fb6236958c137edf939f0f9d701ab090",
    "Qwen3-1.7B.json": "f939067bb718fa119f25b46a73625151a27eba51cc049141da087354b0074981",
    "train.jsonl": "0c4991a0f3ec3ca889eaa05588b947567726355ec9b932982111dcd8b5f5a718",
    "Qwen3-1.7B_train.jsonl": "d88d4debfddbe16d9a15013d978c1643567e625c5195553514751b983caeb53a",
    "validation.jsonl": "77aee7e79a2bd6dca04ce300a2f78ffca3a18a63a6b14386d9b46a6fe7f55fa9",
    "Qwen3-1.7B_validation.jsonl": "fec86414f248ade5310c4bca41d8dde3799fd103c20c2d462700de152308e47a",
}
HASH = re.compile(r"[a-f0-9]{64}")
OPERATORS = dict(Add=operator.add, Sub=operator.sub, Mult=operator.mul, Div=operator.truediv)
TIMED = ("decode_s", "h2d_s", "forward_s", "backward_s", "d2h_s", "optimizer_s")


def require(condition, context):
    if not condition:
        raise ValueError(context)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(value):
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                          allow_nan=False).encode())


def same(expected, actual, context):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and expected.keys() == actual.keys(), f"{context}: keys")
        for key in expected:
            same(expected[key], actual[key], f"{context}.{key}")
    elif isinstance(expected, (list, tuple)):
        require(isinstance(actual, (list, tuple)) and len(expected) == len(actual), f"{context}: shape")
        for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
            same(left, right, f"{context}[{index}]")
    elif type(expected) is float:
        require(type(actual) in (int, float) and math.isclose(
            expected, actual, rel_tol=1e-10, abs_tol=1e-15), f"{context}: {actual} != {expected}")
    else:
        require(expected == actual and type(expected) is type(actual),
                f"{context}: {actual!r} != {expected!r}")


def read_archive(path):
    files = {}
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            require(member.isfile() and not name.is_absolute() and ".." not in name.parts
                    and "\\" not in member.name and name.as_posix() == member.name
                    and member.name not in files, f"Unexpected archive member {member.name}")
            require(member.size <= 15_000_000, f"Unexpected member size {member.name}")
            with archive.extractfile(member) as source:
                files[member.name] = source.read()
    return files


def frozen_inputs(data_dir, tokenizer_dir):
    from tokenizers import Tokenizer

    raw = {name: (data_dir / name).read_bytes() for name in PINS}
    same(PINS, {name: sha(data) for name, data in raw.items()}, "Frozen inputs")
    weights = json.loads(raw["weights.json"])[MODEL]
    tokenizer_hashes = weights["sha256"]
    for name in ("tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json"):
        require(sha((tokenizer_dir / name).read_bytes()) == tokenizer_hashes[name],
                f"Tokenizer input changed: {name}")
    tokenizer = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
    require(tokenizer.token_to_id("<|im_end|>") == EOS, "Tokenizer EOS mismatch")
    by_split = {}
    for split in ("train", "validation"):
        questions = [json.loads(line) for line in raw[f"{split}.jsonl"].splitlines()]
        prompts = [json.loads(line) for line in raw[f"{MODEL}_{split}.jsonl"].splitlines()]
        require(len(questions) == (18897 if split == "train" else 32), f"{split}: wrong count")
        entries = {}
        for row, prompt in zip(questions, prompts, strict=True):
            sid = row["semantic_id"]
            require(sid == digest([sorted(row["numbers"]), row["target"]])
                    and row["interface"] == "tags" and sid not in entries, f"{split}: bad question ID")
            entries[sid] = (row, prompt)
        by_split[split] = entries
    require(by_split["train"].keys().isdisjoint(by_split["validation"]), "Held-out overlap")
    train = by_split["train"]
    val = list(by_split["validation"].values())[:4]
    schedules = {seed: tuple(train[key] for key in sorted(
        train, key=lambda sid: digest(["v1.0", seed, "schedule", sid]))[:32]) for seed in SEEDS}
    path = Path(__file__).resolve().parents[2] / "v1.4/engineering/arm17/question_table.json"
    question_table = json.loads(path.read_bytes())["seeds"]
    for seed, schedule in schedules.items():
        require([question["semantic_id"] for question, _ in schedule]
                == question_table[str(seed)]["ids"][:32], f"Frozen schedule mismatch for {seed}")
    return tokenizer, frozenset(tokenizer.get_vocab().values()), schedules, val


def grade(text, numbers, target, invalid):
    if invalid:
        return 0, "format", "invalid_token"
    answers = list(re.finditer(r"<answer>(.*?)</answer>", text, re.DOTALL))
    if not answers:
        return 0, "format", "missing_answer"
    expression = answers[-1][1].strip()
    if not re.fullmatch(r"[0-9+*/() \t\r\n-]+", expression):
        return 0, "format", "answer_format"
    seen = Counter()

    def evaluate(node):
        match node:
            case ast.Constant(value=value) if type(value) is int:
                seen[value] += 1
                return Fraction(value)
            case ast.UnaryOp(op=ast.UAdd(), operand=value):
                return evaluate(value)
            case ast.UnaryOp(op=ast.USub(), operand=value):
                return -evaluate(value)
            case ast.BinOp(left=left, op=op, right=right) if type(op).__name__ in OPERATORS:
                return OPERATORS[type(op).__name__](evaluate(left), evaluate(right))
            case _:
                raise ValueError("Unsupported expression")

    try:
        value = evaluate(ast.parse(expression, mode="eval").body)
    except ZeroDivisionError:
        return 0, "expression", "division_by_zero"
    except (ValueError, SyntaxError, RecursionError, OverflowError):
        return 0, "expression", "syntax"
    if seen != Counter(numbers):
        return 0, "numbers", "number_multiset"
    if value != target:
        return 0, "math", "value"
    return 1, "correct", "correct"


def verify_trace(trace, bound, tokenizer, vocabulary, seed, purpose, context):
    question, prompt = bound
    sid = question["semantic_id"]
    require((trace["semantic_id"], trace["prompt"], trace["width"]) == (sid, prompt, 2)
            and len(trace["outcomes"]) == 8 and 0 <= trace["row_error"] <= 2e-6,
            f"{context}: prompt, width or probability gate")
    tokens_per_response, rewards, q_hashes, categories = [], [], [], Counter()
    for outcome in trace["outcomes"]:
        tokens = outcome["tokens"]
        require(0 < len(tokens) <= 1024 and EOS not in tokens[:-1]
                and all(type(token) is int and 0 <= token < VOCAB for token in tokens),
                f"{context}: token range or EOS")
        truncated = tokens[-1] != EOS
        require(not truncated or len(tokens) == 1024, f"{context}: early non-EOS stop")
        visible = tokens if truncated else tokens[:-1]
        text = tokenizer.decode(visible, skip_special_tokens=False)
        invalid = any(token not in vocabulary for token in tokens)
        reward, reason, detail = grade(text, question["numbers"], question["target"], invalid)
        require((text, invalid, truncated, reward, reason, detail, digest(tokens))
                == tuple(outcome[name] for name in ("text", "invalid_token", "truncated", "reward",
                                                    "reason", "detail", "token_sha256")),
                f"{context}: independent token decoding or reward adjudication")
        q_hashes.append(outcome["q_sha256"])
        tokens_per_response.append(len(tokens))
        rewards.append(reward)
        categories[reason] += 1
    keys = [int(digest(["v1.0", seed, purpose, sid, offset])[:16], 16) % 2**63
            for offset in range(0, 8, 2)]
    require(all(HASH.fullmatch(value) for value in q_hashes)
            and digest(q_hashes) == trace["q_sha256"] and keys == trace["seeds"]
            and trace["rng"]["torch"] == "2.10.0+cpu"
            and len(trace["normalization"]) == len(trace["rng"]["streams"]) == 4,
            f"{context}: RNG or q digest")
    for pair_index, (normal, stream) in enumerate(zip(
            trace["normalization"], trace["rng"]["streams"], strict=True)):
        lengths = tokens_per_response[2 * pair_index:2 * pair_index + 2]
        width = max(lengths)
        require(normal["lengths"] == lengths and normal["shape"] == [width, 2, VOCAB]
                and all(HASH.fullmatch(normal[key]) for key in ("raw_sha256", "effective_sha256"))
                and stream["device"] == "npu:0" and stream["seed"] == keys[pair_index]
                and stream["draws"] == 16 * math.ceil(width / 16)
                and stream["start"] != stream["end"] and len(stream["start"]) == len(stream["end"])
                and bool(re.fullmatch(r"(?:[a-f0-9]{2})+", stream["start"]))
                and bool(re.fullmatch(r"(?:[a-f0-9]{2})+", stream["end"])), f"{context}: stream receipt")
        for field in ("normalization_error", "rounding_error"):
            require(len(normal[field]) == width and all(len(pair) == 2 and all(
                abs(value) <= 2e-6 for value in pair) for pair in normal[field]),
                f"{context}: {field}")
    mean = sum(rewards) / 8
    require(trace["rewards"] == rewards and trace["advantages"] == [2 * (reward - mean) for reward in rewards]
            and trace["valid_tokens"] == sum(tokens_per_response), f"{context}: advantages or token count")
    return tokens_per_response, rewards, categories


@cache
def packet_segments(copies):
    start = 0
    segments = []
    for size in range(1, 7):
        plain_count = math.comb(5, size - 1)
        conditional_count = math.comb(copies * (6 - size) + size - 1, size - 1)
        end = start + math.comb(VOCAB, size) * plain_count * conditional_count
        segments.append((size, start, end, plain_count, conditional_count))
        start = end
    return segments


def packet_base_rank(code, copies):
    # Base rank encodes the full joint support and shared first histogram.
    # Dividing out the conditional state index maps the C23 packet to it.
    for size, start, end, _, conditional_count in packet_segments(copies):
        if code < end:
            return size, (code - start) // conditional_count
    raise ValueError(f"Packet code {code} outside the {copies}-copy state space")


def check_packets(files, stem, lengths, packets):
    chunks = {arm: [files[f"{stem}/{arm}_{pair}.bin"] for pair in range(4)] for arm in ARMS[1:]}
    same({arm: sha(b"".join(chunks[arm])) for arm in ARMS[1:]}, packets, f"{stem}: packet SHAs")
    for pair, (plain, conditional) in enumerate(zip(chunks["MC6"], chunks["C23"], strict=True)):
        width = 12 * sum(lengths[2 * pair:2 * pair + 2])
        require(len(plain) == len(conditional) == width, f"{stem}: packet widths for pair {pair}")
        for offset in range(0, width, 12):
            base_plain = packet_base_rank(int.from_bytes(plain[offset:offset + 12], "little"), 0)
            base_cond = packet_base_rank(int.from_bytes(conditional[offset:offset + 12], "little"), 23)
            require(base_plain == base_cond, f"{stem}: original six-hit histogram differs at {pair}/{offset // 12}")


def number(value, label, *, positive=False):
    require(type(value) in (int, float) and math.isfinite(value)
            and (value > 0 if positive else value >= 0), f"{label}: invalid numeric receipt")
    return value


def check_geometry(values, label):
    a = number(values["reference_norm"], f"{label}: reference norm")
    b = number(values["norm"], f"{label}: candidate norm")
    error = number(values["error2"], f"{label}: squared distance")
    same(abs(a - b), values["norm_error"], f"{label}: norm error")
    cosine = values["cosine"]
    if a * b:
        require(math.isfinite(cosine) and -1 - 1e-10 <= cosine <= 1 + 1e-10, f"{label}: cosine")
        same((a - b) ** 2 + 2 * a * b * (1 - cosine), error, f"{label}: distance identity")
    else:
        require(cosine is None, f"{label}: zero-norm cosine")
        same(a*a + b*b, error, f"{label}: zero-norm distance")


def verify_costs(rec, expected_h2d):
    shared = rec["common"]
    for key in ("init_s", "rollout_s", "draw6_s", "conditional_s", "MC6_encode_s",
                "C23_encode_s", "sampler_peak_allocated_bytes"):
        number(shared[key], key, positive=True)
    number(rec["wall_s"], "whole-step wall", positive=True)
    if rec["step"] in (1, 4):
        number(rec["eval_s"], "endpoint evaluation", positive=True)
    measured = {}
    for arm in ARMS:
        cost = rec["arms"][arm]["costs"]
        for key in ("checkpoint_s", "peak_allocated_bytes", "optimizer_s"):
            number(cost[key], f"{arm} {key}", positive=True)
        for key in TIMED[:-1]:
            positive = bool(rec["mixed"]) and (key != "decode_s" or arm != "L0")
            value = cost.get(key, 0.)
            number(value, f"{arm} {key}", positive=positive)
            if not positive:
                require(value == 0, f"{arm}: spurious timing for {key}")
        require(cost.get("h2d_bytes", 0) == expected_h2d
                and cost.get("d2h_bytes", 0) == (4 * PARAMETERS if rec["mixed"] else 0),
                f"{arm}: dense device traffic differs from shapes")
        common_seconds = shared["rollout_s"]
        if arm != "L0":
            common_seconds += shared["draw6_s"] + shared[f"{arm}_encode_s"]
        if arm == "C23":
            common_seconds += shared["conditional_s"]
        measured[arm] = common_seconds + math.fsum(cost.get(key, 0.) for key in TIMED)
    charged_once = math.fsum(shared[name] for name in ("rollout_s", "draw6_s", "conditional_s",
                                                       "MC6_encode_s", "C23_encode_s"))
    for arm in ARMS:
        cost = rec["arms"][arm]["costs"]
        charged_once += math.fsum(cost.get(key, 0.) for key in (*TIMED, "checkpoint_s"))
    require(charged_once <= rec["wall_s"] + 1e-8, "Serial measurements exceed whole-step wall time")
    return measured


def log_events(files, seed, step, mode, event_name, seal_sha):
    matches = []
    prefix = f"logs/{seed}-{step}-{mode}-"
    for path, content in files.items():
        if not path.startswith(prefix) or not path.endswith(".log"):
            continue
        events = [json.loads(line) for line in content.decode("utf-8", errors="replace").splitlines()
                  if line.startswith("{")]
        suffix = [event for event in events if event.get("event") == event_name
                  and event.get("seal") == seal_sha]
        if len(suffix) == 1:
            matches.append((path, events, suffix[0]))
    require(len(matches) == 1, f"{seed}/{step}: missing or ambiguous {mode} log for seal")
    return matches[0]


def verify_logs(files, rec, seal_sha, groups):
    seed, step = rec["seed"], rec["step"]
    update_log, events, sealed = log_events(files, seed, step, "update", "sealed", seal_sha)
    reload_log, _, restored = log_events(files, seed, step, "reload", "reload_passed", seal_sha)
    for event in (sealed, restored):
        require((event["seed"], event["step"]) == (seed, step), "Log identity mismatch")
    same(rec["wall_s"], sealed["wall"], "Sealed wall")
    rollout = [event for event in events if event["event"] == "rollout"]
    for event, item in zip(rollout, groups, strict=True):
        require((event["seed"], event["position"], event["tokens"], event["correct"])
                == (seed, item["position"], item["valid_tokens"], sum(item["rewards"])),
                f"{update_log}: rollout counts")
        number(event["seconds"], "Logged rollout time", positive=True)
    same(math.fsum(event["seconds"] for event in rollout), rec["common"]["rollout_s"], "Rollout duration")
    updated = [event for event in events if event["event"] == "updated"]
    require([event["arm"] for event in updated] == list(ARMS), f"{update_log}: arm order")
    for arm, event in zip(ARMS, updated, strict=True):
        evidence = rec["arms"][arm]
        same(evidence["sgd"], {key: event[key] for key in evidence["sgd"]}, f"{update_log}: {arm} SGD")
        backwards = [entry for entry in events if entry["event"] == "backward" and entry["arm"] == arm]
        mixed_positions = [g["position"] for g in groups if len(set(g["rewards"])) == 2]
        require([entry["position"] for entry in backwards] == mixed_positions, f"{update_log}: {arm} backward plan")
        if backwards:
            require(all(right["seconds"] > left["seconds"] for left, right in zip(backwards, backwards[1:])),
                    f"{update_log}: nonmonotonic backward timer")
            same(evidence["costs"]["backward_s"], backwards[-1]["seconds"], f"{update_log}: {arm} last backward")
    eval_events = [event for event in events if event["event"] == "evaluation"]
    same([(arm, rec["evaluation"][arm]["correct"]) for arm in ARMS] if "evaluation" in rec else [],
         [(event["arm"], event["correct"]) for event in eval_events], f"{update_log}: endpoint totals")
    started, = [event for event in events if event["event"] == "start"]
    require((started["seed"], started["step"], started["engineering"], started["source"])
            == (seed, step, False, COMMIT), f"{update_log}: source or start")
    as_time = lambda event: datetime.fromisoformat(event["time"])
    logged_duration = (as_time(sealed) - as_time(started)).total_seconds()
    require(logged_duration >= rec["wall_s"] + rec.get("eval_s", 0.)
            and as_time(restored) > as_time(sealed), f"{reload_log}: inconsistent log wall clock")
    return number(restored["elapsed_s"], "Fresh-process reload time", positive=True)


def expected_step_files(step):
    names = {"step.json", *(f"{arm}.pt" for arm in ARMS)}
    if step in (1, 4):
        names.update(f"eval_{arm}.json" for arm in ARMS)
    for position in range(8 * (step - 1), 8 * step):
        stem = f"group-{position:03}"
        names.update(f"{stem}/{name}" for name in ("trace.json", "receipt.json"))
        names.update(f"{stem}/{arm}_{pair}.bin" for arm in ARMS[1:] for pair in range(4))
    return names


def verify_step(files, identity, seed, step, parent, external, replay):
    tokenizer, vocabulary, schedules, validation = external
    step_root = f"{seed}/step-{step:02}"
    seal = json.loads(files[f"{step_root}/seal.json"])
    require((seal["seed"], seal["step"], seal["experiment"], seal["parent"])
            == (seed, step, digest(identity), parent), f"{step_root}: incorrect lineage")
    inventory = expected_step_files(step)
    require(set(seal["files"]) == inventory, f"{step_root}: seal inventory")
    listed = {name: files[f"{step_root}/{name}"] for name in inventory if not name.endswith(".pt")}
    require(listed.keys() | {"seal.json"} == {
        name.removeprefix(f"{step_root}/") for name in files if name.startswith(f"{step_root}/")},
        f"{step_root}: tar step inventory")
    for name, content in listed.items():
        require(sha(content) == seal["files"][name], f"{step_root}: invalid sealed {name}")
    seal_sha = digest(seal)
    marker_raw = files[f"{seed}/reload-{step:02}.json"]
    same(dict(seed=seed, step=step, seal=seal_sha, arms=ARMS, verified=True),
         json.loads(marker_raw), f"{step_root}: reload marker")
    proof = json.loads(files[f"proofs/{seed}_{step:02}.json"])
    require((proof["seed"], proof["step"], proof["reload_sha256"]) == (seed, step, sha(marker_raw)),
            f"{step_root}: CPU proof binding")
    number(proof["elapsed_s"], "CPU proof duration", positive=True)
    rec = json.loads(listed["step.json"])
    require((rec["seed"], rec["step"], rec["engineering"]) == (seed, step, False)
            and set(rec["arms"]) == set(ARMS), f"{step_root}: record identity")
    groups, traffic = [], 0
    all_rewards = Counter()
    for position in range(8 * (step - 1), 8 * step):
        stem = f"{step_root}/group-{position:03}"
        trace = json.loads(files[f"{stem}/trace.json"])
        receipt = json.loads(files[f"{stem}/receipt.json"])
        lengths, rewards, categories = verify_trace(
            trace, schedules[seed][position], tokenizer, vocabulary, seed, "train", stem)
        all_rewards.update(categories)
        expected = dict(position=position, semantic_id=trace["semantic_id"], key=digest(
            ["D22-C/v1.7", seed, position, trace["semantic_id"], trace["q_sha256"]]),
            lengths=lengths, trace=digest(trace), rewards=rewards, valid_tokens=sum(lengths),
            q=trace["q_sha256"], packets=receipt["packets"])
        same(expected, receipt, f"{stem}: group binding")
        check_packets(files, stem, lengths, receipt["packets"])
        groups.append(receipt)
        if len(set(rewards)) > 1:
            # Two lanes per pair. Prompt and actions are int64, q and advantages FP32.
            traffic += 4 * 2 * len(trace["prompt"]) * 8
            traffic += sum(2 * max(lengths[k:k+2]) * (8 + VOCAB * 4 + 4) for k in range(0, 8, 2))
        replay["train", seed, position] = dict(q=receipt["q"], tokens=sum(lengths),
                                                packets=receipt["packets"], trace=receipt["trace"])
    tokens = sum(item["valid_tokens"] for item in groups)
    mixed = sum(len(set(item["rewards"])) > 1 for item in groups)
    correct = sum(sum(item["rewards"]) for item in groups)
    require((rec["batch"], rec["tokens"], rec["mixed"], rec["correct"], rec["accuracy"])
            == (digest(groups), tokens, mixed, correct, correct / 64), f"{step_root}: batch totals")
    require(step != 1 or mixed > 0, f"{step_root}: R2 training signal")
    evaluation_rewards = {}
    if step in (1, 4):
        require(set(rec["evaluation"]) == set(ARMS), f"{step_root}: evaluation arms")
    else:
        require("evaluation" not in rec and "eval_s" not in rec, f"{step_root}: unplanned evaluation")
    for arm in ARMS:
        if step in (1, 4):
            endpoint_categories = Counter()
            traces = json.loads(listed[f"eval_{arm}.json"])
            for index, (trace, item) in enumerate(zip(traces, validation, strict=True)):
                lengths, rewards, categories = verify_trace(
                    trace, item, tokenizer, vocabulary, seed, "eval", f"{step_root}/{arm}/eval/{index}")
                endpoint_categories.update(categories)
                replay["eval", seed, step, arm, index] = dict(tokens=sum(lengths), correct=sum(rewards),
                                                               q=trace["q_sha256"], trace=digest(trace))
            evaluation_rewards[arm] = dict(endpoint_categories)
            endpoint_correct = endpoint_categories["correct"]
            same(dict(correct=endpoint_correct, responses=32, accuracy=endpoint_correct / 32),
                 rec["evaluation"][arm], f"{step_root}: {arm} endpoint aggregates")
        entry = rec["arms"][arm]
        require((entry["batch"], entry["checkpoint"], entry["sgd"]["valid_tokens"], entry["wire_bytes"])
                == (rec["batch"], seal["files"][f"{arm}.pt"], tokens,
                    tokens * (VOCAB * 4 if arm == "L0" else 12))
                and all(HASH.fullmatch(entry[field]) for field in ("checkpoint", "bf16")),
                f"{step_root}: common batch, checkpoint or logical bytes for {arm}")
        for key in ("norm", "delta_l2", "bf16_changes"):
            value = number(entry["sgd"][key], f"{step_root}: {arm} {key}", positive=bool(mixed))
            require(mixed or value == 0, f"{step_root}: update with zero advantage")
        same(float(proof["fp32"][arm]), entry["sgd"]["delta_l2"], f"{step_root}: {arm} FP32 update")
        if arm == "L0":
            require(not {"gradient", "update", "trajectory_error2"}.intersection(entry),
                    f"{step_root}: impossible L0 contrast")
            continue
        check_geometry(entry["gradient"], f"{step_root}: {arm} gradient")
        check_geometry(entry["update"], f"{step_root}: {arm} update")
        number(entry["trajectory_error2"], f"{step_root}: {arm} trajectory distance")
        for measured, frozen in ((proof["fp64"][arm], entry["update"]["norm"]),
                                 (proof["fp64"]["L0"], entry["update"]["reference_norm"]),
                                 (proof["update_error2"][arm], entry["update"]["error2"]),
                                 (proof["trajectory_error2"][arm], entry["trajectory_error2"])):
            same(float(measured), frozen, f"{step_root}: {arm} CPU recomputation")
        if step == 1:
            # The FP32 subtraction forming the SGD delta rounds once before the
            # FP64 geometry calculation. Allow the frozen first-step tolerance.
            require(math.isclose(entry["update"]["error2"], entry["trajectory_error2"],
                                 rel_tol=1e-5, abs_tol=1e-15), f"{step_root}: first-step geometry")
    costs = verify_costs(rec, traffic)
    reload_seconds = verify_logs(files, rec, seal_sha, groups)
    return seal_sha, (rec, costs, dict(all_rewards), evaluation_rewards, reload_seconds)


def arm_rows(records):
    for rec, costs, _, _, _ in records:
        for arm in ARMS:
            entry = rec["arms"][arm]
            yield dict(seed=rec["seed"], step=rec["step"], arm=arm, tokens=rec["tokens"],
                       correct=rec["correct"], shared_accuracy=rec["accuracy"], mixed=rec["mixed"],
                       eval_accuracy=rec.get("evaluation", {}).get(arm, {}).get("accuracy"),
                       gradient_norm=entry["sgd"]["norm"], delta=entry["sgd"]["delta_l2"],
                       gradient_error2=entry.get("gradient", {}).get("error2"),
                       update_error2=entry.get("update", {}).get("error2"),
                       update_cosine=entry.get("update", {}).get("cosine"),
                       norm_error=entry.get("update", {}).get("norm_error"),
                       trajectory_error2=entry.get("trajectory_error2"),
                       attributed_s=costs[arm], with_checkpoint_s=costs[arm] + entry["costs"]["checkpoint_s"],
                       eval_s=rec.get("eval_s", 0.), step_wall_s=rec["wall_s"],
                       wire_bytes=entry["wire_bytes"], **rec["common"], **entry["costs"])


def comparison(rows, step):
    arms = [sorted((row for row in rows if row["arm"] == arm and row["step"] == step),
                   key=lambda row: row["seed"]) for arm in ARMS[1:]]
    result = [tuple(row["trajectory_error2"] for row in branch) for branch in arms]
    if not result[0]:
        raise ValueError("Empty step")
    plain, conditional = result
    plain_sum, conditional_sum = map(math.fsum, result)
    gains = [1 - y / x if x else None for x, y in zip(plain, conditional, strict=True)]
    extra = math.fsum(c["attributed_s"] - m["attributed_s"] for m, c in zip(*arms, strict=True))
    decrease = math.fsum(m["update_error2"] - c["update_error2"] for m, c in zip(*arms, strict=True))
    return dict(step=step, trajectory_gain=1 - conditional_sum / plain_sum if plain_sum else None,
                positive_seeds=sum(x > y for x, y in zip(plain, conditional, strict=True)),
                seed_gains=gains, gain_sd=statistics.stdev(gains) if len(gains) >= 2 and None not in gains else None,
                distances=result, sd=[statistics.stdev(vals) if len(vals) >= 2 else None for vals in result],
                extra_seconds=extra, reduction_per_extra_second=decrease / extra if extra > 0 else None)


def verify_csv(raw, rows, key_fields, label):
    reader = csv.DictReader(io.StringIO(raw.decode()))
    fieldnames = {key for row in rows for key in row}
    require(set(reader.fieldnames) == fieldnames and len(reader.fieldnames) == len(fieldnames),
            f"{label}: columns")
    expected = {tuple(str(row[k]) for k in key_fields): row for row in rows}
    for csv_row in reader:
        key = tuple(csv_row[k] for k in key_fields)
        require(key in expected and None not in csv_row, f"{label}: unexpected row {key}")
        row = expected.pop(key)
        for field, actual in csv_row.items():
            value = row.get(field)
            if value is None:
                require(actual == "", f"{key}: unexpected value for {field}")
            elif type(value) is float:
                same(value, float(actual), f"{key}: {field}")
            else:
                require(str(value) == actual or (
                    type(value) is int and actual == f"{value}.0"), f"{key}: {field}")
    require(not expected, f"{label}: missing rows")


def verify_terminal(files, rows, comparisons):
    end = json.loads(files["complete.json"])
    support = comparisons[-1]["positive_seeds"] >= 2 and (comparisons[-1]["trajectory_gain"] or 0) > 0
    same(dict(status="COMPLETE", steps=12, arms=36, metrics_sha256=sha(files["metrics.csv"]),
              comparisons=comparisons, directional_support=support), end, "Terminal marker")
    verify_csv(files["metrics.csv"], rows, ("seed", "step", "arm"), "metrics.csv")
    return support


def verify_report(report_dir, files, archive_hash, records, comparisons):
    archived = {"metrics.csv", "complete.json", "identity.json", "r2.json"}
    archived.update(name for name in files if name.startswith("logs/"))
    for name in archived:
        require((report_dir / name).read_bytes() == files[name], f"Report changed archived {name}")
    manifest = json.loads((report_dir / "run_manifest.json").read_bytes())
    inventory = {*archived, "report.md", "costs.csv", "contrasts.csv"}
    expected_trajectory = [dict(step=row["step"], gains=row["seed_gains"], gain=row["trajectory_gain"],
                                positive=row["positive_seeds"], sd=row["gain_sd"]) for row in comparisons]
    same(dict(stage="full", status="COMPLETE", archive_sha256=archive_hash, seeds=SEEDS, steps_per_seed=4,
              response_tokens=sum(rec["tokens"] for rec, *_ in records), trajectory=expected_trajectory,
              outputs={name: sha((report_dir / name).read_bytes()) for name in inventory}),
         manifest, "Report manifest")
    expected_costs, expected_contrasts = [], []
    for rec, costs, _, _, _ in records:
        shared = rec["common"]
        for arm in ARMS:
            entry = rec["arms"][arm]
            local = entry["costs"]
            expected_costs.append(dict(
                seed=rec["seed"], step=rec["step"], arm=arm, tokens=rec["tokens"],
                attributed_s=costs[arm], attributed_ms_per_token=costs[arm] * 1000 / rec["tokens"],
                checkpoint_inclusive_s=costs[arm] + local["checkpoint_s"], rollout_s=shared["rollout_s"],
                draw6_s=shared["draw6_s"] if arm != "L0" else 0.,
                conditional_s=shared["conditional_s"] if arm == "C23" else 0.,
                encode_s=shared.get(f"{arm}_encode_s", 0.), decode_s=local.get("decode_s", 0.),
                forward_s=local.get("forward_s", 0.), backward_s=local.get("backward_s", 0.),
                h2d_s=local.get("h2d_s", 0.), d2h_s=local.get("d2h_s", 0.),
                h2d_bytes=local.get("h2d_bytes", 0), d2h_bytes=local.get("d2h_bytes", 0),
                optimizer_s=local["optimizer_s"], checkpoint_s=local["checkpoint_s"],
                wire_bytes=entry["wire_bytes"], sampler_peak_bytes=shared["sampler_peak_allocated_bytes"],
                learner_peak_bytes=local["peak_allocated_bytes"]))
        base, method = (rec["arms"][arm] for arm in ARMS[1:])
        extra = costs["C23"] - costs["MC6"]
        decrease = base["update"]["error2"] - method["update"]["error2"]
        expected_contrasts.append(dict(
            seed=rec["seed"], step=rec["step"], mixed=rec["mixed"], train_accuracy=rec["accuracy"],
            extra_s=extra, extra_ms_per_token=extra * 1000 / rec["tokens"],
            reduction_per_extra_second=decrease / extra if extra > 0 else None,
            update_reduction_abs=decrease, mc6_trajectory_error2=base["trajectory_error2"],
            c23_trajectory_error2=method["trajectory_error2"], actual_joint_wall_s=rec["wall_s"],
            init_s=shared["init_s"], eval_s=rec.get("eval_s", 0.)))
    verify_csv((report_dir / "costs.csv").read_bytes(), expected_costs, ("seed", "step", "arm"), "costs.csv")
    verify_csv((report_dir / "contrasts.csv").read_bytes(), expected_contrasts, ("seed", "step"), "contrasts.csv")


def validate_replay(path, files, expected):
    """Bind a completed NPU replay JSONL stream to the portable receipt archive."""
    source, finish = [], []
    checked = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("{"):
            continue
        event = json.loads(line)
        kind = event.get("kind")
        if kind == "source":
            source.append(event["experiment_sha256"])
        elif kind == "replay_complete":
            finish.append((event["training_groups"], event["evaluation_groups"], event["updates"]))
        elif kind in ("train", "eval"):
            key = ((kind, event["seed"], event["position"]) if kind == "train"
                   else (kind, event["seed"], event["step"], event["arm"], event["prompt"]))
            require(key in expected and key not in checked, f"Unexpected replay receipt {key}")
            same(expected[key], {name: event[name] for name in expected[key]}, f"Replay receipt {key}")
            checked.add(key)
    require(source == [sha(files["complete.json"])] and finish == [(96, 72, 0)]
            and checked == expected.keys(), "Incomplete or unbound replay")
    return len(checked)


def summarize_costs(records):
    pairs = []
    for rec, costs, _, _, reload in records:
        m, c = (rec["arms"][arm] for arm in ARMS[1:])
        pairs.append(dict(seed=rec["seed"], step=rec["step"], seconds=costs["C23"] - costs["MC6"],
                          error2_reduction=m["update"]["error2"] - c["update"]["error2"],
                          tokens=rec["tokens"], wall_s=rec["wall_s"], reload_s=reload,
                          optimizer_s={arm: rec["arms"][arm]["costs"]["optimizer_s"] for arm in ARMS},
                          decode_s={arm: rec["arms"][arm]["costs"].get("decode_s", 0.) for arm in ARMS}))
    extra = math.fsum(pair["seconds"] for pair in pairs)
    reduction = math.fsum(pair["error2_reduction"] for pair in pairs)
    tokens = sum(pair["tokens"] for pair in pairs)
    sensitivity = []
    for excluded in pairs:
        others = [pair for pair in pairs if pair is not excluded]
        seconds = math.fsum(pair["seconds"] for pair in others)
        improved = math.fsum(pair["error2_reduction"] for pair in others)
        sensitivity.append(dict(excluded_seed=excluded["seed"], excluded_step=excluded["step"],
                                extra_seconds=seconds,
                                reduction_per_extra_second=improved / seconds if seconds > 0 else None))
    return dict(extra_seconds=extra, extra_milliseconds_per_token=extra * 1000 / tokens,
                reduction_per_extra_second=reduction / extra if extra > 0 else None,
                joint_update_seconds=math.fsum(pair["wall_s"] for pair in pairs),
                median_pair_seconds=statistics.median(pair["seconds"] for pair in pairs),
                pairs=pairs, leave_one_out=sensitivity)


def audit(path, external, *, prefix=False, replay_path=None, report_dir=None):
    files = read_archive(path)
    identity = json.loads(files["identity.json"])
    same(dict(protocol="EXP-002/v1.7", commit=COMMIT, bundle=BUNDLE_SHA, base=BASE_SHA, inputs=PINS,
              model=MODEL, parameters=PARAMETERS, seeds=SEEDS, arms=ARMS, updates=4, groups=8, responses=8,
              width=2, clip=1., lr=0.01, learner="tail_vector_b", sampler="linked_verl",
              losses="selected_minus_detached_center", packages={
                  "torch": "2.10.0+cpu", "torch-npu": "2.10.0", "numpy": "1.26.4",
                  "transformers": "5.5.4", "verl": "0.9.1"}),
         identity, "Execution identity")
    same(dict(seeds=SEEDS, passed=True, steps=1), json.loads(files["r2.json"]), "R2 gate")
    records = []
    counts = {}
    replay = {}
    for seed in SEEDS:
        steps = sorted(int(name.split("/")[1].removeprefix("step-"))
                       for name in files if re.fullmatch(rf"{seed}/step-0[1-4]/seal\.json", name))
        require(steps == (list(range(1, len(steps) + 1)) if prefix else [1, 2, 3, 4]) and steps,
                f"{seed}: incomplete or discontinuous history. Use --prefix for a deliberate partial audit")
        proofs = {name for name in files if name.startswith(f"proofs/{seed}_")}
        reloads = {name for name in files if name.startswith(f"{seed}/reload-")}
        require(proofs == {f"proofs/{seed}_{step:02}.json" for step in steps}
                and reloads == {f"{seed}/reload-{step:02}.json" for step in steps},
                f"{seed}: unexpected proof or reload inventory")
        parent = None
        for step in steps:
            parent, record = verify_step(files, identity, seed, step, parent, external, replay)
            records.append(record)
        counts[seed] = len(steps)
    require(len({rec["initial_bf16"] for rec, *_ in records}) == 1, "Initial projected weights differ")
    require(all(sum(rec["correct"] for rec, *_ in records if rec["seed"] == seed) > 0 for seed in SEEDS),
            "Training seed with no rewards")
    rows = list(arm_rows(records))
    comparisons = [comparison(rows, step) for step in range(1, max(counts.values()) + 1)]
    complete = len(records) == 12 and {"complete.json", "metrics.csv"}.issubset(files)
    require(prefix or complete, "Archive lacks final records")
    if not complete:
        require(not {"complete.json", "metrics.csv"}.intersection(files), "Orphaned terminal artifact")
    directional_support = verify_terminal(files, rows, comparisons) if complete else None
    eval_totals = defaultdict(Counter)
    for rec, _, _, evaluation, _ in records:
        for arm, reward in evaluation.items():
            eval_totals[f"step_{rec['step']}/{arm}"].update(reward)
    with path.open("rb") as source:
        archive_hash = hashlib.file_digest(source, "sha256").hexdigest()
    if report_dir:
        require(complete, "Report verification requires the full run archive")
        verify_report(report_dir, files, archive_hash, records, comparisons)
    replay_count = validate_replay(replay_path, files, replay) if replay_path else None
    return dict(status="COMPLETE" if complete else "PARTIAL",
                archive_sha256=archive_hash, steps_per_seed=counts, arm_updates=len(rows),
                training_groups=sum(key[0] == "train" for key in replay),
                evaluation_groups=sum(key[0] == "eval" for key in replay),
                directional_support=directional_support, trajectory=comparisons,
                counts_by_training_step=[dict(seed=rec["seed"], step=rec["step"], counts=counts)
                                         for rec, _, counts, _, _ in records],
                evaluation_reward_categories=dict(eval_totals), timing=summarize_costs(records),
                npu_replay_receipts_verified=replay_count, archival_report_verified=bool(report_dir))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--inputs", type=Path, required=True,
                        help="Frozen input root with data/ and tokenizer/ directories")
    parser.add_argument("--tokenizer-dir", type=Path, help="Override the checked tokenizer directory")
    parser.add_argument("--prefix", action="store_true", help="Permit a consecutive sealed prefix")
    parser.add_argument("--replay", type=Path, help="Optional completed NPU replay JSONL output")
    parser.add_argument("--report-dir", type=Path, help="Optional report and manifest for the complete archive")
    args = parser.parse_args()
    if args.prefix and args.replay:
        parser.error("NPU replay requires the full run archive")
    external = frozen_inputs(args.inputs / "data", args.tokenizer_dir or args.inputs / "tokenizer")
    result = audit(args.archive, external, prefix=args.prefix, replay_path=args.replay, report_dir=args.report_dir)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
