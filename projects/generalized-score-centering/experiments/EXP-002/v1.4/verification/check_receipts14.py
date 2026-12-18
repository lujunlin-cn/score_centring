"""CPU-only verification and reporting for one EXP-002 v1.4 journal.

python -B check_receipts14.py --root RUN-006 --release /path/to/v1.4 \
    --phase smoke --out audit-006 [--tokenizer /path/to/tokenizer.json]

The raw checks never import the sampler, worker, encoder, decoder or VJP.
Afterward the release's stats14 produces its normal CSVs. Independent
quadratic forms and a multiplicity bootstrap check those calculations.
"""
import argparse
import ast
from bisect import bisect_right
from collections import Counter
import csv
from fractions import Fraction
from functools import lru_cache
import hashlib
import importlib.util
import itertools
import json
import math
import operator
from pathlib import Path, PurePosixPath
import re
import struct
from tempfile import TemporaryDirectory

import numpy as np


SEEDS = (2026121401, 2026121402, 2026121403)
VOCAB, EOS = 151936, 151645
INPUTS = "408473434e92b9cc3a337e637e51c0d24c2c066e2c7504b130c7d026efb339a1"
# Historical pins from v1.2/verification/check_receipts.py and its RUN-001 freeze.
SAMPLER = "3713f4c18955d0297dee4cd6beae6cc50bc67a3a41cd3620357ab0e7a805abbb"
TOKENIZER = "60c3cb348fbb2a71d4dbb6e7f341de8a20d27e46048f817b954d88037513ebdb"
TOKENIZER_FILE = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
LABELS = ("L0", "MC6.0", "MC6.1", "Ptail.0", "Ptail.1", "C23.0", "C23.1",
          "TOP32.0", "DMC6.0", "DMC6.1", "DC23.0", "DC23.1")
WIDTHS = {name: 256 if name == "TOP32.0" else 12 for name in LABELS[1:8]}
METHODS = ("L0", "MC6", "Ptail", "C23", "TOP32", "DMC6", "DC23")
CONTRASTS = (("C23", "MC6"), ("MC6", "Ptail"), ("DC23", "DMC6"))
DOMAIN = "EXP-002/v1.3"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(obj):
    return sha(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                          allow_nan=False).encode())


def read(path):
    require(path.is_file() and not path.is_symlink(), f"Missing or redirected record {path}")
    return json.loads(path.read_bytes())


def envelope(path):
    obj = read(path)
    require(set(obj) == {"data", "sha256"} and obj["sha256"] == digest(obj["data"]),
            f"Broken seal on {path}")
    return obj["data"]


def check_freeze(root, release, phase):
    freeze = read(root / "execution_freeze.json")
    body = {k: v for k, v in freeze.items() if k != "freeze_sha256"}
    require(digest(body) == freeze["freeze_sha256"], "Execution freeze digest changed")
    inputs = read(release / "inputs.json")
    require(freeze["protocol"] == inputs["version"] == "EXP-002/v1.4"
            and freeze["mode"] == phase and freeze["run"] == root.name
            and freeze["seed_slots"] == inputs["seeds"] == list(SEEDS)
            and freeze["pairs"] == ["0,1", "2,3", "4,5"]
            and freeze["losses_sha256"] == inputs["loss_file"]
            and freeze["inputs_sha256"] == INPUTS
            and sha((release / "inputs.json").read_bytes().replace(b"\r\n", b"\n")) == INPUTS
            and re.fullmatch("[0-9a-f]{40}", freeze["git_sha"]),
            "Execution identity, input pin or topology changed")
    files = freeze["files"]
    require("code/stats14.py" in files and "code/worker14.py" in files,
            "Missing worker or statistics pin")
    for name, expected in files.items():
        path = release / name
        require(path.resolve().is_relative_to(release.resolve()) and not path.is_symlink(),
                "Redirected release file")
        raw = path.read_bytes()
        require(sha(raw) == expected or sha(raw.replace(b"\r\n", b"\n")) == expected,
                f"Changed release file {name}")
    return freeze, inputs


def load_tokenizer(path):
    if path is None:
        return None
    from tokenizers import Tokenizer
    require(sha(path.read_bytes()) == TOKENIZER_FILE, "Tokenizer file changed")
    return Tokenizer.from_file(str(path))


def rendered(question):
    return (
        "<|im_start|>system\nYou are a helpful assistant. You first thinks about the reasoning "
        "process in the mind and then provides the user with the answer.<|im_end|>\n"
        f"<|im_start|>user\nUsing the numbers {question['numbers']}, create an equation that equals "
        f"{question['target']}. You can use basic arithmetic operations (+, -, *, /) and each "
        "number can only be used once. Show your work in <think> </think> tags. And return the "
        "final answer in <answer> </answer> tags, for example <answer> (1 + 2) / 3 </answer>."
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def grade(item, question):
    """Regrade archived text without executing expressions or loading model code."""
    if item["invalid_token"]:
        return "format", "invalid_token"
    answers = re.findall(r"<answer>(.*?)</answer>", item["text"], re.S)
    if not answers:
        return "format", "missing_answer"
    expr = answers[-1].strip()
    if not re.fullmatch(r"[-0-9+*/() \t\r\n]+", expr):
        return "format", "answer_format"
    numbers = []
    operations = {ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Add: operator.add,
                  ast.Sub: operator.sub, ast.UAdd: operator.pos, ast.USub: operator.neg}

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            numbers.append(node.value)
            return Fraction(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in operations:
            return operations[type(node.op)](evaluate(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in operations:
            return operations[type(node.op)](evaluate(node.left), evaluate(node.right))
        raise ValueError("Unsupported expression")

    try:
        value = evaluate(ast.parse(expr, mode="eval").body)
    except ZeroDivisionError:
        return "expression", "division_by_zero"
    except (ValueError, SyntaxError, OverflowError, RecursionError):
        return "expression", "syntax"
    if sorted(numbers) != sorted(question["numbers"]):
        return "numbers", "number_multiset"
    if value != question["target"]:
        return "math", "value"
    return "correct", "correct"


def check_trace(row, trace, question, prompt, tokenizer, seen):
    seed = row["seed"]
    sid = digest([sorted(question["numbers"]), question["target"]])
    require(row["semantic_id"] == trace["semantic_id"] == question["semantic_id"] == sid
            and row["trace_sha256"] == digest(trace) and trace["width"] == 2
            and 0 <= trace["row_error"] <= 2e-6 and len(trace["outcomes"]) == 8
            and prompt == trace["prompt"] and 1 <= len(prompt) <= 512,
            "Changed question, prompt, probability evidence or primary trace")
    if tokenizer:
        require(prompt == tokenizer.encode(rendered(question), add_special_tokens=False).ids,
                "D prompt differs from tokenization")
    lengths, rewards = [], []
    for item in trace["outcomes"]:
        ids = item["tokens"]
        require(1 <= len(ids) <= 1024 and all(type(t) is int and 0 <= t < VOCAB for t in ids)
                and EOS not in ids[:-1] and (ids[-1] == EOS or len(ids) == 1024)
                and item["truncated"] is (ids[-1] != EOS) and digest(ids) == item["token_sha256"]
                and re.fullmatch("[0-9a-f]{64}", item["q_sha256"]), "Token/EOS evidence changed")
        if tokenizer:
            text = tokenizer.decode(ids[:-1] if ids[-1] == EOS else ids, skip_special_tokens=False)
            require(text == item["text"]
                    and item["invalid_token"] is any(tokenizer.id_to_token(i) is None for i in ids),
                    "Decoded text or vocabulary flag differs")
        reason, detail = grade(item, question)
        reward = int(reason == "correct")
        require((reason, detail, reward) == (item["reason"], item["detail"], item["reward"]),
                "Incorrect reward or reason")
        rewards.append(reward)
        lengths.append(len(ids))
    synthetic = row["phase"] == "smoke" and len(set(rewards)) == 1
    scores = [1] + [0]*7 if synthetic else rewards
    require(lengths == row["lengths"] and sum(lengths) == row["valid_tokens"] == trace["valid_tokens"]
            and trace["q_sha256"] == digest([o["q_sha256"] for o in trace["outcomes"]])
            and rewards == row["rewards"] == trace["rewards"]
            and trace["advantages"] == [2*x - sum(rewards)/4 for x in rewards]
            and row["smoke_coefficients"] is synthetic
            and row["coefficients"] == [(8*x - sum(scores))/56 for x in scores],
            "Changed lengths, rewards, advantages or gradient coefficients")
    require(len(trace["rng"]["streams"]) == len(trace["normalization"]) == len(trace["seeds"]) == 4,
            "Missing primary RNG or normalization evidence")
    for i, stream in enumerate(trace["rng"]["streams"]):
        key = int(digest(["v1.0", seed, "probe", sid, 2*i])[:16], 16) % (1 << 63)
        pair = lengths[2*i:2*i+2]
        n = max(pair)
        draws = 16 * math.ceil(n/16)
        require(key not in seen and stream["seed"] == trace["seeds"][i] == key
                and stream["device"] == "npu:0" and stream["draws"] == draws
                and bytes.fromhex(stream["start"]) == struct.pack("<QQ", key, 0)
                and bytes.fromhex(stream["end"]) == struct.pack("<QQ", key, 12*draws),
                "Primary RNG state changed or reused")
        seen.add(key)
        norm = trace["normalization"][i]
        require(norm["lengths"] == pair and norm["shape"] == [n, 2, VOCAB]
                and all(re.fullmatch("[0-9a-f]{64}", norm[name])
                        for name in ("raw_sha256", "effective_sha256")), "Probability block changed")
        for name in ("normalization_error", "rounding_error"):
            values = np.asarray(norm[name])
            require(values.shape == (n, 2) and np.max(np.abs(values)) <= 2e-6,
                    "Sampler probability tolerance exceeded")
    domain = f"{DOMAIN}/key/{row['phase']}/{seed}/{row['split_index']}/{sid}"
    key = digest([sha(domain.encode()), digest(trace)])
    require(key == row["aux_key"] and key not in seen, "Incorrect or reused auxiliary stream key")
    seen.add(key)


def subset(rank, size, universe):
    """Invert a combinadic using successive binomial thresholds."""
    result = []
    for n in range(size, 0, -1):
        last = bisect_right(range(universe), rank, key=lambda x: math.comb(x, n)) - 1
        result.append(last)
        rank -= math.comb(last, n)
        universe = last
    require(rank == 0, "Invalid subset rank")
    return tuple(reversed(result))


def composition(rank, total, size, minimum):
    slots = total - minimum * size + size - 1
    bars = (-1, *subset(rank, size - 1, slots), slots)
    return tuple(b-a-1+minimum for a, b in itertools.pairwise(bars))


def decode(packet, copies):
    """Read little-endian mixed-radix ranks without the production codec."""
    require(len(packet) == 12, "Truncated packet")
    index = int.from_bytes(packet, "little")
    for size in range(1, 7):
        nk = math.comb(5, size-1)
        nt = math.comb(copies * (6-size) + size - 1, size-1)
        count = math.comb(VOCAB, size) * nk * nt
        if index < count:
            support, rest = divmod(index, nk * nt)
            original, extra = divmod(rest, nt)
            return (subset(support, size, VOCAB), composition(original, 6, size, 1),
                    composition(extra, 6 * copies, size, copies))
        index -= count
    raise ValueError("Packet outside frozen state space")


def uniforms(key, replica, position, purpose, n):
    name = f"{DOMAIN}/{key}/{replica}/{position}/{purpose}"
    seed = int.from_bytes(hashlib.sha256(name.encode()).digest(), "little")
    bits = np.random.PCG64(seed).random_raw(n)
    return (bits >> 11).astype("<f8") / (1 << 53)


@lru_cache(maxsize=6)
def histograms(size):
    cuts = itertools.combinations(range(1, 6), size-1)
    values = np.array([[b-a for a, b in itertools.pairwise((0, *cut, 6))] for cut in cuts])
    normalizers = np.array([math.prod(math.factorial(i) for i in v) for v in values])
    return values, normalizers


def check_resamples(ids, extra, draws, logs, known):
    """Only decide T when disclosed masses and uniforms identify all 23 draws.

    Each rounded head log is bracketed by neighboring FP32 values. Cancelling
    one factor per ID leaves weight degree 6 - |S|. Thus CDF uncertainty is
    bounded by the maximal weight ratio (rounded logs plus FP64 arithmetic).
    """
    if len(ids) in (1, 6):
        return "deterministic_support"
    if any(i not in logs and i not in known for i in ids):
        return "undisclosed_mass"
    logq = np.array([math.log(known[i]) if i in known else logs[i] for i in ids])
    error = max((abs(float(np.spacing(np.float32(logs[i])))) for i in ids if i not in known),
                default=0.)
    counts, factors = histograms(len(ids))
    weights = np.exp((counts - 1) @ (logq - logq.max())) / factors
    cdf = weights.cumsum()
    cdf /= cdf[-1]
    margin = math.expm1(2 * (6-len(ids)) * error) + 1e-12
    if np.any(np.abs(draws[:, None] - cdf[None, :-1]) <= margin):
        return "ambiguous_rounding"
    indices = np.searchsorted(cdf, draws, side="right")
    require(tuple(counts[indices].sum(axis=0)) == extra, "Conditional count replay mismatch")
    return "verified_resampling"


def check_block(block, wire, row, trace, i, totals):
    lengths = row["lengths"]
    left, right = lengths[2*i:2*i+2]
    start = sum(lengths[:2*i])
    positions = [start + lane*left + t for t in range(max(left, right))
                 for lane, length in enumerate((left, right)) if t < length]
    n = len(positions)
    require(block["pair"] == i and block["positions"] == positions and block["rows"] == n
            and block["vocab"] == VOCAB and 0 <= block["q_row_error"] <= 2e-6
            and len(block["main_q"]) == n and 0 <= block["cutoff_ties"] <= n
            and 0 <= block["q_zeros"] <= n * (VOCAB - 32)
            and block["uniforms_per_replica"] == dict(winners=6*n, conditional=23*n)
            and all(re.fullmatch("[0-9a-f]{64}", block[k]) for k in ("q_sha256", "logits_sha256")),
            "Invalid behavior, learner or position evidence")
    for label, width in WIDTHS.items():
        packed = np.frombuffer(wire[label], dtype=np.uint8).reshape(-1, width)[positions]
        require(len(packed) * width == block["wire_bytes"][label]
                and sha(packed) == block["wire_sha256"][label], "Wire permutation mismatch")
    stream = hashlib.sha256()
    support_sizes = [[0]*6 for _ in range(2)]
    actions = [token for item in trace["outcomes"] for token in item["tokens"]]
    for pos, mass in zip(positions, block["main_q"], strict=True):
        head = wire["TOP32.0"][256*pos:256*(pos+1)]
        logs = dict(struct.iter_unpack("<if", head))
        ordered = list(logs.values())
        require(len(logs) == 32 and min(logs) >= 0 and max(logs) < VOCAB
                and all(math.isfinite(x) and x <= 0 for x in ordered)
                and ordered == sorted(ordered, reverse=True), "Invalid TOP32 record")
        hits = [struct.unpack_from("<id", wire[f"Ptail.{j}"], 12*pos) for j in (0, 1)]
        known = {}
        for token, q in [(actions[pos], mass), *hits]:
            require(0 < q <= 1 and q == known.setdefault(token, q), "Conflicting hit probability")
            rounded = float(np.float32(math.log(q)))
            require(rounded == logs[token] if token in logs else rounded <= ordered[-1],
                    "Disclosed mass contradicts TOP32")
        for replica, (first, _) in enumerate(hits):
            packet = slice(12*pos, 12*(pos+1))
            ids, counts, _ = decode(wire[f"MC6.{replica}"][packet], 0)
            support, original, extra = decode(wire[f"C23.{replica}"][packet], 23)
            require((ids, counts) == (support, original) and first in ids,
                    "MC6/C23 histogram or Ptail support mismatch")
            support_sizes[replica][len(ids)-1] += 1
            winners = uniforms(row["aux_key"], replica, pos, "winners", 6)
            draws = uniforms(row["aux_key"], replica, pos, "conditional", 23)
            stream.update(winners)
            stream.update(draws)
            # A histogram alone cannot identify the order of the six draws.
            # The first-draw witness is checked for support membership and its
            # disclosed mass. Its exact inverse-CDF position remains private.
            require(first in ids, "Ptail first draw is outside MC6 support")
            totals[check_resamples(ids, extra, draws, logs, known)] += 1
            totals["ptail_hits_in_top32"] += int(first in logs)
            totals["histogram_pairs"] += 1
    require(block["support_sizes"] == support_sizes and block["aux_sha256"] == stream.hexdigest(),
            "Support histogram or auxiliary RNG digest changed")


def files(folder):
    require(folder.is_dir() and not folder.is_symlink(), "Missing or redirected payload")
    names = {"cost.json", "auxiliary.json"} | {k.replace(".", "_") + ".bin" for k in WIDTHS}
    found = list(folder.iterdir())
    require({p.name for p in found} == names and all(p.is_file() and not p.is_symlink() for p in found),
            "Unexpected payload inventory")
    return {p.name: sha(p.read_bytes()) for p in found}


def check_payload(folder, row, trace, totals):
    hashes = files(folder)
    proof = read(folder / "auxiliary.json")
    cost = read(folder / "cost.json")
    require(hashes == row["payload_files"] and digest(proof) == row["aux_sha256"]
            and proof["payload_sha256"] == {name: h for name, h in hashes.items() if name.endswith(".bin")}
            and proof["key"] == row["aux_key"] and len(proof["blocks"]) == 4
            and cost == dict(timing=row["timing"], serialization_s=row["serialization_s"])
            and row["audit_json_bytes"] == sum((folder / k).stat().st_size for k in hashes if k.endswith(".json")),
            "Payload, proof or timing digest mismatch")
    n = row["valid_tokens"]
    charges = dict(lengths=row["lengths"], valid_tokens=n, conditional_resamples=23*n,
                   audit_replica_bytes=36*n, wire_bytes=328*n,
                   auxiliary_calls=dict(L0=0, MC6=6*n, C23=6*n, Ptail=n, TOP32=0),
                   payload_bytes=dict(L0=4*VOCAB*n, TOP32=256*n, Ptail=12*n, MC6=12*n, C23=12*n))
    require(all(row[k] == proof[k] == v for k, v in charges.items()), "Incorrect byte or call accounting")
    wire = {k: (folder / (k.replace(".", "_") + ".bin")).read_bytes() for k in WIDTHS}
    require(all(len(wire[k]) == width*n for k, width in WIDTHS.items()), "Payload length mismatch")
    require(len(row["timing"]) == 4 and len(row["hbm_peak_bytes"]) == 2
            and min(row["hbm_peak_bytes"]) > 0 and row["max_rss_kib"] > 0
            and row["elapsed_s"] >= row["sample_s"] + row["gram_s"] >= 0, "Missing timing evidence")
    expected = set(LABELS) if any(row["coefficients"]) else set()
    for i, (block, timing) in enumerate(zip(proof["blocks"], row["timing"], strict=True)):
        require(timing["pair"] == i and timing["device"] == f"npu:{i%2}"
                and timing["valid_tokens"] == block["rows"] and timing["sum_error"] >= 0
                and set(timing["vjp_s"]) == set(timing["cotangent_s"]) == expected
                and all(t > 0 for t in timing["vjp_s"].values())
                and (timing["jax_s"] > 0) == bool(expected), "Missing full VJP or JAX evidence")
        check_block(block, wire, row, trace, i, totals)
        totals["vjp_calls"] += len(expected)


def replay(folder, row):
    record = envelope(folder / "verified.json")
    require(not folder.is_symlink() and record["execution"] == row["execution"]
            and record["row_sha256"] == digest(row) and record["replay_s"] > 0
            and record["trace_sha256"] == row["trace_sha256"] == digest(envelope(folder / "trace.json"))
            and record["aux_sha256"] == row["aux_sha256"] and record["pid"] != row["pid"]
            and type(record["pid"]) is int and record["pid"] > 0, "Replay identity mismatch")
    payload = files(folder / "payload")
    require(record["replay_files"] == payload
            and all(h == row["payload_files"][k] for k, h in payload.items() if k != "cost.json"),
            "Replayed bytes changed")
    return record["pid"]


def check_seed(root, seed, phase, inputs, execution, tokenizer, seen, totals):
    case = root / "seeds" / str(seed)
    journal = case / phase
    limit = 1 if phase == "smoke" else 8
    other = "development" if phase == "smoke" else "smoke"
    require(not case.is_symlink() and not journal.is_symlink() and not (case / other).exists(),
            "Redirected or mixed-phase journal")
    paths = sorted(journal.glob("row_*.json"))
    seal = case / "finished.json"
    if not (case / "policies.json").exists():
        require(not paths and not seal.exists(), "Missing seed policy")
        return [], []
    policy = envelope(case / "policies.json")
    snap = inputs["snapshots"][str(seed)]
    prompts = policy.get("prompts")
    if isinstance(prompts, dict):
        prompts = prompts.get(phase)
    require(policy["execution"] == execution and policy.get("phase", phase) == phase
            and isinstance(prompts, list)
            and policy["model"] == "Qwen3-0.6B" and policy["snapshot_sha256"] == snap["sha256"]
            and policy["learner"] == snap["state"]["bf16_sha256"] and snap["parameters"] == 596049920
            and policy["sampler"] == SAMPLER and policy["tokenizer"] == TOKENIZER
            and policy["primary_stream"] == ["v1.0", "probe"] and policy["inputs_sha256"] == INPUTS
            and len(prompts) == limit,
            "Seed, phase, A32, sampler or tokenizer changed")
    require(len(paths) <= limit and not (journal / "attempts").is_symlink()
            and not (journal / "replays").is_symlink(), "Unexpected or linked attempts")
    rows, replays = [], []
    previous = digest(policy)
    for i, path in enumerate(paths):
        row = envelope(path)
        split = 0 if phase == "smoke" else 544 + SEEDS.index(seed)*8 + i
        require(path.name == f"row_{i:03d}.json" and row["previous"] == previous
                and row["index"] == i and row["split_index"] == split and row["phase"] == phase
                and row["seed"] == seed and row["execution"] == execution
                and type(row["pid"]) is int and row["pid"] > 0, "Broken chain, index or execution")
        rel = PurePosixPath("seeds", str(seed), phase, "attempts")
        attempt = PurePosixPath(row["trace_path"]).parent
        require(attempt.parent == rel and re.fullmatch(f"{i:03d}_[0-9a-f]{{32}}", attempt.name)
                and row["trace_path"] == (attempt / "trace.json").as_posix()
                and row["payload_path"] == (attempt / "payload").as_posix()
                and not (root / attempt).is_symlink(), "Invalid attempt reference")
        trace = envelope(root / row["trace_path"])
        question = inputs[phase][str(split)]
        check_trace(row, trace, question, prompts[i], tokenizer, seen)
        check_payload(root / row["payload_path"], row, trace, totals)
        totals["synthetic_groups"] += int(row["smoke_coefficients"])
        previous = digest(row)
        rows.append(row)
    for marker in sorted((journal / "replays").glob("*/verified.json")):
        name = marker.parent.name
        require(re.fullmatch(r"\d{3}_[0-9a-f]{32}", name) and int(name[:3]) < len(rows),
                "Replay without matching committed row")
        index = int(name[:3])
        row = rows[index]
        pid = replay(marker.parent, row)
        replays.append(dict(seed=seed, index=index, worker_pid=row["pid"], replay_pid=pid))
    if seal.exists():
        require(len(rows) == limit and envelope(seal) == dict(
            execution=execution, seed=seed, rows=[digest(r) for r in rows]), "Final seed seal mismatch")
        require(phase != "smoke" or replays, "Smoke sealed without a verified restart")
        totals["sealed_seeds"] += 1
    return rows, replays


def quadratic_checks(row):
    """Use exact signed contrasts on archived FP64 values, independent of stats14."""
    require(tuple(row["labels"]) == LABELS, "Unexpected Gram columns")
    matrix = np.asarray(row["gram"], dtype=float)
    require(matrix.shape == (12, 12) and np.isfinite(matrix).all(), "Invalid Gram")
    norms = np.diag(matrix)
    require(np.all(norms >= 0) and (norms[0] > 0 if any(row["coefficients"]) else not matrix.any()),
            "Unexpected energy for reward coefficients")
    nonzero = norms > 0
    if np.any(nonzero):
        scale = np.sqrt(norms[nonzero])
        corr = matrix[np.ix_(nonzero, nonzero)] / np.outer(scale, scale)
        require(not matrix[~nonzero].any() and not matrix[:, ~nonzero].any()
                and np.max(np.abs(corr-corr.T)) <= 1e-9
                and np.linalg.eigvalsh((corr+corr.T)/2)[0] >= -1e-9, "Invalid Gram geometry")
    gram = [[Fraction(float(v)) for v in line] for line in matrix]

    def inner(x, y):
        return sum(a*b*(gram[i][j] + gram[j][i])/2 for i, a in x.items() for j, b in y.items())

    def error(method, replica):
        if method == "L0":
            return {}
        index = LABELS.index(f"{method}.{0 if method == 'TOP32' else replica}")
        return {index: 1} if method.startswith("D") else {index: 1, 0: -1}

    result = {}
    for method in METHODS:
        a, b = (error(method, j) for j in (0, 1))
        aa, bb, cross = inner(a, a), inner(b, b), inner(a, b)
        mse = (aa + bb) / 2
        require(min(aa, bb, mse-cross) >= 0, "Negative squared distance")
        result[method] = (float(mse), float(cross), float(mse-cross))
    diagnostics = {}
    for replica in (0, 1):
        for path, prefix in (("direct", ""), ("difference", "D")):
            m = error(prefix + "MC6", replica)
            c = error(prefix + "C23", replica)
            delta = Counter(m)
            delta.subtract(c)
            reduction = inner(m, m) - inner(c, c)
            distance, cross = inner(delta, delta), inner(delta, c)
            require(distance >= 0 and reduction == distance + 2*cross, "Cross-term identity failed")
            diagnostics[replica, path] = tuple(map(float, (reduction, distance, cross)))
    return result, diagnostics


def table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_number(actual, expected, name):
    if expected is None:
        require(actual in (None, ""), f"Expected undefined {name}")
    else:
        require(actual not in (None, "") and math.isclose(float(actual), expected, rel_tol=2e-12,
                abs_tol=1e-12 if name == "gain" else 0), f"Independent {name} mismatch")


def bootstrap_checks(mse, summary, folder):
    """Pair the 24 original prompts by multiplicities, retaining all zero draws."""
    rng = np.random.Generator(np.random.PCG64(20261217))
    indices = rng.integers(0, 8, (5000, 3, 8), dtype=np.int64)
    require(sha(indices.astype("<i8").tobytes()) == summary["bootstrap"]["indices_sha256"],
            "Wrong paired bootstrap stream")
    weights = np.array([np.bincount(draw, minlength=8) for draw in indices.reshape(-1, 8)])
    resampled = weights.reshape(5000, 24) @ mse / 24
    bootstrap = table(folder / "bootstrap.csv")
    require(len(bootstrap) == 5000 and all(int(r["draw"]) == i for i, r in enumerate(bootstrap)),
            "Bootstrap missing or reordered")
    deletions = table(folder / "sensitivity.csv")
    worst = table(folder / "worst.csv")
    require(len(deletions) == 27 * len(CONTRASTS) and len(worst) == 5 * len(CONTRASTS),
            "Missing deletion or worst-group statistics")
    for candidate, baseline in CONTRASTS:
        name = f"{candidate}_vs_{baseline}"
        comp = summary["comparisons"]["development"][name]
        a, b = METHODS.index(candidate), METHODS.index(baseline)

        def gain(values):
            return float(1 - values[a] / values[b]) if values[b] > 0 else None

        check_number(comp["gain"], gain(mse.mean(axis=0)), "gain")
        valid = []
        for saved, sample in zip(bootstrap, resampled, strict=True):
            value = gain(sample)
            check_number(saved[name], value, "gain")
            if value is not None:
                valid.append(value)
        require(comp["valid_resamples"] == len(valid) and comp["invalid_resamples"] == 5000-len(valid),
                "Wrong zero-denominator count")
        if valid:
            for lo, hi in zip(comp["ci95"], np.quantile(valid, [.025, .975]), strict=True):
                check_number(lo, hi, "gain")
        else:
            require(comp["ci95"] is None, "Interval without valid draws")
        by_seed = mse.reshape(3, 8, -1)
        by_key = {(int(r["seed"]), r["delete"], r["index"]): r["gain"]
                  for r in deletions if r["comparison"] == name}
        for slot, seed in enumerate(SEEDS):
            means = by_seed.mean(axis=1)
            check_number(comp["seed_gains"][slot], gain(means[slot]), "gain")
            check_number(by_key[seed, "seed", ""], gain(np.delete(means, slot, 0).mean(axis=0)), "gain")
            for index in range(8):
                means[slot] = np.delete(by_seed[slot], index, 0).mean(axis=0)
                check_number(by_key[seed, "group", str(index)], gain(means.mean(axis=0)), "gain")
        order = sorted(range(24), key=lambda i: mse[i, b] - mse[i, a])
        require([int(r["split_index"]) for r in worst if r["comparison"] == name]
                == [544+i for i in order[:5]], "Worst-group ordering changed")


def verify_statistics(rows, summary, folder):
    risk_table = table(folder / "groups.csv")
    checks = table(folder / "diagnostics.csv")
    require(len(risk_table) == len(rows) * len(METHODS) and len(checks) == 4 * len(rows),
            "Missing group metrics or cross terms")
    risks = {(int(r["seed"]), int(r["index"]), r["method"]): r for r in risk_table}
    diagnostics = {(int(r["seed"]), int(r["index"]), int(r["replica"]), r["path"]): r for r in checks}
    mse = []
    for row in rows:
        seed, index = row["seed"], row["index"]
        values, identities = quadratic_checks(row)
        for method, triple in values.items():
            actual = risks[seed, index, method]
            for key, value in zip(("mse", "bias2", "variance"), triple, strict=True):
                check_number(actual[key], value, key)
        mse.append([values[method][0] for method in METHODS])
        for (replica, path), triple in identities.items():
            actual = diagnostics[seed, index, replica, path]
            keys = ("mse_reduction", "mc6_minus_c23_norm2", "cross")
            for key, value in zip(keys, triple, strict=True):
                check_number(actual[key], value, key)
    if len(rows) == 24:
        bootstrap_checks(np.array(mse), summary, folder)
    else:
        require(summary["bootstrap"]["draws"] == 0, "Bootstrap without 24 development groups")


def report(rows, audit, summary):
    smoke = audit["phase"] == "smoke"
    scope = "工程题跨进程重放" if smoke else "固定 A32 的 24 题开发验证"
    lines = [f"# EXP-002 v1.4 · {scope}", "",
             f"**{audit['status']}**　{audit['run']}，三对逻辑卡，零参数更新。"
             f"已核对 {len(rows)}/{audit['planned_groups']} 组，{8*len(rows)} 条回答，"
             f"{audit['checks']['sealed_seeds']}/3 份种子封条，{len(audit['replays'])} 份重放收据。", "",
             "| 种子 | 组 | 正确 | 混合组 | 工程代用组 | 有效 token | 累计测量秒 | 单卡峰值 GiB | 进程峰值 GiB |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for seed in SEEDS:
        group = [r for r in rows if r["seed"] == seed]
        if group:
            lines.append(f"| {seed} | {len(group)} | {sum(sum(r['rewards']) for r in group)} | "
                         f"{sum(len(set(r['rewards'])) > 1 for r in group)} | "
                         f"{sum(r['smoke_coefficients'] for r in group)} | "
                         f"{sum(r['valid_tokens'] for r in group)} | {sum(r['elapsed_s'] for r in group):.2f} | "
                         f"{max(max(r['hbm_peak_bytes']) for r in group)/2**30:.2f} | "
                         f"{max(r['max_rss_kib'] for r in group)/2**20:.2f} |")
    if smoke:
        lines.extend(["", "工程题用于核对 12 方向整组反向和新进程重放。恒奖时采用协议指定的代用系数，表内正确数取原始奖励。"])
    elif audit["status"] == "COMPLETE":
        def percent(x):
            return "未定义" if x is None else f"{100*x:.4f}%"

        lines.extend(["", "## 开发题描述性比较", "",
                      "| 对比 | 逐种子降幅 | 等种子降幅 | 95% 配对区间 | 无效重抽 |",
                      "|---|---|---:|---|---:|"])
        for name, data in summary["comparisons"]["development"].items():
            gains = " / ".join(map(percent, data["seed_gains"]))
            bounds = " 至 ".join(map(percent, data["ci95"])) if data["ci95"] else "未定义"
            lines.append(f"| {name} | {gains} | {percent(data['gain'])} | {bounds} | "
                         f"{data['invalid_resamples']} |")
        lines.extend(["", f"双路径判读为 {summary['primary']['decision']}。"
                      "以各题两复本平方误差均值计算风险，种子内等题再等种子。"
                      "5% 为描述性参照。95% 区间来自种子内 5,000 次题级重抽。"
                      "逐题删除、删种子及最差五题见 sensitivity.csv 和 worst.csv。"])
    else:
        lines.extend(["", "种子封条或题目尚未齐备，整组比较与配对重抽待完成。"])
    counts = audit["checks"]
    lines.extend(["", "## 证据范围", "",
                  f"核对了 {counts['histogram_pairs']} 对 MC6/C23 码字和 {counts['vjp_calls']} 次反向计时。"
                  f"条件重抽可独立复原 {counts['verified_resampling']} 份，支持集唯一决定 "
                  f"{counts['deterministic_support']} 份，另有 {counts['undisclosed_mass']} 份缺少尾部概率，"
                  f"{counts['ambiguous_rounding']} 份受对数概率舍入影响。", "",
                  "每个有效位置，MC6 与 C23 各 12 B、六抽，C23 编码端另作 23 次条件重抽。"
                  "Ptail 为 12 B、一次抽取。TOP32 为 256 B。完整 FP32 行等价 607,744 B。"
                  "两复本全部实存载荷合计 328 B，审计文件另计。", "",
                  "重算基于封存的 Gram、轨迹、消息及字节摘要。重放检验主轨迹及载荷。"
                  "完整行为概率行和全部参数向量仅以运行端收据为据。"
                  + ("已用固定分词器复核 D 提示和回答文本。" if audit["tokenizer_verified"]
                     else "本次按已存文本和 token 摘要复核，尚待带分词器重解码。"), "",
                  f"运行代码 `{audit['git_sha']}`，执行身份 `{audit['execution']}`。", ""])
    return "\n".join(lines)


def audit(root, release, phase, out, tokenizer=None):
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    freeze, inputs = check_freeze(root, release, phase)
    execution = digest(freeze)
    tokenizer = load_tokenizer(tokenizer)
    seeds = root / "seeds"
    if seeds.exists():
        require(not seeds.is_symlink() and {p.name for p in seeds.iterdir()} <= set(map(str, SEEDS)),
                "Unexpected seed directory")
    rows, replays, seen = [], [], set()
    totals = Counter(dict.fromkeys(("sealed_seeds", "synthetic_groups", "histogram_pairs",
                                    "undisclosed_mass", "ambiguous_rounding", "deterministic_support",
                                    "verified_resampling", "vjp_calls"), 0))
    for seed in SEEDS:
        try:
            group, receipts = check_seed(root, seed, phase, inputs, execution, tokenizer, seen, totals)
        except (ValueError, KeyError, OSError, TypeError, IndexError) as error:
            raise ValueError(f"{seed}/{phase}: {error}") from error
        rows.extend(group)
        replays.extend(receipts)
    planned = 3 if phase == "smoke" else 24
    complete = totals["sealed_seeds"] == 3 and len(rows) == planned
    result = dict(status="COMPLETE" if complete else "PARTIAL", phase=phase, run=freeze["run"],
                  execution=execution, git_sha=freeze["git_sha"], checker_sha256=sha(Path(__file__).read_bytes()),
                  tokenizer_verified=tokenizer is not None, groups=len(rows), planned_groups=planned,
                  rows_sha256=digest([digest(r) for r in rows]), checks=dict(totals), replays=replays)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        folder = Path(temp) / "verified"
        summary = None
        if rows and (complete or len(rows) < planned):
            spec = importlib.util.spec_from_file_location("stats14", release / "code/stats14.py")
            stats = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(stats)
            summary = stats.summarize(rows, folder)
            require(summary["phase"] == phase and summary["status"] == result["status"],
                    "Analysis coverage mismatch")
            verify_statistics(rows, summary, folder)
        else:
            # The last row can precede the final seal. Do not publish a
            # complete bootstrap in this interruption window.
            folder.mkdir()
            with (folder / "metrics.csv").open("x", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(["phase", "seed", "index", "method", "mse", "bias2", "variance"])
                for row in rows:
                    for method, values in quadratic_checks(row)[0].items():
                        writer.writerow([phase, row["seed"], row["index"], method, *values])
        (folder / "verification.json").write_text(json.dumps(result, indent=2, sort_keys=True,
            allow_nan=False) + "\n", encoding="utf-8", newline="\n")
        (folder / "report.md").write_text(report(rows, result, summary), encoding="utf-8", newline="\n")
        folder.rename(out)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--phase", choices=("smoke", "development"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, help="Optional pinned Qwen3-0.6B tokenizer.json")
    result = audit(**vars(parser.parse_args()))
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    raise SystemExit(0 if result["status"] == "COMPLETE" else 2)
