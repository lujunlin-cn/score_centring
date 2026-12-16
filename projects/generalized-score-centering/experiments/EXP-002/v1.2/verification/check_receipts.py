"""Independent CPU audit of sealed EXP-002 v1.2 groups and emitted bytes.

Usage: python -B check_receipts.py RUN-001 --analysis snapshot_28 --counts 9 9 10
       python -B check_receipts.py smoke-r1 --smoke
Pass --tokenizer /path/to/tokenizer.json to decode all tokens offline.
The script never imports the worker, estimator, training or analysis code.
"""
import argparse
import ast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import struct

import numpy as np

HERE = Path(__file__).resolve().parents[1]
SEEDS = (2026121401, 2026121402, 2026121403)
VOCAB = 151936
EOS = 151645
WIDTH = dict(MC=4, G=4, P=12, Ptail=12, J=12, TOP32=384, C24=3, C32=4)
RANDOM = ("MC", "G", "Ptail", "J", "C24", "C32", "MC24", "MC32")
METHODS = ("L0", "P", *RANDOM, "TOP32")
CONTRASTS = {"C24": "MC24", "C32": "MC32", "G": "MC", "P": "MC", "J": "MC",
             "TOP32": "MC", "Ptail": "MC", "MC24": "MC", "MC32": "MC"}
LABELS = ["L0", *(f"{m}.{j}" for m in RANDOM for j in range(2)), "TOP32.0"]
RISKS = ("mse", "bias2", "variance")
ID_PROB = np.dtype([("id", "<u4"), ("prob", "<f8")])
PHASES = {"cal": (416, 8), "confirm": (448, 32), "smoke": (0, 1)}
BOOTSTRAP_PIN = "6af39af1a6f1a9568ad0fd04eab5fed220353659aac9f0cac7e7d15841214c27"
SMOKE_ROW = "6e1ecaf7a4fe4acfdfdd30345e560f90d9c049edcc2139e5c8a007e1a345c0da"
CALIBRATION = "8a5aa47774aeee63d0bf58959c45901c486a06d2781dc391c8e62d6065118327"
EXECUTION = {
    False: "1d195a6f1007f64e07e1eb46db77c5f348ef9497876642d9312b4d6d4e6a75d1",
    True: "b80583eb00bc609280555896c792197c81b421350fb02ea3c61f11fb0d6eb0ec",
}
# Initial BF16 parameter tensor digest and runtime vocabulary/template identity,
# checked against all three v1.1 RUN-002 policy receipts.
INITIAL = "3713f4c18955d0297dee4cd6beae6cc50bc67a3a41cd3620357ab0e7a805abbb"
TOKENIZER = "60c3cb348fbb2a71d4dbb6e7f341de8a20d27e46048f817b954d88037513ebdb"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(obj):
    return sha(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                          allow_nan=False).encode())


def read(path):
    return json.loads(path.read_bytes())


def envelope(path):
    obj = read(path)
    require(set(obj) == {"data", "sha256"} and obj["sha256"] == digest(obj["data"]),
            f"Unsealed or altered receipt {path}")
    return obj["data"]


def check_hash(value):
    require(re.fullmatch(r"[0-9a-f]{64}", value), "Invalid SHA-256 field")


def close(actual, expected, context):
    if expected is None:
        require(actual in ("", None), f"Expected undefined {context}")
        return
    require(math.isclose(float(actual), expected, rel_tol=2e-10, abs_tol=1e-10),
            f"{context} differs: {actual} vs {expected}")


def check_inputs(root, smoke, tokenizer_path):
    freeze = read(root / "execution_freeze.json")
    require(digest(freeze) == EXECUTION[smoke] and freeze["smoke"] is smoke,
            "Unexpected execution freeze, phase or run")
    files = {"protocol_freeze.md": "protocol_sha256", "inputs.json": "inputs_sha256"}
    if not smoke:
        require(freeze["smoke_evidence"]["row_sha256"] == SMOKE_ROW, "Unexpected smoke evidence")
        files["implementation_audit.md"] = "review_sha256"
    for name, key in files.items():
        raw = (HERE / name).read_bytes().replace(b"\r\n", b"\n")
        require(sha(raw) == freeze[key], f"Frozen input changed: {name}")
    inputs = read(HERE / "inputs.json")
    for seed in SEEDS:
        entry = inputs["snapshots"][str(seed)]
        require(entry["sha256"] == freeze["snapshots"][str(seed)] and entry["tensors"] == 310
                and entry["parameters"] == 596049920, "A32 input mismatch")
    if tokenizer_path is None:
        return inputs, None
    from tokenizers import Tokenizer
    require(sha(tokenizer_path.read_bytes()) == freeze["model_files"]["tokenizer.json"],
            "Tokenizer file changed")
    return inputs, Tokenizer.from_file(str(tokenizer_path))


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


def grade(text, invalid, question):
    if invalid:
        return "format", "invalid_token"
    matches = re.findall("<answer>(.*?)</answer>", text, flags=re.S)
    if not matches:
        return "format", "missing_answer"
    expr = matches[-1].strip()
    if not re.fullmatch(r"[-\d+*/() \t\r\n]+", expr, re.ASCII):
        return "format", "answer_format"
    digits = []

    def calc(node):
        match node:
            case ast.Constant(value=n) if type(n) is int:
                digits.append(n)
                return Fraction(n)
            case ast.UnaryOp(op=ast.UAdd(), operand=x):
                return calc(x)
            case ast.UnaryOp(op=ast.USub(), operand=x):
                return -calc(x)
            case ast.BinOp(left=x, op=ast.Add(), right=y):
                return calc(x) + calc(y)
            case ast.BinOp(left=x, op=ast.Sub(), right=y):
                return calc(x) - calc(y)
            case ast.BinOp(left=x, op=ast.Mult(), right=y):
                return calc(x) * calc(y)
            case ast.BinOp(left=x, op=ast.Div(), right=y):
                return calc(x) / calc(y)
            case _:
                raise ValueError("Unsupported operation")

    try:
        answer = calc(ast.parse(expr, mode="eval").body)
    except ZeroDivisionError:
        return "expression", "division_by_zero"
    except (SyntaxError, RecursionError, OverflowError, ValueError):
        return "expression", "syntax"
    if sorted(digits) != sorted(question["numbers"]):
        return "numbers", "number_multiset"
    if answer != question["target"]:
        return "math", "value"
    return "correct", "correct"


def check_trace(row, trace, question, prompt, tokenizer, seen):
    seed = row["seed"]
    sid = digest([sorted(question["numbers"]), question["target"]])
    require(sid == question["semantic_id"] == row["semantic_id"] == trace["semantic_id"]
            and row["trace_sha256"] == digest(trace), "Question or trace changed")
    require(len(trace["outcomes"]) == len(row["rewards"]) == 8 and trace["width"] == 2
            and 0 <= trace["row_error"] <= 2e-6 and trace["prompt"] == prompt,
            "Group identity, row sum or width")
    if tokenizer:
        require(tokenizer.encode(rendered(question), add_special_tokens=False).ids == prompt,
                "Rendered D prompt differs")
    outcomes = trace["outcomes"]
    rewards = []
    lengths = []
    for item in outcomes:
        ids = item["tokens"]
        require(1 <= len(ids) <= 1024 and EOS not in ids[:-1]
                and (ids[-1] == EOS or len(ids) == 1024)
                and item["truncated"] is (ids[-1] != EOS)
                and all(type(x) is int and 0 <= x < VOCAB for x in ids)
                and item["token_sha256"] == digest(ids), "Response token/EOS mismatch")
        check_hash(item["q_sha256"])
        if tokenizer:
            text = tokenizer.decode(ids if ids[-1] != EOS else ids[:-1], skip_special_tokens=False)
            require(text == item["text"]
                    and item["invalid_token"] == any(tokenizer.id_to_token(i) is None for i in ids),
                    "Decoded response or vocabulary flag differs")
        score = grade(item["text"], item["invalid_token"], question)
        require(score == (item["reason"], item["detail"]), "Incorrect grading reason")
        rewards.append(int(score[0] == "correct"))
        lengths.append(len(ids))
    require(rewards == trace["rewards"] == row["rewards"] == [i["reward"] for i in outcomes]
            and lengths == row["lengths"] and sum(lengths) == row["valid_tokens"] == trace["valid_tokens"]
            and digest([i["q_sha256"] for i in outcomes]) == trace["q_sha256"]
            and trace["advantages"] == [2 * x - sum(rewards) / 4 for x in rewards],
            "Rewards, advantages, lengths or q digest differ")
    synthetic = row["phase"] == "smoke" and len(set(rewards)) == 1
    effective = [1] + [0] * 7 if synthetic else rewards
    require(row["smoke_coefficients"] is synthetic and
            row["coefficients"] == [(8*x - sum(effective))/56 for x in effective],
            "Unexpected gradient coefficients")
    require(len(trace["rng"]["streams"]) == len(trace["normalization"]) == len(trace["seeds"]) == 4,
            "Missing primary RNG history")
    for pair, (norm, stream) in enumerate(zip(trace["normalization"], trace["rng"]["streams"])):
        main = int(digest(["v1.0", seed, "probe", sid, 2*pair])[:16], 16) % (1 << 63)
        count = lengths[2*pair:2*pair+2]
        draws = 16 * math.ceil(max(count)/16)
        require(main not in seen and stream["seed"] == trace["seeds"][pair] == main
                and stream["device"] == "npu:0" and stream["draws"] == draws
                and bytes.fromhex(stream["start"]) == struct.pack("<QQ", main, 0)
                and bytes.fromhex(stream["end"]) == struct.pack("<QQ", main, 12*draws),
                "Duplicate or changed NPU stream")
        seen.add(main)
        require(norm["lengths"] == count and norm["shape"] == [max(count), 2, VOCAB],
                "Probability row shape changed")
        for k in ("raw_sha256", "effective_sha256"):
            check_hash(norm[k])
        for k in ("normalization_error", "rounding_error"):
            values = np.array(norm[k])
            require(values.shape == (max(count), 2) and np.max(np.abs(values)) <= 2e-6,
                    "Out-of-bounds sampler normalization")
    key = digest(["EXP-002/v1.2", "independent_aux", row["phase"], seed, sid,
                  digest([prompt, [i["tokens"] for i in outcomes]])])
    require(key == row["aux_key"] and key not in seen, "Changed or reused auxiliary key")
    seen.add(key)
    return Counter(i["detail"] for i in outcomes)


def generator(key, replica, label, position):
    name = f"EXP-002/v1.2/aux/{key}/{replica}/{label}/{position}"
    return np.random.PCG64(int.from_bytes(hashlib.sha256(name.encode()).digest(), "little"))


def midpoint(raw):
    return ((raw >> 12) + .5) / (1 << 52)


def clock_sample(rng, ids):
    """Look up only disclosed coordinates of an otherwise unobserved clock row."""
    times = {}
    cursor = 0
    for index in sorted(ids):
        if index < cursor:
            continue
        if index != cursor:
            rng.advance(index - cursor)
        times[index] = -math.log1p(-midpoint(rng.random_raw()))
        cursor = index + 1
    return times


def race_check(key, replica, label, pos, winner, head, mass=None):
    """Reject contradictions on the visible head, including extra MC draws.

    When an extra winner is outside the head we only know q_w <= q_(32).
    Even under this most favorable probability it must beat every head entry.
    """
    clocks = clock_sample(generator(key, replica, label, pos), [*head, winner])
    if mass is None:
        mass = head.get(winner, min(head.values()))
    require(mass > 0, "Winner outside positive support")
    t = clocks[winner] / mass
    # Guard only the arithmetic in the race inequality across ARM and x86 libm.
    require(all(t * prob <= clocks[i] * (1 + 1e-14) for i, prob in head.items()),
            f"Winner contradicts a visible competitor at {label}/{pos}")
    return t


def clock_index(bits, t, u):
    k = (1 << bits) // VOCAB - 2
    a = math.log(4096) / 4095
    if t < a or t > 4096*a:
        return k + 1
    return math.floor(k * math.log(t / a) / math.log(4096) + u)


def unpack(raw, count):
    """Read the little-endian 18-bit stream as a matrix of bit planes."""
    require(len(raw) == (18*count + 7)//8, "Packed byte count")
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")
    require(not bits[18*count:].any(), "Nonzero end padding")
    values = bits[:18*count].reshape(-1, 18) @ np.left_shift(1, np.arange(18))
    require(np.all(values < VOCAB), "Invalid 18-bit ID")
    return values


def wire_rows(wire, name, n):
    return np.frombuffer(wire[name], dtype=np.uint8).reshape(n, WIDTH[name])


def microblocks(lengths):
    offset = 0
    for i in range(0, 8, 2):
        n, m = lengths[i:i+2]
        sequence = []
        for t in range(max(n, m)):
            if t < n:
                sequence.append(offset + t)
            if t < m:
                sequence.append(offset + n + t)
        for start in range(0, len(sequence), 32):
            yield sequence[start:start+32]
        offset += n+m


def check_block(block, positions, wire, row, replica, masks, fallback):
    n = row["valid_tokens"]
    require(block["positions"] == positions and block["total_tokens"] == n
            and block["key"] == row["aux_key"] and block["replica"] == replica
            and block["vocab"] == VOCAB and block["rows"] == len(positions)
            and block["ratio"] == 4096 and block["gamma"] == 0.7378079135542791
            and block["prng"] == "PCG64_SHA256_midpoint52_log1p",
            "Block layout, auxiliary stream or estimator changed")
    for k in ("clock_sha256", "p_sha256", "q_sha256"):
        check_hash(block[k])
    require(set(block["ties"]) == {"p", "q", "extra24", "extra32"}
            and all(type(v) is int and v >= 0 for v in block["ties"].values()),
            "Missing or invalid tie count")
    require(all(0 <= block[k] <= 2.e-6 for k in ("p_row_error", "q_row_error"))
            and 0 <= block["matches"] <= len(positions), "Invalid probability quality summary")
    for method, width in WIDTH.items():
        raw = wire_rows(wire, method, n)[positions].tobytes()
        require(len(positions)*width == block["payload_bytes"][method]
                and sha(raw) == block["payload_sha256"][method], f"Block bytes of {method} changed")
    for bits in (24, 32):
        require(block["extras"][f"MC{bits}"] == int(masks[bits][positions].sum())
                and block["diagnostics"][f"C{bits}"]["fallback"] == int(fallback[bits][positions].sum()),
                "Fallback or allocation mismatch")


def head_rows(raw, n):
    values = np.frombuffer(raw, dtype=ID_PROB).reshape(n, 32)
    ids = values["id"]
    p = values["prob"]
    require(np.all(ids < VOCAB) and np.all(np.diff(np.sort(ids, axis=1).astype(int), axis=1) > 0),
            "TOP32 ID or duplicate")
    require(np.isfinite(p).all() and np.all(p >= 0.) and np.all(p.sum(axis=1) <= 1. + 1.e-14)
            and np.all(p[:, 1:] <= p[:, :-1])
            and np.all((p[:, 1:] < p[:, :-1]) | (ids[:, 1:] > ids[:, :-1])),
            "TOP32 mass/order")
    return [dict(zip(row_ids, probs)) for row_ids, probs in zip(ids.tolist(), p.tolist())]


def check_wire(row, wire, blocks, replica, head):
    n, key = row["valid_tokens"], row["aux_key"]
    require(wire["G"] == wire["MC"] and wire["J"] == wire["P"] == wire["Ptail"],
            "Shared winner disclosure changed")
    pair = np.frombuffer(wire["P"], dtype=ID_PROB)
    winners = np.frombuffer(wire["MC"], dtype="<u4")
    require(np.array_equal(pair["id"], winners) and np.all(winners < VOCAB)
            and np.all((0 < pair["prob"]) & (pair["prob"] <= 1)), "P winner or probability")
    masks, fallback, secondary = {}, {}, {}
    for bits in (24, 32):
        rng = np.random.Generator(generator(key, replica, f"perm{bits}", n))
        count = bits*n//18
        extra = np.zeros(n, dtype=np.int64)
        extra[rng.permutation(n)[:count-n]] = 1
        masks[bits] = extra
        packed = unpack(wire[f"MC{bits}"], count)
        first = np.cumsum(extra + 1) - extra - 1
        require(np.array_equal(packed[first], winners), f"MC{bits} first draw changed")
        secondary[bits] = dict(zip(np.flatnonzero(extra).tolist(), packed[first[extra == 1]+1].tolist()))
        fallback[bits] = np.zeros(n, dtype=bool)
    inside = 0
    extra_inside = 0
    for i, (winner, mass) in enumerate(pair.tolist()):
        visible = head[i]
        if winner in visible:
            require(visible[winner] == mass, "P differs from known TOP32 probability")
            inside += 1
        else:
            require(mass <= min(visible.values()), "P exceeds TOP32 floor outside head")
        t = race_check(key, replica, "primary", i, winner, visible, mass)
        for bits in (24, 32):
            label = f"C{bits}"
            dither = midpoint(generator(key, replica, label+"/dither", i).random_raw())
            width = bits//8
            word = int.from_bytes(wire[label][width*i:width*(i+1)], "little")
            index, decoded = divmod(word, VOCAB)
            require(decoded == winner and index == clock_index(bits, t, dither),
                    f"Winner/time code mismatch at {label}/{i}")
            fallback[bits][i] = index == (1 << bits)//VOCAB - 1
            if i in secondary[bits]:
                extra = secondary[bits][i]
                extra_inside += int(extra in visible)
                race_check(key, replica, f"MC{bits}/extra", i, extra, visible,
                           mass if extra == winner else None)
    for block, positions in zip(blocks, microblocks(row["lengths"]), strict=True):
        check_block(block, positions, wire, row, replica, masks, fallback)
    return Counter(primary_draws=n, primary_in_head=inside, extra_in_head=extra_inside,
                   extra_draws=sum(map(len, secondary.values())), codes=2*n,
                   clocks_outside_window=int(fallback[24].sum()), blocks=len(blocks),
                   recorded_ties=sum(sum(b["ties"].values()) for b in blocks))


def check_payload(row, folder):
    n, key = row["valid_tokens"], row["aux_key"]
    proof = read(folder / "auxiliary.json")
    require(proof["key"] == key and digest(proof) == row["aux_sha256"], "Altered auxiliary hash")
    cost = read(folder / "cost.json")
    require(len(cost) == len(proof["blocks"])
            and all(item["build_s"] >= 0 and min(item["seconds"].values()) >= 0 for item in cost),
            "Incomplete cost records")
    expected = {f"{m}_{r}.bin" for m in METHODS if m != "L0" for r in range(2)}
    require(set(row["payload_files"]) == expected | {"cost.json", "auxiliary.json"}
            and set(proof["payload_sha256"]) == expected, "Missing or extra payload file")
    buffers = {}
    for file, bound in row["payload_files"].items():
        raw = (folder / file).read_bytes()
        require(sha(raw) == bound, f"Payload hash mismatch: {file}")
        if file in expected:
            require(bound == proof["payload_sha256"][file], "Envelope and wire hashes differ")
            buffers[file] = raw
    require(buffers["TOP32_0.bin"] == buffers["TOP32_1.bin"], "TOP32 changed across replicas")
    heads = head_rows(buffers["TOP32_0.bin"], n)
    expected_bytes = {m: width*n for m, width in WIDTH.items()}
    expected_bytes["L0"] = 4 * VOCAB * n
    for b in (24, 32):
        expected_bytes[f"MC{b}"] = (18*(b*n//18) + 7)//8
    require(row["payload_bytes"] == expected_bytes, "Per-replica billing mismatch")
    blocks = proof["blocks"]
    group = [blocks[:len(blocks)//2], blocks[len(blocks)//2:]]
    for left, right in zip(*group, strict=True):
        require(left["clock_sha256"] != right["clock_sha256"] and
                all(left[k] == right[k] for k in ("p_sha256", "q_sha256", "p_row_error", "q_row_error")),
                "Replicas reuse a clock or use different probability rows")
    result = Counter()
    for replica, records in enumerate(group):
        wire = {m: buffers[f"{m}_{replica}.bin"] for m in METHODS if m != "L0"}
        require(all(len(raw) == expected_bytes[k] for k, raw in wire.items()), "Message length")
        result.update(check_wire(row, wire, records, replica, heads))
    for m in range(4):
        start, end = sum(row["lengths"][:2*m]), sum(row["lengths"][:2*m+2])
        mass = math.fsum(v for head in heads[start:end] for v in head.values())
        close(row["timing"][m]["q_head_sum"], mass, "TOP32 total mass")
    return result, max(b["q_row_error"] for b in blocks), max(b["p_row_error"] for b in blocks)


def checked_gram(value, dim):
    g = np.asarray(value, dtype=np.float64)
    require(g.shape == (dim, dim) and np.all(np.isfinite(g)) and np.all(g.diagonal() >= 0)
            and np.allclose(g, g.T, rtol=1e-12, atol=1e-14), "Gram shape or symmetry")
    lengths = np.sqrt(g.diagonal())
    scale = np.outer(lengths, lengths)
    require(np.all(g[scale == 0] == 0), "Nonzero term at zero energy")
    corr = np.divide(g, scale, where=scale > 0, out=np.zeros_like(g))
    require(np.linalg.eigvalsh(corr).min() >= -1e-11 * dim, "Indefinite Gram")
    return g


def risks(row):
    require(row["labels"] == LABELS, "Unexpected full-parameter Gram coordinates")
    g = checked_gram(row["gram"], len(LABELS))
    if any(row["coefficients"]):
        require(g[0, 0] > 0, "Missing L0 gradient")
    else:
        require(not g.any(), "Constant reward has nonzero Gram")
    result = {"L0": dict.fromkeys(RISKS, 0.)}
    for method in RANDOM:
        i = LABELS.index(method+".0")
        j = i+1
        energy = math.fsum((g[i, i], g[j, j])) / 2
        variance = math.fsum((g[i, i], g[j, j], -g[i, j], -g[j, i])) / 2
        bias = (g[i, j]+g[j, i])/2
        close(energy, variance + bias, "MSE decomposition")
        result[method] = dict(mse=energy, bias2=bias, variance=variance)
    result["P"] = result["MC"]
    result["TOP32"] = dict(mse=float(g[-1, -1]), bias2=float(g[-1, -1]), variance=0.)
    return result


def check_linearity(row):
    g = checked_gram(row["diagnostic_gram"], 20)
    require(np.array_equal(g[:18, :18], row["gram"]), "Engineering Gram leading block")
    report = row["linearity"]
    direct = []
    for label, j in (("MC.0", 18), ("G.0", 19)):
        i = LABELS.index(label)
        direct.append(math.fsum((g[j, j], g[0, 0], -2*g[0, j])))
        square = math.fsum((direct[-1], g[i, i], 2*g[0, i], -2*g[i, j]))
        close(report["difference_squared"][label], square, "Linearity residual")
        close(report["direct_error_energy"][j-18], direct[-1], "Direct gradient error")
    drift = abs((g[1, 1]-direct[0]) - (g[3, 3]-direct[1]))/g[1, 1]
    close(report["contrast_mc_relative"], drift, "Smoke contrast drift")
    require(report["warning"] == (drift > .005), "Smoke drift flag")
    return float(drift)


def verify_replay(case, row):
    markers = list((case/"smoke/replays").glob("*/verified.json"))
    require(markers, "Missing smoke replay marker")
    for marker in markers:
        packet = envelope(marker)
        require(packet == dict(execution=row["execution"], row_sha256=digest(row),
                               trace_sha256=row["trace_sha256"], aux_sha256=row["aux_sha256"]),
                "Invalid recovery mark")
        trace = envelope(marker.parent/"trace.json")
        require(digest(trace) == packet["trace_sha256"], "Replayed primary stream changed")
        for name, expected in row["payload_files"].items():
            if name != "cost.json":
                require(sha((marker.parent/"payload"/name).read_bytes()) == expected,
                        "Changed replicated auxiliary bytes")
    return len(markers)


def check_timing(row):
    active = any(row["coefficients"])
    expected = set(LABELS) if active else set()
    if row["phase"] == "smoke":
        expected.update(["direct_MC.0", "direct_G.0"])
    require(len(row["timing"]) == 4 and len(row["hbm_peak_bytes"]) == 2
            and 0 < min(row["hbm_peak_bytes"]) <= max(row["hbm_peak_bytes"]) <= 64*1024**3
            and row["max_rss_kib"] > 0 and row["elapsed_s"] >= row["sample_s"] + row["gram_s"] >= 0,
            "Missing resource evidence")
    for i, item in enumerate(row["timing"]):
        require(item["pair"] == i and item["device"] == f"npu:{i%2}"
                and set(item["vjp_s"]) == expected and 0 <= item["sum_error"] <= 1e-12,
                "Missing VJP or invalid cotangent sum")
        require(all(math.isfinite(s) and s > 0 for s in item["vjp_s"].values()),
                "Invalid VJP time")
        limit = sum(row["lengths"][i*2:i*2+2]) + 1e-9
        require(all(0 <= item[k] <= limit for k in ("tv_sum", "q_head_sum", "p_max_sum")),
                "Invalid probability mass summary")


def verify_group(root, phase, seed, index, policy, inputs, tokenizer, seen, pool):
    parent = Path("seeds")/str(seed)/phase
    row = envelope(root/parent/f"row_{index:03d}.json")
    require(row["phase"] == phase and row["seed"] == seed and row["index"] == index
            and row["execution"] == policy["execution"], "Wrong row identity or execution")
    attempt = Path(row["trace_path"]).parent
    require(attempt.parent == parent/"attempts" and re.fullmatch(f"{index:03d}_[0-9a-f]{{32}}", attempt.name)
            and row["trace_path"] == (attempt/"trace.json").as_posix()
            and row["payload_path"] == (attempt/"payload").as_posix(), "Attempt path differs")
    trace = envelope(root / row["trace_path"])
    start, size = PHASES[phase]
    source = "smoke" if phase == "smoke" else "test"
    question = inputs["questions"][source][str(start+size*SEEDS.index(seed)+index)]
    reasons = check_trace(row, trace, question, policy["prompts"][phase][index], tokenizer, seen)
    check_timing(row)
    metrics = risks(row)
    folder = root / row["payload_path"]
    wire = pool.submit(check_payload, row, folder) if pool else check_payload(row, folder)
    return dict(seed=seed, phase=phase, index=index, sid=row["semantic_id"], sha256=digest(row),
                tokens=row["valid_tokens"], correct=sum(row["rewards"]), reasons=dict(reasons),
                metrics=metrics, wire=wire, reference_norm2=row["gram"][0][0],
                sampler_row_error=trace["row_error"],
                mass_error=max(item["sum_error"] for item in row["timing"]),
                bytes=row["payload_bytes"], elapsed_s=row["elapsed_s"],
                sample_s=row["sample_s"], gram_s=row["gram_s"],
                tv=sum(item["tv_sum"] for item in row["timing"]),
                head=sum(item["q_head_sum"] for item in row["timing"]))


def policy_receipt(case, seed, smoke, inputs):
    policy = envelope(case / "policies.json")
    snap = inputs["snapshots"][str(seed)]
    require(policy["execution"] == EXECUTION[smoke] and policy["seed"] == seed
            and policy["smoke"] is smoke and policy["sampler"] == INITIAL
            and policy["model"] == "Qwen3-0.6B" and policy["learner"] == snap["state"]["bf16_sha256"]
            and policy["snapshot_sha256"] == snap["sha256"] and policy["tokenizer"] == TOKENIZER
            and policy["inputs_sha256"] == digest_file("inputs.json")
            and policy["primary_stream"] == ["v1.0", "probe"], "Policy identity mismatch")
    return policy


def digest_file(name):
    return sha((HERE/name).read_bytes().replace(b"\r\n", b"\n"))


def seed_records(root, smoke, counts, inputs, tokenizer, pool=None):
    rows = []
    seen = set()
    barrier = root/"barriers/calibration"
    markers = []
    engineering = {}
    seals = 0
    for slot, seed in enumerate(SEEDS[:1] if smoke else SEEDS):
        case = root / "seeds" / str(seed)
        quota = None if counts is None else counts[slot]
        if not (case / "policies.json").exists():
            require(not list(case.glob("*/row_*.json")) and quota in (0, None), "Missing policies")
            continue
        policy = policy_receipt(case, seed, smoke, inputs)
        seed_hashes = []
        for phase in (("smoke",) if smoke else ("cal", "confirm")):
            files = sorted((case/phase).glob("row_*.json"))
            expected = PHASES[phase][1]
            size = len(files) if quota is None else min(quota, expected)
            require(len(files) <= expected and 0 <= size <= len(files)
                    and all(f.name == f"row_{i:03d}.json" for i, f in enumerate(files)),
                    f"{seed}/{phase} journal has gaps or wrong length")
            require(len(policy["prompts"][phase]) == expected, "Wrong prompt count")
            for i in range(size):
                try:
                    group = verify_group(root, phase, seed, i, policy, inputs, tokenizer, seen, pool)
                except Exception as exc:
                    raise ValueError(f"{seed}/{phase}/{i}: {exc}") from exc
                rows.append(group)
                seed_hashes.append(group["sha256"])
            if quota is not None:
                quota -= size
            if phase == "cal" and size == 8 and (case / "calibration.json").exists():
                seal = envelope(case / "calibration.json")
                require(seal == dict(seed=seed, execution=policy["execution"], rows=seed_hashes),
                        "Calibration receipt changed")
                record = barrier / f"{seed}.json"
                if record.exists():
                    member = envelope(record)
                    require(member == dict(phase="calibration", seed=seed, execution=policy["execution"],
                                           sha256=digest(seal)), "Calibration membership mismatch")
                    markers.append(digest(member))
            if smoke and size == 1:
                row = envelope(files[0])
                require(digest(row) == SMOKE_ROW, "Engineering gate differs from execution freeze")
                engineering = dict(contrast_mc_relative=check_linearity(row),
                                   replay_checks=verify_replay(case, row),
                                   synthetic_coefficients=row["smoke_coefficients"])
        require(quota in (0, None), "Requested prefix exceeds design")
        if (case/"finished.json").exists() and (counts is None or len(seed_hashes) == (1 if smoke else 40)):
            require(envelope(case/"finished.json") == dict(seed=seed, execution=policy["execution"],
                    smoke=smoke, rows=seed_hashes) and len(seed_hashes) == (1 if smoke else 40),
                    "Final seed seal mismatch")
            seals += 1
    has_confirm = any(r["phase"] == "confirm" for r in rows)
    closed = (barrier / "complete.json").is_file()
    if has_confirm or (not smoke and closed and (counts is None or min(counts) >= 8)):
        require(len(markers) == 3 and envelope(barrier / "complete.json") == markers,
                "Incomplete or altered calibration barrier")
        require(digest(markers) == CALIBRATION, "Changed calibration history")
    require(rows and len({r["sid"] for r in rows}) == len(rows), "Missing or duplicated rows")
    if smoke:
        require(seals == 1 and engineering, "Incomplete smoke gate")
    for row in rows:
        wire = row.pop("wire")
        try:
            checked, q_err, p_err = wire.result() if pool else wire
        except Exception as exc:
            raise ValueError(f"{row['seed']}/{row['phase']}/{row['index']}: {exc}") from exc
        row.update(checks=dict(checked), q_error=q_err, p_error=p_err)
    return rows, dict(engineering=engineering, sealed_seeds=seals, calibration_seal=(len(markers)==3 and closed))


def gain(numerator, denominator):
    return None if denominator <= 0 else 1. - numerator/denominator


def seed_mean(rows):
    return dict(groups=len(rows), mixed=sum(0 < r["correct"] < 8 for r in rows),
                correct=sum(r["correct"] for r in rows), valid_tokens=sum(r["tokens"] for r in rows),
                reference_norm2=statistics.fmean(r["reference_norm2"] for r in rows),
                risk={m: {k: statistics.fmean(r["metrics"][m][k] for r in rows)
                          for k in RISKS} for m in METHODS})


def bootstrap(strata):
    """Recompute only complete confirmation results, via prompt multiplicities."""
    require(len(strata) == 3 and [len(s) for s in strata] == [32]*3, "Incomplete confirmation")
    random = np.random.Generator(np.random.PCG64(20261216))
    ids = random.integers(32, size=(5000, 3, 32), dtype=np.int64)
    require(sha(ids.astype("<i8").tobytes()) == BOOTSTRAP_PIN, "Bootstrap index mismatch")
    counts = np.array([np.bincount(sample, minlength=32) for sample in ids.reshape(-1, 32)])
    weights = counts.reshape(5000, 96) / 96
    result = {}
    for name in METHODS:
        values = np.array([[r["metrics"][name][k] for k in RISKS] for seed in strata for r in seed])
        result[name] = weights @ values
    return result


def interval(vec):
    valid = [value for value in vec if value is not None and math.isfinite(value)]
    if not valid:
        return None
    # Linear interpolated empirical quantiles on the zero-based [0, n-1] scale.
    ordered = sorted(valid)
    answer = []
    for p in (.025, .975):
        index = p * (len(valid) - 1)
        i = int(index)
        fraction = index-i
        answer.append(float(ordered[i]*(1-fraction) + ordered[math.ceil(index)]*fraction))
    return answer


def sensitivity(strata, candidate, baseline):
    results = []
    for slot in range(3):
        for index in [None, *range(len(strata[slot]))]:
            subset = []
            for k, group in enumerate(strata):
                if slot != k:
                    subset.append(group)
                elif index is not None:
                    subset.append(group[:index] + group[index+1:])
            means = [statistics.fmean(statistics.fmean(r["metrics"][method]["mse"] for r in group)
                                      for group in subset) for method in (candidate, baseline)]
            key = "seed" if index is None else "group"
            sid = None if index is None else strata[slot][index]["sid"]
            results.append(((key, SEEDS[slot], index, sid), gain(*means)))
    return dict(results)


def summarize_phase(rows, phase):
    strata = [[r for r in rows if r["phase"] == phase and r["seed"] == s] for s in SEEDS]
    observed = [r for group in strata for r in group]
    summary = dict(groups=len(observed), mixed=sum(0 < r["correct"] < 8 for r in observed),
                   correct=sum(r["correct"] for r in observed), responses=8*len(observed),
                   tokens=sum(r["tokens"] for r in observed),
                   errors=dict(sum((Counter(r["reasons"]) for r in observed), Counter())))
    summary["by_seed"] = {str(seed): seed_mean(group) for seed, group in zip(SEEDS, strata) if group}
    summary["comparisons"] = {}
    summary["methods"] = {}
    summary["bootstrap_draws"] = 0
    replicates, deletion = {}, {}
    if not all(strata):
        return summary, replicates, deletion
    all_means = list(summary["by_seed"].values())
    norm = statistics.fmean(seed["reference_norm2"] for seed in all_means)
    summary["reference_norm2"] = norm
    if phase == "confirm" and all(len(s) == 32 for s in strata):
        replicates = bootstrap(strata)
        summary["bootstrap_draws"] = 5000
        summary["bootstrap_index_sha256"] = BOOTSTRAP_PIN
    for method in METHODS:
        values = {}
        for j, key in enumerate(RISKS):
            per_seed = [seed["risk"][method][key] for seed in all_means]
            values[key] = statistics.fmean(per_seed)
            values[key+"_seed_sd"] = statistics.stdev(per_seed)
            values[key+"_ci"] = interval(replicates[method][:, j]) if replicates else None
        summary["methods"][method] = values
    for method, ref in CONTRASTS.items():
        name = method + "_vs_" + ref
        gains = [gain(s["risk"][method]["mse"], s["risk"][ref]["mse"]) for s in all_means]
        point = gain(summary["methods"][method]["mse"], summary["methods"][ref]["mse"])
        draws = []
        if replicates:
            draws = [gain(float(x), float(y)) for x, y in zip(replicates[method][:, 0], replicates[ref][:, 0])]
            deletion[name] = sensitivity(strata, method, ref)
        dropped_seeds = [val for key, val in deletion.get(name, {}).items() if key[0] == "seed"]
        dropped_groups = [val for key, val in deletion.get(name, {}).items() if key[0] == "group"]
        valid_groups = [val for val in dropped_groups if val is not None]
        summary["comparisons"][name] = dict(
            gain=point, seed_gains=gains, seed_sd=statistics.stdev(gains) if None not in gains else None,
            ci95=interval(draws), valid_resamples=len(draws) - draws.count(None),
            leave_one_seed=dropped_seeds, invalid_group_deletions=dropped_groups.count(None),
            leave_one_group_range=[min(valid_groups), max(valid_groups)] if valid_groups else None)
    return summary, replicates, deletion


def classify(summary):
    comparison = summary["comparisons"].get("G_vs_MC")
    if (summary["groups"] != 96 or set(summary["by_seed"]) != set(map(str, SEEDS))
            or any(s["groups"] != 32 or s["mixed"] < 8 for s in summary["by_seed"].values())
            or not comparison or not comparison["ci95"] or comparison["valid_resamples"] < 4750
            or len(comparison["seed_gains"]) != 3 or len(comparison["leave_one_seed"]) != 3
            or comparison["invalid_group_deletions"] or comparison["gain"] is None
            or None in comparison["seed_gains"] or None in comparison["leave_one_seed"]):
        return "UNRESOLVED"
    low, high = comparison["ci95"]
    if high < 0:
        return "REVERSE"
    if high < .05:
        return "BELOW_TARGET"
    if (low > .05 and sum(g > 0 for g in comparison["seed_gains"]) >= 2
            and min(comparison["leave_one_seed"]) > 0):
        return "SUPPORTED"
    return "UNRESOLVED"


def compare_records(actual, expected, path):
    if isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), f"Wrong size for {path}")
        for k, item in enumerate(expected):
            compare_records(actual[k], item, f"{path}/{k}")
    elif isinstance(expected, dict):
        for k, item in expected.items():
            compare_records(actual[k], item, f"{path}/{k}")
    elif expected is None or isinstance(expected, float):
        close(actual, expected, path)
    else:
        require(actual == expected, f"Mismatch for {path}")


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def coverage(rows):
    records = []
    for phase in ("cal", "confirm"):
        planned = PHASES[phase][1]
        for seed in SEEDS:
            selected = [r for r in rows if r["phase"] == phase and r["seed"] == seed]
            observed = len(selected)
            records.append(dict(
                phase=phase, seed=seed, planned=planned, observed=observed,
                complete=observed == planned, missing=list(range(observed, planned)),
                mixed=sum(0 < row["correct"] < 8 for row in selected),
                correct=sum(row["correct"] for row in selected), responses=8*observed,
                valid_tokens=sum(row["tokens"] for row in selected),
                payload_totals={m: sum(row["bytes"][m] for row in selected) if selected else None
                                for m in METHODS},
                **{k: math.fsum(row[k] for row in selected) for k in ("sample_s", "gram_s", "elapsed_s")}))
    return records


def verify_analysis(folder, result, rows, samples, deletion):
    metadata = read(folder/"summary.json")
    confirm = result["phases"]["confirm"]
    require(metadata["status"] == ("COMPLETE" if len(rows) == 120 else "PARTIAL")
            and metadata["planned_groups"] == 120 and metadata["seed_order"] == list(SEEDS)
            and metadata["groups"] == len(rows) and metadata["total_valid_tokens"] == result["tokens"]
            and metadata["payload_totals"] == result["payload_bytes"]
            and metadata["full_row_equivalent_bytes"] == result["tokens"] * VOCAB * 4
            and metadata["bootstrap"]["generator"] == "PCG64" and metadata["bootstrap"]["seed"] == 20261216
            and metadata["bootstrap"]["draws"] == confirm["bootstrap_draws"]
            and metadata["bootstrap"]["indices_sha256"] == confirm.get("bootstrap_index_sha256")
            and metadata["primary"]["statistical_decision"] == result["statistical_decision"]
            and metadata["primary"]["decision"] in {"UNRESOLVED", result["statistical_decision"]}
            and (metadata["primary"]["numerical_margin"] is not None
                 or metadata["primary"]["decision"] == "UNRESOLVED")
            and metadata["equal_wall_clock"] == "UNRESOLVED",
            "Coverage, payload, sampling or verdict mismatch")
    compare_records(metadata["coverage"], coverage(rows), "coverage")
    for phase, sums in result["phases"].items():
        compare_records(metadata["comparisons"][phase], sums["comparisons"], phase)
    groups = {(r["phase"], str(r["seed"]), str(r["index"]), r["sid"]): r for r in rows}
    groups_left = {(key, m) for key in groups for m in METHODS}
    costs_left = set(groups)
    for item in table(folder/"groups.csv"):
        key = tuple(item[k] for k in ("phase", "seed", "index", "semantic_id"))
        method = item["method"]
        groups_left.remove((key, method))
        group = groups[key]
        expected = group["metrics"][method]
        compare_records(item, expected, "group risk")
        norm = group["reference_norm2"]
        close(item["reference_norm2"], norm, "L0 energy")
        close(item["mse_over_l0_energy"], expected["mse"]/norm if norm else None, "Relative MSE")
    for item in table(folder/"costs.csv"):
        key = tuple(item[k] for k in ("phase", "seed", "index", "semantic_id"))
        costs_left.remove(key)
        group = groups[key]
        for k in ("sample_s", "elapsed_s", "gram_s", "correct"):
            close(item[k], group[k], "Cost or correct count")
        close(item["valid_tokens"], group["tokens"], "Token count")
        for name in METHODS:
            close(item[name+"_bytes"], group["bytes"][name], name+" bytes")
    require(not costs_left and not groups_left, "Incomplete per-group export")
    metrics_left = {(phase, seed, method) for phase, s in result["phases"].items()
                    for seed in [*s["by_seed"], *(["all"] if s["methods"] else [])] for method in METHODS}
    for item in table(folder/"metrics.csv"):
        name, seed, phase = item["method"], item["seed"], item["phase"]
        metrics_left.remove((phase, seed, name))
        summary = result["phases"][phase]
        per_method = summary["methods"][name] if seed == "all" else summary["by_seed"][seed]["risk"][name]
        base = summary if seed == "all" else summary["by_seed"][seed]
        close(item["groups"], base["groups"], "Group count")
        norm = base["reference_norm2"]
        close(item["reference_norm2"], norm, "Reference normalization")
        close(item["mse_over_l0_energy"], per_method["mse"]/norm if norm else None, "MSE reference ratio")
        for risk in RISKS:
            close(item[risk], per_method[risk], risk)
            close(item[risk+"_seed_sd"], per_method.get(risk+"_seed_sd"), "Seed deviation")
            bounds = per_method.get(risk+"_ci") or [None, None]
            close(item[risk+"_ci_low"], bounds[0], "CI lower")
            close(item[risk+"_ci_high"], bounds[1], "CI upper")
    require(not metrics_left, "Incomplete risk table")
    draws = table(folder/"bootstrap.csv")
    require(len(draws) == confirm["bootstrap_draws"], "Bootstrap row count")
    for j, item in enumerate(draws):
        require(int(item["draw"]) == j, "Reordered bootstrap")
        for m, ref in CONTRASTS.items():
            expected = gain(samples[m][j, 0], samples[ref][j, 0])
            close(item[m+"_vs_"+ref], expected, "Paired gain bootstrap")
    sensitivity_rows = table(folder/"sensitivity.csv")
    remaining = set(deletion.get("G_vs_MC", {}))
    for item in sensitivity_rows:
        key = item["delete"], int(item["seed"]), int(item["index"]) if item["index"] else None, item["semantic_id"] or None
        remaining.remove(key)
        for name, values in deletion.items():
            close(item[name], values[key], "Deletion sensitivity")
    require(not remaining, "Incomplete sensitivity table")
    return dict(groups=len(groups), risk_entries=len(groups)*len(METHODS), cost_rows=len(groups),
                bootstrap_rows=len(draws), sensitivity_rows=len(sensitivity_rows), files=6)


def audit(root, *, smoke=False, counts=None, tokenizer=None, analysis=None, jobs=1):
    require(jobs >= 1 and not (smoke and analysis is not None),
            "Use a positive job count and a formal run for statistical comparisons")
    if counts is not None:
        require(not smoke and len(counts) == 3 and all(0 <= n <= 40 for n in counts),
                "Use one count in [0,40] per seed after calibration")
    inputs, tokenizer_obj = check_inputs(root, smoke, tokenizer)
    with ProcessPoolExecutor(jobs) if jobs > 1 else nullcontext() as pool:
        rows, seals = seed_records(root, smoke, counts, inputs, tokenizer_obj, pool)
    result = dict(execution=EXECUTION[smoke], smoke=smoke, groups=len(rows), responses=len(rows)*8,
                  tokens=sum(row["tokens"] for row in rows), tokenizer_verified=tokenizer is not None,
                  rows_sha256=digest([row["sha256"] for row in rows]), **seals)
    result["checks"] = dict(sum((Counter(r["checks"]) for r in rows), Counter()))
    result["payload_bytes"] = dict(sum((Counter(r["bytes"]) for r in rows), Counter()))
    result["maxima"] = {k: max(r[k] for r in rows) for k in
                        ("sampler_row_error", "q_error", "p_error", "mass_error")}
    result["scope"] = ["archived_gram_and_wire_only", "race_check_on_visible_top32",
                       "learner_winner_and_full_jacobian_unavailable"]
    if smoke:
        result.update(status="COMPLETE", statistical_decision="ENGINEERING_ONLY")
        return result
    result["status"] = "COMPLETE" if len(rows) == 120 and seals["sealed_seeds"] == 3 else "PARTIAL"
    result["phases"] = {}
    for phase in ("cal", "confirm"):
        sums, samples, deletion = summarize_phase(rows, phase)
        selected = [r for r in rows if r["phase"] == phase]
        if sums["tokens"]:
            sums["mean_token_tv"] = math.fsum(r["tv"] for r in selected)/sums["tokens"]
            sums["mean_token_q_top32"] = math.fsum(r["head"] for r in selected)/sums["tokens"]
        result["phases"][phase] = sums
    result["statistical_decision"] = classify(result["phases"]["confirm"])
    result["decision"] = "UNRESOLVED"
    result["equal_wall_clock"] = "UNRESOLVED"
    if analysis is not None:
        result["analysis_checks"] = verify_analysis(analysis, result, rows, samples, deletion)
    return result


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("root", type=Path, help="Folder containing execution_freeze.json and seeds/")
    args.add_argument("--smoke", action="store_true")
    args.add_argument("--counts", type=int, nargs=3, help="Pinned prefix length per seed, including calibration")
    args.add_argument("--tokenizer", type=Path, help="Optional local pinned tokenizer.json")
    args.add_argument("--analysis", type=Path, help="Compare summary.json and five CSV files to audited rows")
    args.add_argument("--jobs", type=int, default=1, help="Parallel CPU processes for independent clock replays")
    args.add_argument("--output", type=Path, help="New output JSON file")
    options = vars(args.parse_args())
    output = options.pop("output")
    result = audit(**options)
    content = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    if output:
        with output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(content + "\n")
        print(result["status"], result["groups"], result["statistical_decision"], output)
    else:
        print(content)


if __name__ == "__main__":
    main()
