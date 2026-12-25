"""Audit extracted EXP-003 v0.5/v0.6 evidence on a CPU with Python 3.11+ and NumPy."""

import argparse
import csv
from fractions import Fraction
from functools import lru_cache
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
import tarfile

import numpy as np


EXPERIMENTS = Path(__file__).resolve().parents[3]
DATASET = EXPERIMENTS / "EXP-002/v0.5/logs/dataset.tar.gz"
CODEC = EXPERIMENTS / "EXP-002/v1.4/code/packet_codec.py"
REPLAY_SCRIPT = Path(__file__).resolve().with_name("replay_rows.py")
DATASET_SHA = "1b791b01354a46555606d80691b75d6fc96fa0b3d009c9b4623268d73db740c0"
TEST_SHA = "32cc59dcc0a66e0d77150c2ba6462276ce64c1f9445a3610b62bbed082c60e31"
SPLIT_SHA = "58cf0f0c363add3ff025724c6d5cadfcebd8d7dbb0ce44d2a776a0b2940fb18a"
CODEC_SHA = "93f9ccd0c5c7a9841571cfbb82a03de70c0eb5b5ab8ba660cfe3abbfa48327d2"
MODEL_SHA = "ac9b0ab101227bae581ffc422e462418b832db680e94d194deb99110ff9c870b"
TOKENIZER_SHA = "90a2903e36317f2a873560235218be86367fa0ed4209f53096b6d59325fed333"
SOURCE_RELEASE = "c9d84b9466032befe1c726d89ed01c3e7b62d1a653546d5169eb4a327172b494"
RELEASE = "b45fbc1811050a79aa84672167c2ea20baa1f7b2bec781b2a29bdcc5a8eaf15f"
COMMIT = "f99c795af8b1d5db9593f242b793d6c3b95751a4"
SOURCE_SEALS = {
    2026121401: "ec14ecfb57e966b185b4bad08a03deeb077fc956847033f49b9b20aa08f37c2e",
    2026121402: "153ca6d13adfafab652e083bed2492be00542aa64918c98bfd385d239368d9e9",
    2026121403: "9cfa96c78d2dafdf851bd7459d3824aa3fbaafc610d82b7439d9240daf0c2690",
}
SEEDS = tuple(SOURCE_SEALS)
VOCAB = 151_936
PARAMETERS = 14_768_307_200
TENSORS = 443
PREFIXES = (0, 1, 2, 5, 11, 23)
CURVE = ("MC6", "C1", "C2", "C5", "C11", "C23")
LABELS = ("L0", *[f"{m}.{r}" for m in ("MC6", "U", *CURVE[1:]) for r in (0, 1)])
SOURCE_LABELS = ("L0", "TOP32", "TOP128", "MC6.0", "MC6.1", "C23.0", "C23.1",
                 "U.0", "U.1", "DMC6.0", "DMC6.1", "DC23.0", "DC23.1")
WIDTHS = {"TOP32": 256, "TOP128": 1_024, "MC6": 12, "C23": 12, "U": 72}
TOP = np.dtype([("id", "<i4"), ("logprob", "<f4")])
ORACLE = np.dtype([("ids", "<i4", (6,)), ("weights", "<f8", (6,))])
OUTPUTS = {"screening_results.csv", "metrics.csv", "bootstrap.csv", "costs.csv", "report.md"}
BOOTSTRAP_DRAWS = 5_000
BOOTSTRAP_SEED = 20261224
ORACLE_AUDIT_TOLERANCE = 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def require_fields(record, expected, context):
    for key, value in expected.items():
        require(record.get(key) == value, f"{context}: {key} differs from expected value")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(value):
    return sha(json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False).encode())


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def file_sha(path):
    require(path.is_file() and not path.is_symlink(), f"Expected regular file: {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    require(path.is_file() and not path.is_symlink(), f"Expected regular file: {path}")
    return json.loads(path.read_bytes())


def load_codec():
    # The wire format is shared. The runner, scoring and aggregation code are never imported.
    spec = importlib.util.spec_from_file_location("frozen_wire_codec", CODEC)
    source = CODEC.read_bytes().replace(b"\r\n", b"\n")
    require(sha(source) == CODEC_SHA, "Frozen wire codec does not match its execution pin")
    module = importlib.util.module_from_spec(spec)
    exec(compile(source, str(CODEC), "exec"), module.__dict__)
    return lru_cache(maxsize=32_768)(module.decode_packet)


def frozen_questions(dataset):
    require(file_sha(dataset) == DATASET_SHA, "Countdown dataset archive digest mismatch")
    with tarfile.open(dataset, "r:gz") as archive:
        with archive.extractfile("author_test.jsonl") as stream:
            raw = stream.read()
    require(sha(raw) == TEST_SHA, "Countdown held-out split digest mismatch")
    questions = [json.loads(line) for line in raw.splitlines()]
    require(len(questions) == 1_000, "Unexpected held-out split length")
    ids = [digest([sorted(q["numbers"]), q["target"]]) for q in questions[905:977]]
    require(len(set(ids)) == 72 and digest(ids) == SPLIT_SHA, "Invalid 72-question allocation")
    require(ids == [q["semantic_id"] for q in questions[905:977]], "Invalid semantic IDs")
    return {seed: ids[j * 24:(j + 1) * 24] for j, seed in enumerate(SEEDS)}


def source_block(path, seed, question_ids):
    require(file_sha(path / "complete.json") == SOURCE_SEALS[seed], "Wrong v0.5 seed seal")
    seal = read_json(path / "complete.json")
    identity = read_json(path / "identity.json")
    require_fields(seal, {"seed": seed, "groups": 24, "phase": "confirmation",
                          "identity_sha256": file_sha(path / "identity.json")}, "v0.5 seed seal")
    require(len(seal["rows"]) == 24 and all(map(valid_sha, seal["rows"])), "Invalid v0.5 group pins")
    require_fields(identity, {
        "protocol": "EXP-003/v0.5", "seed": seed, "phase": "confirmation", "run": "run-001",
        "questions": question_ids, "updates": 0, "release": SOURCE_RELEASE, "split": SPLIT_SHA,
        "model_sha256": MODEL_SHA, "model": "Qwen3-14B", "labels": list(SOURCE_LABELS),
    }, "v0.5 identity")
    return identity, seal


def trace_lengths(trace, semantic_id):
    require(trace["semantic_id"] == semantic_id and trace["width"] == 2, "Wrong trace identity")
    outcomes = trace["outcomes"]
    lengths = [len(item["tokens"]) for item in outcomes]
    rewards = [item["reward"] for item in outcomes]
    require(len(lengths) == 8 and all(1 <= n <= 1_024 for n in lengths), "Invalid response lengths")
    require(trace["valid_tokens"] == sum(lengths) and trace["rewards"] == rewards and
            all(type(r) is int and r in (0, 1) for r in rewards), "Invalid response rewards")
    require(trace["advantages"] == [2 * r - sum(rewards) / 4 for r in rewards], "Wrong group advantages")
    require(trace["q_sha256"] == digest([item["q_sha256"] for item in outcomes]) and
            0 <= trace["row_error"] <= 2e-6, "Invalid sampler probability summary")
    for item in outcomes:
        require(valid_sha(item["q_sha256"]) and item["token_sha256"] == digest(item["tokens"]) and
                all(type(token) is int and 0 <= token < VOCAB for token in item["tokens"]),
                "Invalid token or probability fingerprint")
    require(len(trace["normalization"]) == 4, "Missing probability normalization receipts")
    for lane, receipt in enumerate(trace["normalization"]):
        pair = lengths[2 * lane:2 * lane + 2]
        rows = max(pair)
        require(receipt["lengths"] == pair and receipt["shape"] == [rows, 2, VOCAB] and
                valid_sha(receipt["raw_sha256"]) and valid_sha(receipt["effective_sha256"]),
                f"Invalid probability shape or digest for pair {lane}")
        for name in ("normalization_error", "rounding_error"):
            errors = np.asarray(receipt[name])
            require(errors.shape == (rows, 2) and np.all(np.abs(errors) <= 2e-6),
                    f"Invalid {name} for pair {lane}")
    return lengths


def pair_positions(lengths, lane):
    l0, l1 = lengths[2 * lane:2 * lane + 2]
    start = sum(lengths[:2 * lane])
    return [start + offset + t for t in range(max(l0, l1))
            for offset, length in ((0, l0), (l0, l1)) if t < length]


def load_payloads(folder, pins, widths, positions):
    require(folder.is_dir() and not folder.is_symlink() and set(pins) == set(widths) and
            {p.name for p in folder.iterdir()} ==
            {f"{name}.bin" for name in widths}, f"Unexpected packet set in {folder}")
    payloads = {}
    for name, width in widths.items():
        path = folder / f"{name}.bin"
        require(path.is_file() and not path.is_symlink(), f"Invalid packet file {path}")
        raw = path.read_bytes()
        require(len(raw) == positions * width and sha(raw) == pins[name], f"Packet digest/width mismatch: {path}")
        payloads[name] = raw
    return payloads


def verify_heads(messages, rows):
    heads = np.frombuffer(messages["TOP128"], dtype=TOP).reshape(rows, 128)
    tops = np.frombuffer(messages["TOP32"], dtype=TOP).reshape(rows, 32)
    require(np.array_equal(tops, heads[:, :32]), "Top-32 differs from the Top-128 prefix")
    ids, logprobs = heads["id"], heads["logprob"]
    require(np.all((ids >= 0) & (ids < VOCAB)) and np.all(np.diff(np.sort(ids), axis=1) > 0) and
            np.all(np.isfinite(logprobs) & (logprobs <= 0)) and np.all(np.diff(logprobs, axis=1) <= 0),
            "Invalid original top-probability message")


def uniform_bytes(key, replica, position, domain, count):
    material = f"EXP-002/v1.3/{key}/{replica}/{position}/{domain}".encode("ascii")
    seed = int.from_bytes(hashlib.sha256(material).digest(), "little")
    return np.random.Generator(np.random.PCG64(seed)).random(count).astype("<f8").tobytes()


def verify_npz_lane(k, positions, receipt, original, conditional, arrays, decode):
    n = len(positions)
    prefix, supports, counts = arrays
    require(prefix.shape == (n, 2, 6, 6) and prefix.dtype == np.dtype("u1") and
            supports.shape == (n, 2, 6) and supports.dtype == np.dtype("<i4") and
            counts.shape == (n, 2, 6) and counts.dtype == np.dtype("u1"), "Invalid nested.npz layout")
    require(not np.any(prefix[:, :, 0, :]), "Nonzero zero-redraw prefix in nested.npz")
    verify_heads(original, n)
    oracle = [np.frombuffer(original[f"U.{r}"], dtype=ORACLE) for r in (0, 1)]
    for replica in (0, 1):
        ids, weights = oracle[replica]["ids"], oracle[replica]["weights"]
        require(np.array_equal(ids, supports[:, replica]) and
                np.all(np.isfinite(weights)) and np.all(weights[ids < 0] == 0) and
                np.all(weights[ids >= 0] > 0) and np.all(np.abs(weights.sum(axis=1) - 1) <= 1e-12),
                f"Invalid conditional-mean support or weights for replica {replica}")
        require(conditional[f"C23.{replica}"] == original[f"C23.{replica}"], "C23 differs from v0.5 bytes")
    stream = hashlib.sha256()
    support_sizes = [[0] * 6 for _ in range(2)]
    for row, position in enumerate(positions):
        span = slice(12 * row, 12 * (row + 1))
        for replica in (0, 1):
            support, count, _ = decode(original[f"MC6.{replica}"][span], copies=0)
            size = len(support)
            support_sizes[replica][size - 1] += 1
            padding = (0,) * (6 - size)
            require(tuple(supports[row, replica]) == support + (-1,) * (6 - size) and
                    tuple(counts[row, replica]) == count + padding, "nested.npz support or original counts differ")
            previous = (0,) * size
            for column, (lower, upper) in enumerate(zip(PREFIXES, PREFIXES[1:]), start=1):
                ids, original_count, sums = decode(conditional[f"C{upper}.{replica}"][span], copies=upper)
                require(ids == support and original_count == count and
                        tuple(prefix[row, replica, column]) == sums + padding and
                        all(a - b >= upper - lower for a, b in zip(sums, previous, strict=True)),
                        f"Invalid nested prefix C{upper}, replica {replica}, row {row}")
                previous = sums
            stream.update(uniform_bytes(k, replica, position, "winners", 6))
            stream.update(uniform_bytes(k, replica, position, "conditional", 23))
    require_fields(receipt, {"aux_sha256": stream.hexdigest(), "support_sizes": support_sizes},
                   "Reconstructed auxiliary RNG and support receipts")
    return stream.hexdigest()


def verify_messages(folder, old, packets, lengths, record, decode):
    require(len(packets["pairs"]) == len(record["conditional_packet_sha256"]) == 4,
            "Missing original or conditional packet lanes")
    widths = {name: WIDTHS[name.split(".")[0]] for name in SOURCE_LABELS[1:9]}
    nested_widths = {f"C{m}.{r}": 12 for m in PREFIXES[1:] for r in (0, 1)}
    nested_dir = folder / "conditional_messages"
    require(nested_dir.is_dir() and not nested_dir.is_symlink() and
            {p.name for p in nested_dir.iterdir()} == {f"pair_{i}" for i in range(4)},
            "Unexpected conditional packet lanes")
    accum = {key: [] for key in ("stream_hashes", "prefix_sha256", "support_sha256", "count_sha256", "packet_sha256")}
    replay_lanes = []
    with np.load(folder / "nested.npz", allow_pickle=False) as archive:
        array_keys = ("prefixes", "supports", "counts")
        require(sorted(archive.files) == sorted(f"{key}_{lane}" for key in array_keys for lane in range(4)),
                "Unexpected nested.npz keys")
        for lane, receipt in enumerate(packets["pairs"]):
            positions = pair_positions(lengths, lane)
            n = len(positions)
            require_fields(receipt, {"positions": positions, "rows": n, "vocab": VOCAB,
                                     "uniforms_per_replica": {"winners": 6*n, "conditional": 23*n},
                                     "wire_bytes": {name: width*n for name, width in widths.items()}},
                           f"Original packet receipt for pair {lane}")
            require(valid_sha(receipt["q_sha256"]) and 0 <= receipt["q_row_error"] <= 2e-6,
                    f"Invalid packet probability receipt for pair {lane}")
            name = f"pair_{lane}"
            original = load_payloads(folder / name, receipt["wire_sha256"], widths, n)
            for label, pin in receipt["wire_sha256"].items():
                require(file_sha(old / name / f"{label}.bin") == pin, f"Original v0.5 {name}/{label} differs")
            pins = record["conditional_packet_sha256"][lane]
            conditional = load_payloads(nested_dir / name, pins, nested_widths, n)
            arrays = [archive[f"{key}_{lane}"] for key in array_keys]
            stream = verify_npz_lane(packets["key"], positions, receipt, original, conditional, arrays, decode)
            accum["stream_hashes"].append(stream)
            replay_lane = {"rows": n, "q_sha256": receipt["q_sha256"]}
            for key, field, arr in zip(("prefix_sha256", "support_sha256", "count_sha256"),
                                       array_keys, arrays, strict=True):
                pin = sha(arr.tobytes())
                accum[key].append(pin)
                replay_lane[field] = pin
            accum["packet_sha256"].append(pins)
            replay_lanes.append(replay_lane)
    require(digest(accum) == record["nested_stream_sha256"], "Nested stream fingerprint differs")
    return replay_lanes


def verify_workers(record, lengths):
    workers = record["workers"]
    require(len(workers) == 2 and valid_sha(workers[0]["signature"]), "Missing two-rank layout evidence")
    max_error = 0.0
    checks = [sum(lengths[i:i + 2]) for i in range(0, 8, 2)]
    for rank, directions in enumerate((LABELS[:7], LABELS[7:])):
        worker = workers[rank]
        require_fields(worker, {"rank": rank, "directions": list(directions), "tensor_count": TENSORS,
                                "parameter_count": PARAMETERS, "signature": workers[0]["signature"],
                                "vjp_count": 16 * len(directions) if record["mixed_rewards"] else 0},
                       f"Full-parameter worker receipt for rank {rank}")
        require([p["checked"] for p in worker["parity"]] == checks and
                all(p["passed"] is True and p["mode"] == "same_weights" and
                    0 <= p["max_error"] <= 2e-6 for p in worker["parity"]), "Failed probability parity receipt")
        max_error = max(max_error, *(p["max_error"] for p in worker["parity"]))
    return max_error


def gram_metrics(raw, mixed, summary):
    gram = np.asarray(raw)
    require(gram.shape == (15, 15) and gram.dtype.kind in "fiu" and np.isfinite(gram).all(), "Invalid joint Gram")
    g = gram.astype(np.float64)
    d = g.diagonal()
    require(np.min(d) >= 0 and (d[0] > 0 if mixed else not np.any(g)), "Invalid reward/Gram energies")
    active = d > 0
    require(not np.any(g[~active]) and not np.any(g[:, ~active]), "Nonzero Gram row for zero gradient")
    if np.any(active):
        s = np.sqrt(d[active])
        correlation = g[np.ix_(active, active)] / s[:, None] / s[None, :]
        require(np.max(np.abs(correlation - correlation.T)) <= 1e-9 and
                np.linalg.eigvalsh((correlation + correlation.T) / 2)[0] >= -1e-9,
                "Asymmetric or indefinite Gram")

    # Apply sparse contrasts directly to the exact dyadic values of the archived Gram.
    rational = [[Fraction(float(value)) for value in row] for row in g]
    matrix = [[(rational[i][j] + rational[j][i]) / 2 for j in range(15)] for i in range(15)]

    def product(left, right):
        return sum((a*b*matrix[i][j] for i, a in left for j, b in right), Fraction(0))

    def contrast(i, j):
        return ((i, 1), (j, -1))

    for i in range(15):
        for j in range(i):
            pair = contrast(i, j)
            require(product(pair, pair) >= 0, "Negative squared distance in Gram")

    reference = 0
    result = {}
    for method in (*CURVE, "U"):
        v = [contrast(LABELS.index(f"{method}.{r}"), reference) for r in (0, 1)]
        result[f"R_{method}"] = float(sum(product(z, z) for z in v) / 2)
        require(summary["risk"][method] == result[f"R_{method}"], f"Sealed R_{method} disagrees with Gram")
    result["B"] = result["R_U"]
    require(summary["B"] == result["B"], "Sealed B disagrees with Gram")
    for m, method in zip(PREFIXES, CURVE, strict=True):
        within, cross = [], []
        for r in (0, 1):
            i, u = (LABELS.index(f"{name}.{r}") for name in (method, "U"))
            e, b, a = contrast(i, u), contrast(u, reference), contrast(i, reference)
            w = product(e, e)
            x = product(e, b)
            require(product(a, a) == product(b, b) + w + 2*x, "Conditional risk identity failed")
            within.append(w)
            cross.append(x)
        result[f"W_{m}"] = float(sum(within) / 2)
        result[f"cross_{m}"] = float(sum(cross) / 2)
        require(summary["within"][str(m)] == result[f"W_{m}"] and
                summary["cross"][str(m)] == result[f"cross_{m}"] and summary["identity_residual"][str(m)] == 0,
                f"Sealed conditional decomposition disagrees for m={m}")
    require(summary["W0"] == result["W_0"], "Sealed W0 disagrees with Gram")
    for m in PREFIXES:
        ratio = result[f"W_{m}"] / result["W_0"] if result["W_0"] else None
        deviation = None if ratio is None else ratio - 1 / (m + 1)
        require(summary["ratios"][str(m)] == ratio and summary["deviation"][str(m)] == deviation,
                f"Sealed ratio or deviation disagrees for m={m}")
    return result


def verify_cost(record, count):
    cost = record["cost"]
    expected = {
        "trajectory_positions": count, "auxiliary_draws": 12 * count, "conditional_redraws": 46 * count,
        "bytes_per_method_replica_token": 12, "wire_bytes": 144 * count,
        "new_prefix_bytes": 96 * count, "oracle_bytes": 144 * count,
        "full_row_equivalent_bytes": 607_744 * count,
        "peak_hbm_bytes": max(w["peak_hbm_bytes"] for w in record["workers"]),
    }
    for name in ("decode_s", "backward_s", "gram_s"):
        expected[name] = sum(w[name] for w in record["workers"])
    require_fields(cost, expected, "Cost accounting")
    require(all(type(value) in (int, float) and math.isfinite(value) and value >= 0 for value in cost.values()),
            "Nonfinite or negative cost")


def verify_group(folder, old, context, decode):
    record = read_json(folder / "group.json")
    source = read_json(old / "row.json")
    for path, pin in ((old / "row.json", context["source_row"]),
                      (folder / "group.json", read_json(folder / "seal.json")),
                      (folder / "nested.npz", record["nested_file_sha256"])):
        require(file_sha(path) == pin, f"Sealed digest mismatch: {path.name}")
    require(read_json(old / "seal.json") == context["source_row"], "v0.5 group seal mismatch")
    binding = {name: context[name] for name in ("seed", "index", "semantic_id", "split_index")}
    binding["phase"] = "confirmation"
    require_fields(source, {**binding, "identity_sha256": context["source_identity"],
                            "labels": list(SOURCE_LABELS)}, "v0.5 row binding")
    require_fields(record, {**binding, "identity_sha256": context["identity"],
                            "original_row_sha256": context["source_row"],
                            "status": "COMPLETE", "labels": list(LABELS)}, "v0.6 group binding")
    for name, pin in (("trace.json", source["trace_sha256"]), ("packets.json", source["packets_sha256"])):
        require(file_sha(old / name) == pin == file_sha(folder / name), f"v0.5/v0.6 {name} binding mismatch")
    trace = read_json(folder / "trace.json")
    lengths = trace_lengths(trace, binding["semantic_id"])
    for item in (source, record):
        require_fields(item, {"valid_tokens": sum(lengths), "rewards": trace["rewards"]}, "Trace row binding")
    mixed = len(set(trace["rewards"])) > 1
    require(record["mixed_rewards"] is mixed, "Wrong mixed-reward flag")
    packets = read_json(folder / "packets.json")
    salt = f"EXP-002/v1.3/key/d14-confirmation/{binding['seed']}/{binding['split_index']}/{binding['semantic_id']}"
    require_fields(packets, {"key": digest([sha(salt.encode()), digest(trace)]), "lengths": lengths},
                   "Original packet key/lengths")
    max_error = verify_workers(record, lengths)
    values = gram_metrics(record["gram"], mixed, record["summary"])
    verify_cost(record, sum(lengths))
    lanes = verify_messages(folder, old, packets, lengths, record, decode)
    replay = {"trace": source["trace_sha256"], "packets": source["packets_sha256"], "key": packets["key"],
              "semantic_id": binding["semantic_id"], "positions": sum(lengths), "lanes": lanes}
    return {"record": record, "metrics": values, "max_error": max_error, "prompt": trace["prompt"],
            "replay": replay}


def verify_seed(root, source_root, seed, question_ids, decode, prefix):
    path = root / str(seed)
    if prefix and not path.exists():
        return [], {"groups": 0, "state": "MISSING"}
    require(path.is_dir() and not path.is_symlink(), f"Invalid or missing seed {seed}")
    identity = read_json(path / "identity.json")
    source_identity, source_seal = source_block(source_root / str(seed), seed, question_ids)
    require_fields(identity, {
        "protocol": "EXP-003/v0.6", "seed": seed, "phase": "confirmation", "run": "run-001",
        "question_ids": question_ids, "updates": 0, "release": RELEASE, "commit": COMMIT,
        "model_sha256": MODEL_SHA, "tokenizer_sha256": TOKENIZER_SHA, "model": "Qwen3-14B",
        "parameter_count": PARAMETERS, "tensor_count": TENSORS, "v05_release": SOURCE_RELEASE,
        "v05_complete_sha256": SOURCE_SEALS[seed], "full_split_sha256": SPLIT_SHA,
        "prompts": source_identity["prompts"], "indices": list(range(24)), "labels": list(LABELS),
    }, "v0.6 seed identity")
    identity_sha = file_sha(path / "identity.json")
    folders = sorted(path.glob("group_*"))
    require(len(folders) <= 24 and [x.name for x in folders] ==
            [f"group_{i:03d}" for i in range(len(folders))], f"Noncontiguous sealed prefix for seed {seed}")
    complete = path / "complete.json"
    if not prefix or complete.exists():
        require(len(folders) == 24 and complete.is_file(), f"Seed {seed} lacks 24 groups and a completion seal")
    groups, hashes = [], []
    for i, folder in enumerate(folders):
        require(folder.is_dir() and not folder.is_symlink(), f"Invalid group directory: {folder}")
        context = {"seed": seed, "index": i, "semantic_id": question_ids[i],
                   "split_index": 905 + 24 * SEEDS.index(seed) + i, "identity": identity_sha,
                   "source_identity": source_seal["identity_sha256"], "source_row": source_seal["rows"][i]}
        try:
            groups.append(verify_group(folder, source_root / str(seed) / folder.name, context, decode))
        except (ValueError, KeyError, OSError, TypeError) as exc:
            raise ValueError(f"Seed {seed}, {folder.name}: {exc}") from exc
        hashes.append(file_sha(folder / "group.json"))
    if len(groups) == 24:
        require(digest([g["prompt"] for g in groups]) == identity["prompts"], "Complete prompt block changed")
        require(any(sum(g["record"]["rewards"]) for g in groups), "All-zero seed rewards")
    complete_sha = None
    if complete.exists() or not prefix:
        require_fields(read_json(complete), {"seed": seed, "groups": 24, "phase": "confirmation",
                                             "identity_sha256": identity_sha, "rows": hashes}, "v0.6 seed seal")
        complete_sha = file_sha(complete)
    return groups, {
        "state": "SEALED" if complete_sha else "PREFIX", "groups": len(groups),
        "source_seal_sha256": SOURCE_SEALS[seed], "identity_sha256": identity_sha,
        "seed_seal_sha256": complete_sha, "group_sha256": hashes,
        "responses": 8 * len(groups), "tokens": sum(g["record"]["valid_tokens"] for g in groups),
        "mixed_groups": sum(g["record"]["mixed_rewards"] for g in groups),
        "largest_probability_error": max((g["max_error"] for g in groups), default=None),
        "attempt_receipts": len(list(path.glob("attempt_*.json"))),
        "launcher_exit_receipts": len(list((root / "logs").glob(f"{seed}-*/exit.json"))),
    }


def independently_bootstrap(groups):
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    indices = rng.integers(0, 24, size=(BOOTSTRAP_DRAWS, 3, 24), dtype=np.int64)
    estimates = {}
    for name in groups[SEEDS[0]][0]["metrics"]:
        by_seed = []
        for col, records in enumerate(groups.values()):
            values = np.array([g["metrics"][name] for g in records], dtype=np.float64)
            by_seed.append(np.r_[values.mean(), values[indices[:, col, :]].mean(axis=1)])
        by_seed.append(np.mean(by_seed, axis=0))
        estimates[name] = np.stack(by_seed, axis=1)
    for m in PREFIXES:
        denominator = estimates["W_0"]
        values = np.divide(estimates[f"W_{m}"], denominator, where=denominator > 0,
                           out=np.full(denominator.shape, np.nan))
        estimates[f"ratio_{m}"] = values
        estimates[f"deviation_{m}"] = values - 1 / (m + 1)
    for method in CURVE[1:]:
        denominator = estimates["R_MC6"]
        estimates[f"reduction_{method}_vs_MC6"] = 1 - np.divide(
            estimates[f"R_{method}"], denominator, where=denominator > 0,
            out=np.full(denominator.shape, np.nan))
    return estimates, sha(indices.astype("<i8").tobytes())


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def number_delta(expected, actual, context):
    if expected is None or not math.isfinite(expected):
        require(actual == "", f"{context}: expected undefined value")
        return 0.0
    observed = float(actual)
    require(math.isclose(expected, observed, rel_tol=1e-12, abs_tol=1e-15),
            f"{context}: expected {expected:.17g}, observed {observed:.17g}")
    return abs(expected - observed)


def check_csv(root, filename, key_fields, expected):
    seen = set()
    max_delta = 0.0
    for row in csv_rows(root / filename):
        key = tuple(row[k] for k in key_fields)
        require(key in expected and key not in seen, f"Unexpected or duplicate {filename} row {key}")
        seen.add(key)
        target = expected[key]
        require(set(row) == set(target) | set(key_fields), f"Unexpected {filename} columns")
        for column, value in target.items():
            context = f"{filename} {key} {column}"
            if isinstance(value, (str, bool, int, np.integer)):
                require(row[column] == str(value), f"{context}: expected {value!r}, observed {row[column]!r}")
            else:
                max_delta = max(max_delta, number_delta(value, row[column], context))
    require(len(seen) == len(expected), f"Missing {filename} rows: {len(seen)}/{len(expected)}")
    return {"rows": len(seen), "max_abs_difference": max_delta}


def compare_csvs(root, groups, estimates):
    screening, costs = {}, {}
    for seed, records in groups.items():
        for i, group in enumerate(records):
            record = group["record"]
            key = (str(seed), str(i))
            shared = {name: record[name] for name in ("semantic_id", "valid_tokens")}
            screening[key] = {**shared, "mixed_rewards": record["mixed_rewards"], **group["metrics"]}
            costs[key] = {**shared, **record["cost"]}
    csv_report = {
        "screening_results.csv": check_csv(root, "screening_results.csv", ("seed", "group"), screening),
        "costs.csv": check_csv(root, "costs.csv", ("seed", "group"), costs),
    }
    metrics = {}
    for name, values in estimates.items():
        reference = None
        if name.startswith("ratio_"):
            reference = 1 / (1 + int(name[6:]))
        elif name.startswith("deviation_"):
            reference = 0.0
        points = values[0, :3]
        sd = np.std(points, ddof=1) if np.isfinite(points).all() else None
        for col, seed in enumerate((*SEEDS, "POOLED")):
            draws = values[1:, col]
            draws = draws[np.isfinite(draws)]
            low, high = np.percentile(draws, [2.5, 97.5], method="linear") if len(draws) else (None, None)
            metrics[(name, str(seed))] = {
                "estimate": values[0, col], "pooled_equal_seed": values[0, -1],
                "across_seed_sd": sd if seed == "POOLED" else None,
                "ci_low": low, "ci_high": high, "bootstrap_valid": len(draws), "reference": reference,
            }
    csv_report["metrics.csv"] = check_csv(root, "metrics.csv", ("metric", "seed"), metrics)

    # Verify all 185,000 values per scope without duplicating the array into Python dictionaries.
    seen = set()
    max_delta = 0.0
    columns = [f"seed_{seed}" for seed in SEEDS] + ["pooled"]
    for row in csv_rows(root / "bootstrap.csv"):
        name, draw = row["metric"], int(row["draw"])
        require(name in estimates and 0 <= draw < BOOTSTRAP_DRAWS and (name, draw) not in seen and
                set(row) == {"draw", "metric", *columns}, "Invalid or duplicate Bootstrap iteration")
        seen.add((name, draw))
        for col, column in enumerate(columns):
            max_delta = max(max_delta, number_delta(estimates[name][draw + 1, col], row[column],
                                                    f"bootstrap.csv draw={draw} {name} {column}"))
    require(len(seen) == BOOTSTRAP_DRAWS * len(estimates), "Missing Bootstrap iterations")
    csv_report["bootstrap.csv"] = {"rows": len(seen), "max_abs_difference": max_delta}
    selected = {name: {key: (None if isinstance(value, float) and not np.isfinite(value) else value)
                       for key, value in metrics[(name, "POOLED")].items()}
                for name in ("R_MC6", "R_C23", "B", "W_0", "W_23", "ratio_23", "deviation_23",
                             "reduction_C23_vs_MC6")}
    residual = estimates["W_23"][:, -1] - estimates["W_0"][:, -1] / 24
    low, high = np.percentile(residual[1:], [2.5, 97.5], method="linear")
    selected["W_23_minus_W_0_over_24"] = {"estimate": float(residual[0]),
                                         "ci_low": float(low), "ci_high": float(high),
                                         "bootstrap_valid": BOOTSTRAP_DRAWS}
    return csv_report, selected


def verify_aggregate(root, groups, seeds):
    manifest_path = root / "run_manifest.json"
    manifest = read_json(manifest_path)
    complete_path = root / "complete.json"
    manifest_sha = file_sha(manifest_path)
    require_fields(read_json(complete_path), {"state": "COMPLETE", "manifest_sha256": manifest_sha,
                                               "groups": 72, "seeds": 3, "bootstrap_draws": BOOTSTRAP_DRAWS},
                   "Aggregate seal")
    expected_seed_pins = {str(seed): receipt["seed_seal_sha256"] for seed, receipt in seeds.items()}
    estimates, index_sha = independently_bootstrap(groups)
    require_fields(manifest, {"state": "COMPLETE", "protocol": "EXP-003/v0.6", "run": "run-001",
                              "seeds": list(SEEDS), "groups_per_seed": 24, "groups": 72, "responses": 576,
                              "directions": 15, "updates": 0, "release": RELEASE, "commit": COMMIT,
                              "seed_complete_sha256": expected_seed_pins, "bootstrap_draws": BOOTSTRAP_DRAWS,
                              "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_shape": [5_000, 3, 24],
                              "bootstrap_indices_sha256": index_sha}, "Aggregate manifest")
    pins = manifest["files"]
    require(set(pins) == OUTPUTS, "Wrong final artifact set")
    for name, pin in pins.items():
        require(file_sha(root / name) == pin, f"Final artifact digest mismatch: {name}")
    comparisons, selected = compare_csvs(root, groups, estimates)
    return {"aggregate_seal_sha256": file_sha(complete_path), "manifest_sha256": manifest_sha,
            "files_sha256": pins, "bootstrap_draws": BOOTSTRAP_DRAWS, "bootstrap_indices_sha256": index_sha,
            "csv_checks": comparisons, "selected_pooled_metrics": selected}


def unique_json_fields(pairs):
    values = dict(pairs)
    require(len(values) == len(pairs), "Duplicate field in replay JSONL")
    return values


def verify_replay(path, groups):
    require(path.is_file() and not path.is_symlink(), f"Expected regular replay JSONL: {path}")
    data = path.read_bytes()
    records = []
    for number, line in enumerate(data.splitlines(), start=1):
        try:
            records.append(json.loads(line, object_pairs_hook=unique_json_fields))
        except ValueError as exc:
            raise ValueError(f"Invalid replay JSONL at line {number}: {exc}") from exc
    require(len(records) == 78 and all(isinstance(r, dict) for r in records),
            "Expected 72 replay rows, two device receipts, two worker exits and two coordinator receipts")
    source, *body, terminal = records
    source_sha = file_sha(REPLAY_SCRIPT)
    require_fields(source, {"kind": "source", "sha256": source_sha, "release": RELEASE, "commit": COMMIT,
                            "model": MODEL_SHA, "tokenizer": TOKENIZER_SHA,
                            "devices": ["Ascend910B2", "Ascend910B2"],
                            "source_seals": {str(s): pin for s, pin in SOURCE_SEALS.items()}},
                   "Replay source receipt")
    require_fields(terminal, {"kind": "complete", "groups": 72, "updates": 0}, "Replay coordinator exit")
    expected = [(seed, i) for seed in SEEDS for i in range(24)]
    sequences = {r: [p for p in expected if p[1] % 2 == r] for r in (0, 1)}
    counters = {r: 0 for r in (0, 1)}
    devices, done = {}, set()
    per_seed = {seed: {"groups": 0, "positions": 0, "lanes": 0, "oracle_max_abs": 0.0} for seed in SEEDS}
    worst = None
    for row in body:
        rank = row.get("rank")
        require(type(rank) is int and rank in (0, 1) and rank not in done, "Invalid or already finished replay rank")
        kind = row.get("kind")
        if kind == "device":
            require(rank not in devices, "Duplicate replay device receipt")
            require_fields(row, {"npu": "2.10.0", "verl": "0.9.1"}, "Frozen replay runtime")
            devices[rank] = {k: row[k] for k in ("npu", "verl")}
            continue
        require(rank in devices, "Missing initial replay device receipt")
        if kind == "done":
            require(row.get("groups") == counters[rank] == 36, "Replay worker exit before 36 groups")
            done.add(rank)
            continue
        require(kind == "rows" and counters[rank] < 36, "Unexpected replay row type or count")
        seed, index = sequences[rank][counters[rank]]
        context = f"Replay seed {seed} group {index} rank {rank}"
        want = groups[seed][index]["replay"]
        require(all(type(row.get(name)) is int for name in ("seed", "index", "positions")),
                f"{context}: expected integer group identity and position count")
        require_fields(row, {"seed": seed, "index": index,
                             **{name: value for name, value in want.items() if name != "lanes"}}, context)
        require(type(row.get("elapsed_s")) in (float, int) and math.isfinite(row["elapsed_s"]) and
                row["elapsed_s"] >= 0, f"{context}: invalid elapsed time")
        require(isinstance(row.get("lanes"), list) and len(row["lanes"]) == 4, f"{context}: wrong lane count")
        errors = []
        for lane, (actual, reference) in enumerate(zip(row["lanes"], want["lanes"], strict=True)):
            require(isinstance(actual, dict) and type(actual.get("rows")) is int,
                    f"{context} lane {lane}: expected integer row count")
            require_fields(actual, reference, f"{context} lane {lane}")
            error = actual.get("oracle_max_abs")
            require(type(error) in (int, float) and 0 <= error <= ORACLE_AUDIT_TOLERANCE,
                    f"{context} lane {lane}: conditional-mean absolute error {error!r} exceeds audit tolerance")
            if worst is None or error > worst["oracle_max_abs"]:
                worst = {"oracle_max_abs": error, "seed": seed, "index": index, "lane": lane}
            errors.append(error)
        counters[rank] += 1
        totals = per_seed[seed]
        totals["groups"] += 1
        totals["lanes"] += len(errors)
        totals["positions"] += want["positions"]
        totals["oracle_max_abs"] = max(totals["oracle_max_abs"], *errors)
    require(done == {0, 1}, "Missing replay worker termination")
    return {"jsonl_sha256": sha(data), "source_sha256": source_sha, "groups": sum(counters.values()),
            "positions": sum(item["positions"] for item in per_seed.values()),
            "lanes": sum(item["lanes"] for item in per_seed.values()), "workers": devices,
            "oracle_max_abs": worst["oracle_max_abs"], "oracle_max_location": worst,
            "oracle_abs_tolerance": ORACLE_AUDIT_TOLERANCE, "seeds": per_seed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v05", type=Path, help="Extracted v0.5 run-001 directory")
    parser.add_argument("v06", type=Path, help="Extracted v0.6 run-001 directory or prefix snapshot")
    parser.add_argument("--prefix", action="store_true", help="Check available sealed prefixes and report PARTIAL")
    parser.add_argument("--dataset", type=Path, default=DATASET, help="Pinned Countdown dataset archive")
    parser.add_argument("--replay", type=Path, help="Validate full 72-group replay_rows.py JSONL against the sealed archive")
    args = parser.parse_args()
    if args.prefix and args.replay:
        parser.error("--replay requires a complete archive")
    try:
        require(args.v05.is_dir() and args.v06.is_dir(), "Both inputs must be extracted run directories")
        questions = frozen_questions(args.dataset)
        decode = load_codec()
        groups, receipts = {}, {}
        for seed in SEEDS:
            groups[seed], receipts[seed] = verify_seed(args.v06, args.v05, seed, questions[seed], decode, args.prefix)
        group_count = sum(map(len, groups.values()))
        require(group_count > 0 and (args.prefix or group_count == 72), "Missing sealed groups")
        report = {"status": "PARTIAL" if args.prefix else "COMPLETE", "protocol": "EXP-003/v0.6",
                  "release_sha256": RELEASE, "commit": COMMIT, "model_sha256": MODEL_SHA,
                  "tokenizer_sha256": TOKENIZER_SHA, "dataset_sha256": DATASET_SHA, "codec_sha256": CODEC_SHA,
                  "groups_verified": group_count, "groups_expected": 72, "seeds": receipts,
                  "scope": "Archived probability and coverage receipts, message consistency, and Gram statistics.",
                  "limits": ["Full probability rows and gradient vectors require the original NPU run or replay.",
                             "Launcher and platform terminal states require a separate operational audit."]}
        if not args.prefix:
            report.update(verify_aggregate(args.v06, groups, receipts))
        if args.replay:
            report["probability_replay"] = verify_replay(args.replay, groups)
            report["limits"][0] = "Replay fingerprints cover all regenerated sampler rows. Original gradient vectors require NPU replay."
        print(json.dumps(report, indent=2, allow_nan=False))
    except (ValueError, OSError, TypeError, KeyError, EOFError, ArithmeticError, np.linalg.LinAlgError) as exc:
        print(f"Verification failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
