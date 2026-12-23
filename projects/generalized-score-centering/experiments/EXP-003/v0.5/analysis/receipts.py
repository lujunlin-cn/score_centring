"""Read completed D14-A seeds from the archived directory on the analysis host."""

import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys
import tarfile

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
EXP2 = BASE.parents[1] / "EXP-002"
sys.path[:0] = [str(HERE), str(BASE / "code"), str(EXP2 / "v1.4/code"),
                str(EXP2 / "v1.5/analysis"), str(BASE.parent / "v0.3/verification")]

from bindings import IDS_SHA, TEST_SHA
from check_gate14 import EOS, PARAMETERS, grade
from messages import LABELS, SEEDS, VOCAB, WIDTHS, digest, positions, question_key
from stats import validate_gram

MODEL_SHA = "ac9b0ab101227bae581ffc422e462418b832db680e94d194deb99110ff9c870b"
BANK_SHA = "1b791b01354a46555606d80691b75d6fc96fa0b3d009c9b4623268d73db740c0"
TABLE_SHA = "d15bcc78bae7897e098144c20d40a451c5d330bd5622ec83f989afa6278bc9ae"
GROUPS = 24
FIRST = 905
TIMES = ("sample_s", "encode_s", "serialization_s", "decode_s", "backward_s", "gram_s", "elapsed_s")
COST_RATES = dict(wire_bytes=1328, oracle_bytes=144, auxiliary_draws=6, conditional_resamples=23,
                  both_replicas_draws=12, both_replicas_resamples=46,
                  full_row_equivalent_bytes=607744, audit_replica_bytes=24)


def _read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or redirected file {path}")
    return path.read_bytes()


def _json(path):
    raw = _read(path)
    return json.loads(raw), sha256(raw).hexdigest()


def _hash(value, size=64):
    return isinstance(value, str) and re.fullmatch(f"[a-f0-9]{{{size}}}", value) is not None


def frozen_questions():
    bank = EXP2 / "v0.5/logs/dataset.tar.gz"
    if sha256(_read(bank)).hexdigest() != BANK_SHA:
        raise ValueError("Countdown archive digest mismatch")
    with tarfile.open(bank) as archive:
        raw = archive.extractfile("author_test.jsonl").read()
    if sha256(raw).hexdigest() != TEST_SHA:
        raise ValueError("Countdown test digest mismatch")
    questions = [json.loads(line) for line in raw.splitlines()][FIRST:FIRST + len(SEEDS) * GROUPS]
    table = BASE.parents[2] / "writing/pre_submission/scale14/candidate_questions.csv"
    data = _read(table).replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != TABLE_SHA:
        raise ValueError("Candidate table digest mismatch")
    ids = []
    for pos, (row, question) in enumerate(zip(csv.DictReader(data.decode().splitlines()), questions, strict=True)):
        sid = digest([sorted(question["numbers"]), question["target"]])
        if (sid != question["semantic_id"] or row["semantic_id"] != sid
                or int(row["seed"]) != SEEDS[pos // GROUPS] or int(row["index"]) != pos % GROUPS
                or int(row["split_index"]) != FIRST + pos
                or int(row["source_index"]) != question["source_index"]):
            raise ValueError(f"Question mismatch at {pos}")
        question["split_index"] = FIRST + pos
        ids.append(sid)
    if digest(ids) != IDS_SHA or len(set(ids)) != len(SEEDS) * GROUPS:
        raise ValueError("Wrong or duplicate confirmation questions")
    return questions


def _check_trace(trace, row, question):
    sid = question["semantic_id"]
    keys = [int(digest(["v1.0", row["seed"], "probe", sid, i])[:16], 16) & ((1 << 63) - 1)
            for i in range(0, 8, 2)]
    if (trace.get("engineering_prefix_only") or trace["semantic_id"] != sid
            or trace["seeds"] != keys or trace["width"] != 2 or len(trace["outcomes"]) != 8
            or not 0 <= trace["row_error"] <= 2e-6 or not 1 <= len(trace["prompt"]) <= 512):
        raise ValueError("Invalid main trace identity, random streams or row error")
    lengths = []
    for outcome in trace["outcomes"]:
        tokens = outcome["tokens"]
        if (not 1 <= len(tokens) <= 1024 or EOS in tokens[:-1]
                or any(type(t) is not int or not 0 <= t < VOCAB for t in tokens)
                or (tokens[-1] != EOS and len(tokens) != 1024)
                or outcome["truncated"] is not (tokens[-1] != EOS)
                or not _hash(outcome["q_sha256"]) or digest(tokens) != outcome["token_sha256"]):
            raise ValueError("Bad response token receipt")
        computed = grade(outcome["text"], question, outcome["invalid_token"])
        if computed != (outcome["reward"], outcome["reason"], outcome["detail"]):
            raise ValueError("Expression grade mismatch")
        lengths.append(len(tokens))
    rewards = [o["reward"] for o in trace["outcomes"]]
    if (trace["rewards"] != rewards or row["rewards"] != rewards
            or trace["advantages"] != [2 * reward - sum(rewards) / 4 for reward in rewards]
            or trace["q_sha256"] != digest([o["q_sha256"] for o in trace["outcomes"]])
            or trace["valid_tokens"] != sum(lengths) or row["valid_tokens"] != sum(lengths)):
        raise ValueError("Inconsistent rewards, advantages or token count")
    for i, (key, stream, proof) in enumerate(zip(keys, trace["rng"]["streams"],
                                                trace["normalization"], strict=True)):
        pair = lengths[2*i:2*i+2]
        n = max(pair)
        if (proof["lengths"] != pair or proof["shape"] != [n, 2, VOCAB]
                or not _hash(proof["raw_sha256"]) or not _hash(proof["effective_sha256"])
                or stream["seed"] != key or stream["draws"] != 16 * ((n+15)//16)
                or stream["start"] == stream["end"] or stream["device"] != "npu:0"):
            raise ValueError("Invalid microbatch trace")
        for field in ("normalization_error", "rounding_error"):
            errs = proof[field]
            if len(errs) != n or any(len(e) != 2 or not all(abs(x) <= 2e-6 for x in e) for e in errs):
                raise ValueError("Non-finite or out-of-tolerance normalization")
    return lengths


def _check_packets(folder, packets, lengths):
    if len(packets["pairs"]) != 4 or packets["lengths"] != lengths:
        raise ValueError("Wrong packet or lane count")
    for lane, proof in enumerate(packets["pairs"]):
        _, offsets = positions(lengths, lane)
        block = folder / f"pair_{lane}"
        if (block.is_symlink() or proof["positions"] != offsets.tolist()
                or proof["rows"] != len(offsets) or proof["vocab"] != VOCAB
                or not 0 <= proof["q_row_error"] <= 2e-6
                or not _hash(proof["q_sha256"]) or not _hash(proof["aux_sha256"])
                or set(proof["wire_sha256"]) != set(LABELS[1:9])
                or set(proof["wire_bytes"]) != set(LABELS[1:9])
                or {p.stem for p in block.glob("*.bin")} != set(LABELS[1:9])):
            raise ValueError("Invalid packet inventory or offsets")
        for label in LABELS[1:9]:
            raw = _read(block / (label + ".bin"))
            if (len(raw) != len(offsets) * WIDTHS[label.split(".")[0]]
                    or len(raw) != proof["wire_bytes"][label]
                    or sha256(raw).hexdigest() != proof["wire_sha256"][label]):
                raise ValueError(f"Packet size or digest changed at {block}/{label}")


def _check_workers(workers, lengths, cost):
    if ([w["rank"] for w in workers] != [0, 1] or not _hash(workers[0]["signature"])
            or workers[0]["signature"] != workers[1]["signature"]):
        raise ValueError("Workers disagree on gradient layout or logits")
    errors = []
    for worker in workers:
        if worker["parameter_count"] != PARAMETERS or len(worker["parity"]) != 4:
            raise ValueError("Incomplete parameter or microbatch coverage")
        for i, proof in enumerate(worker["parity"]):
            if (proof["passed"] is not True or proof["mode"] != "same_weights"
                    or proof["checked"] != sum(lengths[2*i:2*i+2])
                    or not 0 <= proof["max_error"] <= 2e-6):
                raise ValueError("Same-weight probability check failed")
            errors.append(proof["max_error"])
    for name in ("decode_s", "backward_s", "gram_s"):
        if any(w[name] < 0 for w in workers) or sum(w[name] for w in workers) != cost[name]:
            raise ValueError("Inconsistent worker timings")
    return max(errors)


def _group(folder, identity_hash, seed, i, question):
    if folder.is_symlink():
        raise ValueError(f"Redirected group {folder}")
    row, checksum = _json(folder / "row.json")
    trace, trace_sha = _json(folder / "trace.json")
    packets, packets_sha = _json(folder / "packets.json")
    if (checksum != _json(folder / "seal.json")[0] or trace_sha != row["trace_sha256"]
            or packets_sha != row["packets_sha256"] or row["identity_sha256"] != identity_hash
            or row["phase"] != "confirmation" or row["seed"] != seed
            or type(row["index"]) is not int or row["index"] != i
            or row["split_index"] != question["split_index"] or row["semantic_id"] != question["semantic_id"]
            or packets["key"] != question_key("d14-confirmation", seed, question, trace)
            or row["labels"] != list(LABELS) or row.get("smoke_coefficients")
            or any(type(r) is not int or r not in (0, 1) for r in row["rewards"])):
        raise ValueError(f"Changed evidence or group binding at {folder}")
    lengths = _check_trace(trace, row, question)
    _check_packets(folder, packets, lengths)
    n = row["valid_tokens"]
    cost = row["cost"]
    if (type(n) is not int or cost["audit_json_bytes"] != (folder / "packets.json").stat().st_size
            or any(type(cost[k]) is not int or cost[k] != rate*n for k, rate in COST_RATES.items())
            or any(type(cost[k]) not in (float, int) or not math.isfinite(cost[k]) or cost[k] < 0
                   for k in TIMES)):
        raise ValueError(f"Incorrect cost at {folder}")
    maximum = _check_workers(row["workers"], lengths, cost)
    mixed = len(set(row["rewards"])) > 1
    measurements = validate_gram(row["gram"], mixed)
    return dict(seed=seed, index=i, split_index=row["split_index"], semantic_id=row["semantic_id"],
                correct=sum(row["rewards"]), mixed=mixed, valid_tokens=n, row_sha256=checksum,
                max_probability_error=maximum, cost=cost, **measurements), trace["prompt"]


def read_run(source, release):
    """Only count sealed contiguous prefixes. A complete marker binds the full row list."""
    if not _hash(release):
        raise ValueError("Missing frozen release digest")
    if any(p.name.isdigit() and p.name not in {str(s) for s in SEEDS} for p in source.iterdir()):
        raise ValueError("Unexpected seed directory")
    questions = frozen_questions()
    records, coverage = [], []
    run_id = None
    for block, seed in enumerate(SEEDS):
        folder = source / str(seed)
        marker = folder / "complete.json"
        selected = questions[block * GROUPS:(block + 1) * GROUPS]
        groups = sorted(folder.glob("group_*"))
        if folder.is_symlink() or [p.name for p in groups] != [f"group_{i:03d}" for i in range(len(groups))]:
            raise ValueError(f"Redirected or non-contiguous seed {seed}")
        details = dict(seed=seed, observed=len(groups), complete=False, correct=0, mixed=0)
        coverage.append(details)
        if not groups and not marker.exists() and not (folder / "identity.json").exists():
            continue
        identity, file_sha = _json(folder / "identity.json")
        if (len(groups) > GROUPS or identity["seed"] != seed or identity["protocol"] != "EXP-003/v0.5"
                or identity["model"] != "Qwen3-14B" or identity["source"] != "official-initial"
                or identity["updates"] != 0 or identity["phase"] != "confirmation"
                or identity["model_sha256"] != MODEL_SHA or identity["release"] != release
                or not _hash(identity["git_sha"], 40) or identity["labels"] != list(LABELS)
                or identity["split"] != IDS_SHA
                or identity["questions"] != [q["semantic_id"] for q in selected]):
            raise ValueError(f"Wrong run identity for seed {seed}")
        binding = identity["run"], identity["git_sha"]
        if run_id and run_id != binding:
            raise ValueError("Mixed runs or source revisions")
        run_id = binding
        prompts, hashes = [], []
        for i, group in enumerate(groups):
            record, prompt = _group(group, file_sha, seed, i, selected[i])
            records.append(record)
            prompts.append(prompt)
            hashes.append(record["row_sha256"])
            details["correct"] += record["correct"]
            details["mixed"] += int(record["mixed"])
        if len(groups) == GROUPS and (not details["correct"] or identity["prompts"] != digest(prompts)):
            raise ValueError(f"All-zero rewards or changed prompt list for seed {seed}")
        if marker.exists():
            expected = dict(seed=seed, phase="confirmation", groups=GROUPS,
                            identity_sha256=file_sha, rows=hashes)
            if len(groups) != GROUPS or _json(marker)[0] != expected:
                raise ValueError(f"Invalid final seal for seed {seed}")
            details["complete"] = True
        details["identity_sha256"] = file_sha
    if not run_id:
        raise ValueError("No confirmation records")
    return run_id, coverage, records
