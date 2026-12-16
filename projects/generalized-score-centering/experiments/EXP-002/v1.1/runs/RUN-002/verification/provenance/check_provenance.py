"""CPU provenance check for EXP-002 v1.1 RUN-002. Prints JSON. Reads no .pt files."""
import argparse
import ast
import base64
from collections import Counter
import csv
from fractions import Fraction
from hashlib import sha1, sha256
from itertools import combinations
import json
import lzma
import math
import operator
from pathlib import Path
import random
import re
import subprocess
import tarfile


RUN = Path(__file__).resolve().parents[2]
VERSION = RUN.parents[1]
EXPERIMENT = VERSION.parent
SEEDS = [2026121401, 2026121402, 2026121403]
POINTS = ("initial", "A32", "B32")
GIT_SHA = "6486504be6e6849e3373296c0fe18f341bbba5e0"
GITHUB_SHA = "e79b3efb223a8a6db6ef99a03e383ceeeace7f917fbed5fef51e50078ff6986d"
INVENTORY_SHA = "73fceb04e9d20c7759847962381cbe6f8d4792adb3506c0b86dc5bafbb347508"


def digest(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return sha256(raw.encode()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def receipt(path):
    record = read(path)
    assert record["sha256"] == digest(record["data"]), path
    return record["data"]


def git_files(contents):
    """Compare the release with Git blobs directly, independent of checkout EOL settings."""
    directories = ("v0.6/code", "v0.6/engineering", "v1.1/code")
    storage = subprocess.check_output(
        ["git", "rev-parse", "--show-object-format"], cwd=EXPERIMENT
    ).strip()
    commit, blob_hash = {b"sha1": (GIT_SHA, sha1), b"sha256": (GITHUB_SHA, sha256)}[storage]
    tree = subprocess.check_output(
        ["git", "ls-tree", "-r", commit, "--", *directories, "v1.1/"], cwd=EXPERIMENT
    )
    objects = {}
    for line in tree.decode().splitlines():
        meta, path = line.split("\t", 1)
        source = Path(path)
        if source.parent.as_posix() in directories:
            key = f"code/{source.name}"
        elif source.parent.as_posix() == "v1.1":
            key = source.name
        else:
            continue
        if key in contents:
            assert key not in objects, key
            objects[key] = meta.split()[-1]
    assert set(objects) == set(contents)
    for key, raw in contents.items():
        # ls-tree may refer to a CRLF blob that was normalized on release.
        header = f"blob {len(raw)}\0".encode()
        if blob_hash(header + raw).hexdigest() != objects[key]:
            blob = subprocess.check_output(["git", "cat-file", "blob", objects[key]], cwd=EXPERIMENT)
            assert blob.replace(b"\r\n", b"\n") == raw, key


def check_freeze(root, files):
    launch = read(RUN / "logs/platform_receipt.json")
    command = (RUN / "logs/platform_command.txt").read_bytes()
    assert sha256(command).hexdigest() == launch["command_sha256"]
    payload = max(command.split(), key=len).split(b";")[0]
    assert lzma.decompress(base64.b64decode(payload)) == (RUN / "logs/deploy.py").read_bytes()
    assert command.endswith(f"--expanded --dispatch-sha256 {launch['dispatch_sha256']}'".encode())
    freeze = read(root / "execution_freeze.json")
    for name in ("execution_freeze.json", "run_manifest.json", "allocation.json", "complete.json", "verified.json"):
        assert read(root / name) == read(RUN / name), name
    for key, path in {
        "dispatch": RUN / "dispatch.json", "amendment": RUN / "execution_amendment.md",
        "audit": RUN / "implementation_audit.md", "parent": RUN.parent / "RUN-001/dispatch.json",
        "protocol_freeze": VERSION / "protocol_freeze.md", "inputs": VERSION / "input_check.json",
    }.items():
        reference = launch if key == "dispatch" else freeze
        assert sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == reference[key + "_sha256"], path

    release = RUN / "release_6486504.tar.gz"
    assert sha256(release.read_bytes()).hexdigest() in (RUN / "implementation_audit.md").read_text("utf8")
    with tarfile.open(release) as archive:
        contents = {f.name: archive.extractfile(f).read() for f in archive}
        assert len(contents) == len(archive.getmembers())
    raw = contents.pop("release.json")
    assert sha256(raw).hexdigest() == freeze["release_sha256"]
    manifest = json.loads(raw)
    assert manifest["commit"] == freeze["commit"] == GIT_SHA
    assert manifest["files"] == {key: sha256(value).hexdigest() for key, value in contents.items()}
    git_files(contents)
    pins = re.findall(r"\]\(([^)]+)\) .([0-9a-f]{64})", contents["protocol_freeze.md"].decode())
    assert len(pins) == 6
    for name, pin in pins:
        assert manifest["files"][name] == pin
        assert contents[name] == (VERSION / name).read_bytes().replace(b"\r\n", b"\n")

    prior = root.parent / "qualification-six-001"
    proof = read(prior / "qualification.json")
    assert digest(proof) == launch["qualification_sha256"] == freeze["qualification_sha256"]
    assert read(prior / "decision.json")["tier"] == "BLOCKED"
    assert read(prior / "stop.json")["error"].strip().endswith("Neither frozen tier fits remaining time")
    assert read(prior / "dispatch.json") == read(RUN.parent / "RUN-001/dispatch.json")
    previous = digest(read(prior / "dispatch.json"))
    startup = (RUN / "logs/platform_start.log").read_text("utf8").splitlines()
    assert f"RELEASE {freeze['path']}" in startup
    for stage in ("numerical", "continuous", "first", "restarted", "compare", "gram", "eval_initial", "eval_a2", "eval_b2"):
        record = read(prior / "completed" / f"{stage}.json")
        folder = prior / "attempts" / stage / record["attempt"]
        assert f"VERIFIED {stage} {digest(record)}" in startup
        assert record["previous"] == previous and record == read(folder / "prepared.json")
        assert read(folder / "sealed.json") == {"sha256": digest(record)}
        if stage == "numerical":
            previous = digest(proof["identity"])
        else:
            previous = digest(record)
            assert previous == proof["stages"][stage]["receipt_sha256"]
        if stage == "compare":
            parity = (folder / "work/parity.json").read_bytes()
            assert sha256(parity).hexdigest() == proof["parity_sha256"] == record["files"]["parity.json"]
            assert json.loads(parity)["exact"] and [x["seed"] for x in json.loads(parity)["seeds"]] == SEEDS

    clock = read(root / "allocation.json")
    expected = dict(read(RUN / "dispatch.json"), window_start=clock["started"], end=clock["end"],
                    timings=proof["timings"], error_bounds=proof["error_bounds"], qualification_sha256=digest(proof))
    assert freeze == expected and read(root / "verified.json") == {"execution": digest(freeze)}
    assert freeze["seeds"] == SEEDS and freeze["tier"] == "large" and freeze["layout"] == "six"
    assert freeze["end"] - freeze["window_start"] == freeze["runtime_seconds"] == 100800
    assert freeze["optimizer"] == dict(clip=1, lr=.01, momentum=0, name="SGD", weight_decay=0)
    run = read(root / "run_manifest.json")
    assert run["execution"] == freeze and run["status"] == "COMPLETE"
    assert run["started"] == clock["started"] < run["finished"] <= clock["end"]
    assert sha256((root / "run_manifest.json").read_bytes()).hexdigest() == read(root / "complete.json")["sha256"]
    for path, pin in run["files"].items():
        assert files["result/" + path]["sha256"] == pin
    attempt = root / "attempts" / run["attempt"]
    assert list((root / "attempts").iterdir()) == [attempt] and launch["attempt"].endswith(run["attempt"])
    hardware = read(attempt / "hardware.json")
    assert hardware["host"] == launch["pod"] and hardware["packages"] == read(VERSION / "input_check.json")["model_check"]["packages"]
    assert [int(x) for x in hardware["devices"]] == sum(launch["physical_pairs"], [])
    assert re.findall(r"\|\s+(\d+)\s+910B2\s+\|\s+OK\b", hardware["smi"]) == hardware["devices"]
    assert all(launch[k] == freeze[k] for k in ("resume", "priority", "retry_limit", "image"))
    with (attempt / "devices.jsonl").open(encoding="utf8") as stream:
        monitors = Counter(json.loads(line)["code"] for line in stream)
    assert set(monitors) == {0}
    summary = dict(commit=GIT_SHA, protocol_pins=len(pins), matched_git_blobs=len(contents),
                   qualification_stages=9, engineering_restart_exact=True, formal_attempts=1,
                   wall_seconds=run["finished"] - run["started"], physical_pairs=launch["physical_pairs"],
                   successful_device_polls=monitors[0])
    return freeze, attempt, summary


def questions():
    source = read(VERSION / "split_summary.json")["sources"]
    for path, pin in source["sha256"].items():
        assert sha256((EXPERIMENT / path).read_bytes()).hexdigest() == pin
    with tarfile.open(EXPERIMENT / "v0.5/logs/dataset.tar.gz") as archive:
        splits = {}
        for name, reference in read(EXPERIMENT / "v0.5/data_manifest.json")["splits"].items():
            raw = archive.extractfile(name + ".jsonl").read()
            assert sha256(raw).hexdigest() == reference["sha256"]
            rows = [json.loads(line) for line in raw.splitlines()]
            ids = [digest([sorted(row["numbers"]), row["target"]]) for row in rows]
            assert ids == [row["semantic_id"] for row in rows] and digest(ids) == reference["ids_sha256"]
            splits[name] = {sid: dict(row, interface="tags") for sid, row in zip(ids, rows)}
            assert len(splits[name]) == len(ids) == reference["count"]
        original = [json.loads(line) for line in archive.extractfile("author_original.jsonl")]
    assert all(a.keys().isdisjoint(b) for a, b in combinations(splits.values(), 2))
    ids = {digest([sorted(x["numbers"]), x["target"]]) for x in original}
    rg = set().union(*(value.keys() for key, value in splits.items() if key.startswith("rg_")))
    assert len(original) == 20000 and len(original) - len(ids) == len(ids & rg) == 3
    ordered = sorted(ids - rg, key=lambda sid: sha256(f"2026121101:split:{sid}".encode()).digest())
    order = ("screen", "ablate", "reward", "smoke", "test", "train")
    assert ordered == [sid for name in order for sid in splits["author_" + name]]
    return splits["author_train"], splits["author_test"]


def score(outcome, question):
    """Re-grade archived text with exact arithmetic, without invoking the experiment."""
    tags = re.findall(r"<answer>(.*?)</answer>", outcome["text"], re.DOTALL)
    if outcome["invalid_token"] or not tags:
        return 0
    expression = tags[-1].strip()
    if not re.fullmatch(r"[-0-9+*/() \t\r\n]+", expression):
        return 0
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.USub: operator.neg, ast.UAdd: operator.pos}
    used = []

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            used.append(node.value)
            return Fraction(node.value)
        if isinstance(node, ast.UnaryOp):
            return ops[type(node.op)](evaluate(node.operand))
        if isinstance(node, ast.BinOp):
            return ops[type(node.op)](evaluate(node.left), evaluate(node.right))
        raise ValueError("Invalid operation")

    try:
        value = evaluate(ast.parse(expression, mode="eval").body)
    except (SyntaxError, ValueError, KeyError, ArithmeticError, RecursionError):
        return 0
    return int(value == question["target"] and sorted(used) == sorted(question["numbers"]))


def stream_key(seed, purpose, sid, offset):
    return int(digest(["v1.0", seed, purpose, sid, offset])[:16], 16) % (1 << 63)


def verify_trace(trace, question, seed, purpose, device, counts, keys):
    sid = question["semantic_id"]
    assert trace["semantic_id"] == sid and len(trace["prompt"]) <= 512
    # This frozen template encodes each digit as a token in [15,24]. The last three are the example.
    groups = re.findall(r"\d+", "".join(str(k - 15) if 15 <= k <= 24 else " " for k in trace["prompt"]))
    assert list(map(int, groups)) == question["numbers"] + [question["target"], 1, 2, 3], sid
    outcomes = trace["outcomes"]
    assert len(outcomes) == 8 and trace["width"] == 2
    lengths = [len(o["tokens"]) for o in outcomes]
    assert trace["valid_tokens"] == sum(lengths)
    rewards = [score(item, question) for item in outcomes]
    assert rewards == trace["rewards"] == [item["reward"] for item in outcomes], (seed, sid)
    assert trace["advantages"] == [2 * (r - sum(rewards) / 8) for r in rewards]
    assert trace["q_sha256"] == digest([item["q_sha256"] for item in outcomes])
    for item in outcomes:
        tokens = item["tokens"]
        assert digest(tokens) == item["token_sha256"] and 1 <= len(tokens) <= 1024
        assert all(0 <= token < 151936 for token in tokens) and 151645 not in tokens[:-1]
        assert item["truncated"] == (tokens[-1] != 151645) and (not item["truncated"] or len(tokens) == 1024)
        counts["truncated"] += item["truncated"]
        counts["invalid_token_flags"] += item["invalid_token"]
    counts["regraded"] += len(outcomes)
    assert 0 <= trace["row_error"] <= 2e-6
    assert trace["rng"]["torch"] == "2.10.0+cpu"
    assert trace["seeds"] == [stream_key(seed, purpose, sid, offset) for offset in range(0, 8, 2)]
    for pair, (key, state, part) in enumerate(zip(trace["seeds"], trace["rng"]["streams"],
                                                 trace["normalization"], strict=True)):
        keys[key] += 1
        width = lengths[2*pair:2*pair+2]
        n = max(width)
        assert part["lengths"] == width and part["shape"] == [n, 2, 151936]
        assert state["seed"] == key and state["device"] == device
        assert state["draws"] == 16 * math.ceil(n / 16)
        # Empirical state layout of this archived runtime. This checks consistency, not independence.
        assert bytes.fromhex(state["start"]) == key.to_bytes(8, "little") + bytes(8)
        assert bytes.fromhex(state["end"]) == key.to_bytes(8, "little") + (12 * state["draws"]).to_bytes(8, "little")
        assert all(re.fullmatch("[0-9a-f]{64}", part[k]) for k in ("effective_sha256", "raw_sha256"))
        for field in ("normalization_error", "rounding_error"):
            errors = part[field]
            assert len(errors) == n and all(len(pair) == 2 for pair in errors)
            maximum = max(abs(x) for pair in errors for x in pair)
            assert maximum <= 2e-6
            counts["max_" + field] = max(counts["max_" + field], maximum)


def check_train(case, freeze, files, train, selection, log, csv_updates, counts, keys):
    seed = int(case.name)
    assert read(case / "training_identity.json") == dict(identity=freeze, seed=seed, engineering=False)
    folder = case / "checkpoints"
    updates = receipt(case / "updates.json")
    assert len(updates) == len(list(folder.glob("attempt_*"))) == len(list(folder.glob("step_*.json"))) == 32
    group_lines = iter(z.split(maxsplit=5) for z in log if z.startswith("PAIRED_GROUP "))
    update_lines = iter(z.split() for z in log if z.startswith("PAIRED_UPDATE "))
    previous = digest([freeze, seed])
    end = freeze["window_start"]
    prompts = []
    states = set()
    optimizers = set()
    for step, update in enumerate(updates, 1):
        entry = read(folder / f"step_{step:02}.json")
        assert entry["step"] == step and entry["previous"] == previous and entry["milestone"] == (step % 8 == 0)
        assert end < update["compute_start"] < update["compute_end"] < entry["save_end"] < freeze["end"]
        end = entry["save_end"]
        assert digest(entry["update"]) == entry["update_sha256"]
        assert update == dict(entry["update"], save_end=end, save_s=entry["save_s"], finished=entry["finished"],
                              elapsed_s=entry["save_s"] + entry["update"]["compute_s"])
        previous = digest(entry)
        directory = folder / entry["directory"]
        assert read(directory / "states.json") == entry["arms"]
        for path in (directory / "sealed.json", directory / "prepared.json", folder / f"witness_{step:02}.json"):
            assert read(path) == dict(index_sha256=previous, step=step)
        if step == 8:
            assert read(case / "verified_08.json") == dict(index_sha256=previous, arms=["A", "B"])
        batch = [read(directory / f"group_{i}.json") for i in range(8)]
        assert [digest(t) for t in batch] == update["groups_sha256"]
        assert digest([t["q_sha256"] for t in batch]) == update["q_sha256"]
        assert (seed, step, 8, 64) == tuple(update[k] for k in ("seed", "step", "prompt_groups", "responses"))
        for trace, timing in zip(batch, update["timings"], strict=True):
            position = len(prompts)
            sid = selection["train"][position]
            verify_trace(trace, train[sid], seed, "train", "npu:0", counts, keys)
            prompts.append(trace["prompt"])
            assert trace["position"] == timing["position"] == position and trace["step"] == step
            expected_arms = {"A", "B"} if any(trace["advantages"]) else set()
            assert timing["backward_s"].keys() == expected_arms and all(t > 0 for t in timing["backward_s"].values())
            line = next(group_lines)
            assert list(map(int, line[1:5])) == [seed, step, position, trace["valid_tokens"]]
            assert ast.literal_eval(line[5]) == timing
        assert next(update_lines)[1:] == [str(x) for x in (seed, step, update["compute_s"], entry["save_s"])]
        tokens = sum(t["valid_tokens"] for t in batch)
        correct = sum(sum(t["rewards"]) for t in batch)
        mixed = sum(len(set(t["rewards"])) == 2 for t in batch)
        collapsed = sum(len({o["token_sha256"] for o in t["outcomes"]}) == 1 for t in batch)
        assert correct == update["correct"] and correct / 64 == update["positive_rate"]
        assert collapsed / 8 == update["collapse_rate"] and tokens == update["valid_tokens"]
        assert mixed == update["mixed_groups"] > 0 and update["empty_streak"] == 0
        for arm in ("A", "B"):
            source = files[f"seeds/{seed}/checkpoints/{directory.name}/{arm}.pt"]
            weight = entry["arms"][arm]
            assert (source["size"], source["sha256"]) == (weight["bytes"], weight["sha256"])
            status = update["arms"][arm]
            assert status["state"] == weight["state"] and status["valid_tokens"] == tokens
            states.add(status["state"]["master_sha256"])
            optimizers.add(status["state"]["optimizer_sha256"])
            assert 0 < status["norm"] < math.inf and 0 < status["delta_l2"] < math.inf and status["bf16_changes"] > 0
            factor = min(1., 1. / (status["norm"] + 1e-6))
            assert status["clipped"] == (factor < 1.) and status["post_clip_norm"] == status["norm"] * factor
            values = dict(seed=seed, step=step, arm=arm, valid_tokens=tokens, reward=correct / 64, collapse=collapsed / 8,
                          mixed=mixed, compute_s=update["compute_s"])
            values.update({k: v for k, v in status.items() if k != "state"})
            assert next(csv_updates) == {key: str(value) for key, value in values.items()}
    assert len(states) == 64 and len(optimizers) == 1
    assert next(group_lines, None) is next(update_lines, None) is None
    assert read(case / "schedule.json") == dict(ids=selection["train"], prompts_sha256=digest(prompts))
    summary = dict(paired_steps=len(updates), mixed_groups=sum(x["mixed_groups"] for x in updates),
                   tokens=sum(x["valid_tokens"] for x in updates), correct=sum(x["correct"] for x in updates),
                   distinct_master_digests=len(states), clipped={a: sum(x["arms"][a]["clipped"] for x in updates)
                                                               for a in ("A", "B")})
    return previous, updates, summary


def verify_binding(binding, policies, label, index, trace, question):
    evaluation = binding["purpose"] == "eval"
    point = label if label in POINTS else "A32"
    device = "npu:1" if evaluation and label != "initial" else "npu:0"
    assert binding == dict(seed=policies["seed"], label=label, index=index, device=device,
                           policies_sha256=digest(policies), policy_sha256=policies[point],
                           purpose="eval" if evaluation else "probe", semantic_id=trace["semantic_id"],
                           question_sha256=digest(question), prompt_sha256=digest(trace["prompt"]))


def check_positions(row, seed, label, index, counts):
    for lane, trajectory in enumerate(row["trajectories"]):
        length = row["lengths"][lane]
        n = min(4, length)
        for name, field, required in (("ht1", "positions", index < 8),
                                      ("ht2", "repeat_positions", index < 2 and label != "initial")):
            rng = random.Random(stream_key(seed, name, row["semantic_id"], lane))
            expected = []
            if required:
                for j in range(n):
                    low, high = j * length // n, (j+1) * length // n
                    expected.append((rng.randrange(low, high), high - low))
            assert [(pt["position"], pt["ht_weight"]) for pt in trajectory[field]] == expected
            counts[name + "_positions"] += len(expected)


def check_diagnostics(case, test, selection, policies, counts, keys, log):
    folder = case / "diagnostics"
    seed = policies["seed"]
    rows = {}
    measurements = iter(line.split()[1:] for line in log if line.startswith("DIAGNOSTIC "))
    batches = {}
    traces = {}
    for label in ("cal", "hold", "initial"):
        rows[label] = []
        ids = selection["cal"][:4] + selection["hold"][:4] if label == "initial" else selection[label]
        for i, sid in enumerate(ids):
            trace = receipt(folder / "traces" / (sid + ".json"))
            row = receipt(folder / label / f"row_{i:03}.json")
            assert next(measurements) == [str(seed), label, str(i), str(row["elapsed_s"])]
            assert row["binding"]["purpose"] == "probe"
            verify_binding(row["binding"], policies, label, i, trace, test[sid])
            if label != "initial":
                verify_trace(trace, test[sid], seed, "probe", "npu:0", counts, keys)
                traces[sid] = digest(trace)
            assert row["trace_sha256"] == traces[sid] and row["semantic_id"] == sid
            assert row["rewards"] == trace["rewards"]
            assert row["lengths"] == [len(o["tokens"]) for o in trace["outcomes"]]
            assert row["truncated"] == [o["truncated"] for o in trace["outcomes"]]
            assert len(row["trajectories"]) == 8
            check_positions(row, seed, label, i, counts)
            rows[label].append(row)
        for start in range(0, len(ids), 8):
            path = folder / label / f"batch_{start // 8:02}.json"
            batch = receipt(path)
            assert (batch["seed"], batch["split"], batch["start"]) == (seed, label, start)
            assert batch["rows_sha256"] == [digest(v) for v in rows[label][start:start+8]]
            batches[path.relative_to(case).as_posix()] = digest(batch)
    assert next(measurements, None) is None
    calibration = receipt(case / "calibration.json")
    evidence = [{k: row[k] for k in ("semantic_id", "gram", "lengths", "proxy", "rewards")} for row in rows["cal"]]
    assert calibration["ids_sha256"] == digest(selection["cal"]) and calibration["evidence_sha256"] == digest(evidence)
    mixed = {k: sum(len(set(row["rewards"])) == 2 for row in rows[k]) for k in ("cal", "hold")}
    assert mixed["cal"] == calibration["mixed"]
    return dict(calibration=calibration, hold=rows["hold"], initial=rows["initial"]), batches, mixed


def check_eval(case, test, selection, policies, counts, keys):
    summaries = {}
    correct = {}
    for label in POINTS:
        folder = case / "eval" / label
        traces = []
        correct[label] = 0
        for i, sid in enumerate(selection["eval"]):
            entry = receipt(folder / f"{i:02}.json")
            trace = entry["trace"]
            assert entry["binding"]["purpose"] == "eval"
            verify_binding(entry["binding"], policies, label, i, trace, test[sid])
            verify_trace(trace, test[sid], policies["seed"], "eval", entry["binding"]["device"], counts, keys)
            traces.append(digest(trace))
            correct[label] += sum(trace["rewards"])
        summary = receipt(folder / "complete.json")
        assert summary == dict(label=label, traces=traces, policy=digest(policies))
        summaries[label] = digest(summary)
    return summaries, correct


def check_logs(log, seed):
    assert not any("PAIRED_RESTORED" in z or "Traceback (most recent call last)" in z for z in log)
    points = [i for i, line in enumerate(log) if line.startswith("EVAL ")]
    assert [log[i] for i in points] == [f"EVAL {seed} {point} 32" for point in POINTS]
    cache, = [i for i, line in enumerate(log) if line.startswith("CACHE ")]
    warnings = [i for i, line in enumerate(log) if "error code is 107004" in line]
    assert all("rtModelDestroy execution failed" in log[i+6] for i in warnings)
    before = sum(cache < i < points[0] for i in warnings)
    after = sum(i > points[-1] for i in warnings)
    assert before + after == len(warnings)
    return dict(before_initial_eval_complete=before, after_B32_eval_complete=after)


def main(root):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    inventory = RUN / "verification/archive/hashes.json"
    assert sha256(inventory.read_bytes()).hexdigest() == INVENTORY_SHA
    files = {f["path"][8:]: f for f in read(inventory)["files"] if f["path"].startswith("RUN-002/")}
    regular = {k: v for k, v in files.items() if not k.endswith(".pt") and k != "result/logs/bootstrap.json"}
    for name, record in regular.items():
        assert sha256((root / name).read_bytes()).hexdigest() == record["sha256"], name
    freeze, attempt, launch = check_freeze(root, files)
    train, test = questions()
    test_ids = list(test)
    counts, keys = Counter(), Counter()
    splits = {name: set() for name in ("train", "cal", "hold", "eval")}
    schedules, policies_seen, hold_starts, hold_traces = [], [], [], []
    results = {}
    stages = ("training", "calibration", "hold", "initial")
    complete = {phase: [] for phase in stages}
    sealed_at = files["barriers/calibration/complete.json"]["mtime_ns"] * 1e-9
    with (root / "result/logs/updates.csv").open(encoding="utf8") as csvfile:
        csv_updates = csv.DictReader(csvfile)
        for slot, seed in enumerate(SEEDS):
            case = root / "seeds" / str(seed)
            start = 96 + 96 * slot
            selection = receipt(case / "selection.json")
            schedule = sorted(train, key=lambda sid: digest(["v1.0", seed, "schedule", sid]))[:256]
            schedules.append(set(schedule))
            assert selection == dict(train=schedule, cal=test_ids[start:start+32],
                                     hold=test_ids[start+32:start+96], eval=test_ids[384:416])
            for label, ids in selection.items():
                splits[label].update(ids)
            name = f"train_{slot}.log"
            raw = (attempt / name).read_bytes()
            assert raw == (RUN / "logs" / name).read_bytes()
            log = raw.decode("utf8", errors="replace").splitlines()
            warning = check_logs(log, seed)
            previous, updates, training = check_train(case, freeze, files, train, selection, log, csv_updates, counts, keys)
            policies = receipt(case / "policies.json")
            policies_seen.append(policies)
            assert policies["execution"] == digest(freeze) and policies["seed"] == seed
            for arm in ("A", "B"):
                assert policies[arm + "32"] == updates[-1]["arms"][arm]["state"]["bf16_sha256"]
            assert policies["weights"] == read(VERSION / "input_check.json")["model_check"]["hashes"]["model.safetensors"]
            values, batches, mixed = check_diagnostics(case, test, selection, policies, counts, keys, log)
            values["training"] = previous
            summaries, correct = check_eval(case, test, selection, policies, counts, keys)
            records = {name + ".json": digest(receipt(case / (name + ".json")))
                       for name in ("selection", "policies", "updates", "calibration")}
            assert receipt(case / "finished.json") == dict(seed=seed, execution=digest(freeze), steps=32,
                                                         records=records, batches=batches, evaluation=summaries)
            for phase in stages:
                member = receipt(root / "barriers" / phase / f"{seed}.json")
                assert member == dict(seed=seed, phase=phase, execution=digest(freeze), sha256=digest(values[phase]))
                complete[phase].append(digest(member))
            events = [json.loads(line) for line in (attempt / f"budget_{seed}.jsonl").read_bytes().splitlines()]
            assert [e["phase"] for e in events] == ["train"]*32 + ["cal"]*4 + ["hold"]*8 + ["initial"] + ["eval"]*12
            assert files[f"seeds/{seed}/calibration.json"]["mtime_ns"] * 1e-9 <= sealed_at
            hold_starts.append(next(e["at"] for e in events if e["phase"] == "hold"))
            hold_traces.extend(files[f"seeds/{seed}/diagnostics/traces/{sid}.json"]["mtime_ns"] * 1e-9
                               for sid in selection["hold"])
            results[seed] = dict(training=training, mixed=mixed, eval_correct=correct, warnings_107004=warning)
        assert next(csv_updates, None) is None
    for phase, seals in complete.items():
        assert receipt(root / "barriers" / phase / "complete.json") == seals
    for field in ("initial", "tokenizer", "runtime_tokenizer"):
        assert len({policies[field] for policies in policies_seen}) == 1
    assert min(hold_traces) > min(hold_starts) > sealed_at
    assert Counter(keys.values()) == {1: 4224, 3: 384}
    shared_keys = {stream_key(seed, "eval", sid, i) for seed in SEEDS for sid in splits["eval"] for i in range(0, 8, 2)}
    assert shared_keys == {key for key, count in keys.items() if count == 3}
    questions_by_id = train | test
    operands = [{tuple(sorted(questions_by_id[sid]["numbers"])) for sid in ids} for ids in splits.values()]
    overlap = sum(len(a & b) for a, b in combinations(splits.values(), 2))
    operand_overlap = sum(len(a & b) for a, b in combinations(operands, 2))
    assert overlap == operand_overlap == 0
    partition = dict(train_unique=len(splits["train"]), train_pair_overlap=[len(a & b) for a, b in combinations(schedules, 2)],
                     train_triple_overlap=len(set.intersection(*schedules)), train_test_overlap=len(splits["train"] & test.keys()),
                     calibration_unique=len(splits["cal"]), hold_unique=len(splits["hold"]), shared_eval_unique=len(splits["eval"]),
                     cross_split_overlap=overlap, cross_split_operand_overlap=operand_overlap,
                     first_hold_event_after_seal_s=min(hold_starts)-sealed_at,
                     first_hold_trace_after_seal_s=min(hold_traces)-sealed_at)
    return dict(status="PASS", source_files_rehashed=len(regular), checkpoint_metadata_only=len(files)-len(regular)-1,
                launch=launch, partition=partition, seeds=results, traces=counts, stream_key_multiplicity=Counter(keys.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(main(parser.parse_args().root), indent=2, sort_keys=True))
