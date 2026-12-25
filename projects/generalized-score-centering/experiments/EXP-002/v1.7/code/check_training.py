"""Verify the small evidence export on disk without loading accelerator checkpoints."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import tarfile


SEEDS = [2026121401, 2026121402, 2026121403]
ARMS = ["L0", "MC6", "C23"]
BUNDLE = "e3555af87cd766410a5f6f4bdcb8558c0ac4be2ad2277c5ca5247ca47f632dc7"
TABLE = Path(__file__).resolve().parents[2] / "v1.4/engineering/arm17/question_table.json"


def digest(obj):
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return sha256(data.encode()).hexdigest()


def require(test, message):
    if not test:
        raise ValueError(message)


def verify_trace(trace, seed, purpose):
    rewards = [o["reward"] for o in trace["outcomes"]]
    require(len(rewards) == 8 and set(rewards) <= {0, 1} and rewards == trace["rewards"], "reward")
    advantages = [2 * r - sum(rewards)/4 for r in rewards]
    require(trace["advantages"] == advantages and trace["row_error"] <= 2e-6, "advantage or q")
    sid = trace["semantic_id"]
    keys = [int(digest(["v1.0", seed, purpose, sid, i])[:16], 16) & ((1 << 63) - 1)
            for i in range(0, 8, 2)]
    require(trace["seeds"] == keys and trace["width"] == 2, "main stream")
    require(trace["q_sha256"] == digest([o["q_sha256"] for o in trace["outcomes"]]), "q binding")
    lengths = []
    for item in trace["outcomes"]:
        tokens = item["tokens"]
        require(0 < len(tokens) <= 1024 and 151645 not in tokens[:-1]
                and (tokens[-1] == 151645 or len(tokens) == 1024), "mask or EOS")
        require(digest(tokens) == item["token_sha256"], "tokens")
        lengths.append(len(tokens))
    require(sum(lengths) == trace["valid_tokens"], "denominator")
    return lengths


def verify_group(files, stem, position, seed, schedule):
    trace = json.loads(files[stem + "/trace.json"])
    item = json.loads(files[stem + "/receipt.json"])
    lengths = verify_trace(trace, seed, "train")
    sid = trace["semantic_id"]
    if schedule is not None:
        require(schedule[position] == sid, "training prompt order")
    key = digest(["D22-C/v1.7", seed, position, sid, trace["q_sha256"]])
    require(item["position"] == position and item["semantic_id"] == sid and item["key"] == key,
            "group or auxiliary stream")
    require(item["trace"] == digest(trace) and item["lengths"] == lengths and
            item["rewards"] == trace["rewards"] and item["valid_tokens"] == sum(lengths)
            and item["q"] == trace["q_sha256"], "trace receipt changed")
    for arm in ARMS[1:]:
        pieces = [files[f"{stem}/{arm}_{p}.bin"] for p in range(4)]
        require(all(len(part) == 12 * sum(lengths[2*i:2*i+2]) for i, part in enumerate(pieces)),
                "packet width")
        require(sha256(b"".join(pieces)).hexdigest() == item["packets"][arm], "packet digest")
    return item


def check_geometry(entry, reference, first):
    # The optimizer measures tensorwise FP32 norms. The geometry receipt uses
    # tiled FP64 products. Cross-check the two reductions separately from the
    # actual checkpoint tensors in check_displacements.py.
    for kind in ("gradient", "update"):
        values = entry[kind]
        a, b = values["reference_norm"], values["norm"]
        require(all(math.isfinite(x) and x >= 0 for x in (a, b, values["error2"]))
                and math.isclose(abs(a-b), values["norm_error"], rel_tol=1e-9, abs_tol=1e-15),
                "inconsistent FP64 norms")
        field = "norm" if kind == "gradient" else "delta_l2"
        require(all(math.isfinite(r["sgd"][field]) and r["sgd"][field] >= 0 for r in (entry, reference)),
                "invalid optimizer norm")
        if a * b:
            cosine = values["cosine"]
            require(abs(cosine) <= 1 + 1e-10 and math.isclose(
                values["error2"], a*a + b*b - 2*a*b*cosine, rel_tol=1e-8, abs_tol=1e-15),
                "distance identity")
        else:
            require(values["cosine"] is None and values["error2"] == a*a + b*b, "zero geometry")
    if first:
        require(math.isclose(entry["update"]["error2"], entry["trajectory_error2"],
                             rel_tol=1e-5, abs_tol=1e-15), "first displacement differs from trajectory")


def check_tensors(record, proof):
    require((record["seed"], record["step"]) == (proof["seed"], proof["step"]), "check identity")
    for arm, entry in record["arms"].items():
        require(math.isclose(proof["fp32"][arm], entry["sgd"]["delta_l2"],
                             rel_tol=1e-9, abs_tol=1e-16), "applied FP32 step")
        if arm != "L0":
            for measured, claimed in (
                    (proof["fp64"][arm], entry["update"]["norm"]),
                    (proof["fp64"]["L0"], entry["update"]["reference_norm"]),
                    (proof["update_error2"][arm], entry["update"]["error2"]),
                    (proof["trajectory_error2"][arm], entry["trajectory_error2"])):
                require(math.isclose(measured, claimed, rel_tol=1e-9, abs_tol=1e-16),
                        "checkpoint geometry")


def verify(path, stage):
    files = {}
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            require(member.isfile() and member.name not in files, "non-file or duplicate member")
            files[member.name] = archive.extractfile(member).read()
    identity = json.loads(files["identity.json"])
    smoke = stage == "smoke"
    seeds = SEEDS[:1] if smoke else SEEDS
    steps = 4 if stage == "full" else 1
    gate = json.loads(files["smoke.json" if smoke else "r2.json"])
    require(gate == dict(passed=True, seeds=seeds, steps=1), "wrong gate")
    require(identity["bundle"] == BUNDLE and identity["arms"] == ARMS and identity["seeds"] == SEEDS
            and identity["parameters"] == 1720574976 and identity["lr"] == 0.01 and identity["clip"] == 1,
            "execution freeze")
    table = json.loads(TABLE.read_bytes())["seeds"]
    records = []
    validation = set()
    initial = set()
    for seed in seeds:
        parent = None
        schedule = None if smoke else table[str(seed)]["ids"]
        for step in range(1, steps+1):
            root = f"{seed}/step-{step:02}"
            seal = json.loads(files[root + "/seal.json"])
            require((seal["seed"], seal["step"], seal["parent"], seal["experiment"])
                    == (seed, step, parent, digest(identity)), "step lineage")
            for name, expected in seal["files"].items():
                if not name.endswith(".pt"):
                    require(sha256(files[root + "/" + name]).hexdigest() == expected, "changed " + name)
            parent = digest(seal)
            reload = json.loads(files[f"{seed}/reload-{step:02}.json"])
            require(reload == dict(seed=seed, step=step, seal=parent, arms=ARMS, verified=True), "restore")
            rec = json.loads(files[root + "/step.json"])
            if not smoke:
                proof = json.loads(files[f"proofs/{seed}_{step:02}.json"])
                marker_hash = sha256(files[f"{seed}/reload-{step:02}.json"]).hexdigest()
                require(proof["reload_sha256"] == marker_hash, "proof identity")
                check_tensors(rec, proof)
            initial.add(rec["initial_bf16"])
            require((rec["seed"], rec["step"], rec["engineering"]) == (seed, step, smoke), "wrong run")
            items = [verify_group(files, f"{root}/group-{pos:03}", pos, seed, schedule)
                     for pos in range(8*(step-1), 8*step)]
            require(rec["batch"] == digest(items) and rec["tokens"] == sum(g["valid_tokens"] for g in items)
                    and rec["correct"] == sum(sum(g["rewards"]) for g in items)
                    and rec["mixed"] == sum(len(set(g["rewards"])) > 1 for g in items), "batch mismatch")
            for arm in ARMS:
                entry = rec["arms"][arm]
                require(entry["batch"] == rec["batch"] and entry["sgd"]["valid_tokens"] == rec["tokens"]
                        and entry["checkpoint"] == seal["files"][arm + ".pt"], "unpaired arms")
                require(entry["wire_bytes"] == rec["tokens"] * (607744 if arm == "L0" else 12), "bytes")
                if step == 1 or rec["mixed"]:
                    require(all(entry["sgd"][k] > 0 for k in ("norm", "delta_l2", "bf16_changes")),
                            "missing signal")
                    require(all(entry["costs"][k] > 0 for k in ("forward_s", "backward_s", "optimizer_s",
                            "h2d_s", "d2h_s", "checkpoint_s", "peak_allocated_bytes")), "cost data")
                if arm != "L0":
                    check_geometry(entry, rec["arms"]["L0"], step == 1)
                if not smoke and step in (1, 4):
                    traces = json.loads(files[f"{root}/eval_{arm}.json"])
                    for trace in traces:
                        verify_trace(trace, seed, "eval")
                    ids = tuple(t["semantic_id"] for t in traces)
                    validation.add(ids)
                    require(len(set(ids)) == 4 and len(ids) == 4 and not set(ids).intersection(schedule),
                            "validation leakage")
                    correct = sum(sum(t["rewards"]) for t in traces)
                    require(rec["evaluation"][arm] == dict(correct=correct, responses=32,
                            accuracy=correct/32), "evaluation")
            records.append(rec)
    require(len(initial) == 1 and len(validation) == (0 if smoke else 1), "initial or evaluation mismatch")
    if stage == "full":
        end = json.loads(files["complete.json"])
        metrics = list(csv.DictReader(io.StringIO(files["metrics.csv"].decode())))
        require(end["metrics_sha256"] == sha256(files["metrics.csv"]).hexdigest()
                and len(metrics) == 36 and end["status"] == "COMPLETE", "terminal metrics")
        for step in range(1, 5):
            group = [r["arms"] for r in records if r["step"] == step]
            mc, pooled = [sum(x[arm]["trajectory_error2"] for x in group) for arm in ARMS[1:]]
            gain = 1 - pooled/mc if mc else None
            require(end["comparisons"][step-1]["trajectory_gain"] == gain, "trajectory gain")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("stage", choices=("smoke", "r2", "full"))
    parser.add_argument("--proofs", type=Path, help="External proof directory required for smoke only")
    args = parser.parse_args()
    records = verify(args.archive, args.stage)
    if args.stage == "smoke":
        if not args.proofs:
            parser.error("Smoke requires --proofs")
        for record in records:
            proof = args.proofs / f"{record['seed']}_{record['step']:02}.json"
            check_tensors(record, json.loads(proof.read_bytes()))
    print(json.dumps(dict(stage=args.stage, verified_steps=len(records),
                          arm_updates=3*len(records), groups=8*len(records),
                          tokens=sum(r["tokens"] for r in records),
                          mixed=sum(r["mixed"] for r in records))))
