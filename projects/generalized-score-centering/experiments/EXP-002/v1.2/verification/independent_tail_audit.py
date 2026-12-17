"""CPU-only descriptive audit for the sealed v1.2 prefix. Run with Python 3 and NumPy.

The default prints JSON. Use --save once to create the adjacent audit record.
Inputs are the raw release, receipt bundles and historical data, with no project imports.
"""

import argparse
import hashlib
import json
import statistics
import tarfile
from pathlib import Path

import numpy as np


VERSION = Path(__file__).resolve().parents[1]
EVIDENCE = VERSION / "runs/RUN-001/evidence"
SEEDS = (2026121401, 2026121402, 2026121403)
METHODS = ("MC", "MC32", "J", "Ptail", "TOP32")
WIDTH = {"MC": 4, "Ptail": 12, "TOP32": 384}
PAIR = np.dtype([("id", "<u4"), ("q", "<f8")])
EXECUTION = "1d195a6f1007f64e07e1eb46db77c5f348ef9497876642d9312b4d6d4e6a75d1"


def check(condition, context):
    if not condition:
        raise ValueError(context)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(obj):
    return digest(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())


def sealed(raw):
    obj = json.loads(raw)
    check(canonical(obj["data"]) == obj["sha256"], "seal mismatch")
    return obj["data"]


def archives():
    index = json.loads((EVIDENCE / "index.json").read_bytes())
    files = {}
    counts = [0, 0, 0]
    for item in index["bundles"]:
        if item["root"] != "RUN-001":
            continue
        path = EVIDENCE / item["archive"]
        check(path.stat().st_size == item["size"] and digest(path.read_bytes()) == item["sha256"], path)
        check(counts == item["starts"], path)
        counts = item["counts"]
        observed = {}
        manifest = {}
        with tarfile.open(path, "r|gz") as bundle:
            for member in bundle:
                check(member.isfile() and member.name not in observed, member.name)
                raw = bundle.extractfile(member).read()
                if member.name == "bundle_index.json":
                    manifest = json.loads(raw)
                    continue
                observed[member.name] = [len(raw), digest(raw)]
                if member.name.startswith("seeds/") or member.name == "execution_freeze.json":
                    check(files.setdefault(member.name, raw) == raw, member.name)
        check(manifest.get("files") == observed and len(observed) == item["files"], path)
        check(manifest["counts"] == counts and manifest["starts"] == item["starts"], path)
    check(counts == index["counts"] == [40, 37, 40], "audit applies to the sealed 117 groups")
    execution = json.loads(files["execution_freeze.json"])
    check(canonical(execution) == EXECUTION, "execution mismatch")
    release = EVIDENCE / "release.tar.gz"
    check(digest(release.read_bytes()) == index["release_sha256"], release)
    with tarfile.open(release) as bundle:
        check(digest(bundle.extractfile("release.json").read()) == execution["release_sha256"], release)
        raw = bundle.extractfile("inputs.json").read()
        check(digest(raw) == execution["inputs_sha256"], "released inputs")
    return files, json.loads(raw)["questions"]["test"]


def check_splits(questions):
    historical = VERSION.parent / "v0.5"
    manifest = json.loads((historical / "data_manifest.json").read_bytes())["splits"]
    ids = {q["semantic_id"] for q in questions.values()}
    numbers = {tuple(sorted(q["numbers"])) for q in questions.values()}
    check(len(ids) == len(numbers) == len(questions) == 120, "duplicate planned questions")
    check(set(map(int, questions)) == set(range(416, 440)) | set(range(448, 544)), "schedule")
    other_ids, other_numbers, verified_splits = set(), set(), set()
    with tarfile.open(historical / "logs/dataset.tar.gz") as bundle:
        for member in bundle:
            name = Path(member.name).stem
            if name not in manifest:
                continue
            raw = bundle.extractfile(member).read()
            check(digest(raw) == manifest[name]["sha256"], name)
            verified_splits.add(name)
            data = [json.loads(line) for line in raw.splitlines()]
            if name == "author_test":
                check(all(data[int(i)] == question for i, question in questions.items()), name)
                continue
            other_ids.update(q["semantic_id"] for q in data)
            other_numbers.update(tuple(sorted(q["numbers"])) for q in data)
    check(verified_splits == set(manifest), "missing data split")
    return {"planned_unique_semantic_ids": len(ids), "planned_unique_number_multisets": len(numbers),
            "semantic_overlap_other_v05_splits": len(ids & other_ids),
            "number_multiset_overlap_other_v05_splits": len(numbers & other_numbers)}


def inspect_payload(files, row):
    count = row["valid_tokens"]
    payload = {}
    for name, sha in row["payload_files"].items():
        raw = files[row["payload_path"] + "/" + name]
        check(digest(raw) == sha, name)
        payload[name] = raw
    aux = json.loads(payload["auxiliary.json"])
    check(canonical(aux) == row["aux_sha256"] and aux["key"] == row["aux_key"], "aux binding")
    outside = 0
    for replica in range(2):
        blocks = [b for b in aux["blocks"] if b["replica"] == replica]
        positions = [p for b in blocks for p in b["positions"]]
        check(sorted(positions) == list(range(count)), "missing position")
        for method, width in WIDTH.items():
            data = payload[f"{method}_{replica}.bin"]
            check(len(data) == row["payload_bytes"][method] == count * width, method)
            table = np.frombuffer(data, "u1").reshape(count, width)
            for block in blocks:
                portion = table[block["positions"]].tobytes()
                check(digest(portion) == block["payload_sha256"][method], method)
        for method in METHODS:
            check(len(payload[f"{method}_{replica}.bin"]) == row["payload_bytes"][method], method)
        winner = np.frombuffer(payload[f"MC_{replica}.bin"], "<u4")
        packet = payload[f"Ptail_{replica}.bin"]
        check(packet == payload[f"J_{replica}.bin"] == payload[f"P_{replica}.bin"], "winner packet")
        tail = np.frombuffer(packet, PAIR)
        check(np.array_equal(winner, tail["id"]) and winner.max() < 151936, "winner ID")
        check(np.all((tail["q"] > 0) & (tail["q"] <= 1)), "winner mass")
        head = np.frombuffer(payload[f"TOP32_{replica}.bin"], PAIR).reshape(count, 32)
        ids, probs = head["id"], head["q"]
        check(ids.max() < 151936 and np.all(np.diff(np.sort(ids), axis=1) != 0), "head IDs")
        check(np.all(probs >= 0) and probs.sum(axis=1).max() <= 1 + 1e-12, "head mass")
        delta = np.diff(probs, axis=1)
        check(np.all((delta < 0) | ((delta == 0) & (ids[:, :-1] < ids[:, 1:]))), "head order")
        matches = ids == winner[:, None]
        seen = matches.any(axis=1)
        check(np.array_equal(probs[matches], tail["q"][seen]), "visible winner mass")
        check(np.all(tail["q"][~seen] <= probs[~seen, -1]), "excluded winner too large")
        outside += int((~seen).sum())
    check(payload["TOP32_0.bin"] == payload["TOP32_1.bin"], "TOP32 repeat")
    return {"bytes": {m: len(payload[m + "_0.bin"]) for m in METHODS},
            "head_mass": float(probs.sum()), "winner_outside_both_replicas_total": outside}


def inspect_group(files, row, trace, question_id):
    rewards = trace["rewards"]
    check(row["execution"] == EXECUTION and not row["smoke_coefficients"], question_id)
    check(row["rewards"] == rewards == [out["reward"] for out in trace["outcomes"]], question_id)
    check(len(rewards) == 8 and set(rewards) <= {0, 1}, question_id)
    check(row["lengths"] == [len(out["tokens"]) for out in trace["outcomes"]], question_id)
    check(sum(row["lengths"]) == trace["valid_tokens"] == row["valid_tokens"], question_id)
    check(row["coefficients"] == [(r - sum(rewards) / 8) / 7 for r in rewards], question_id)
    labels = row["labels"]
    gram = np.asarray(row["gram"], dtype=np.float64)
    check(gram.shape == (18, 18) and len(set(labels)) == 18, "Gram shape")
    check(np.isfinite(gram).all() and np.array_equal(gram, gram.T), "Gram symmetry")
    check(np.linalg.eigvalsh(gram).min() >= -1e-12 * np.trace(gram), "Gram PSD")
    mixed = len(set(rewards)) == 2
    check(bool(gram.any()) == mixed, "constant-reward group")
    out = dict(seed=row["seed"], question=question_id, mixed=mixed, seconds=row["elapsed_s"],
               count=row["valid_tokens"], correct=sum(rewards), **inspect_payload(files, row))
    for method in METHODS:
        first = labels.index(method + ".0")
        second = first if method == "TOP32" else labels.index(method + ".1")
        mse = float(gram[first, first] + gram[second, second]) / 2
        bias2 = float(gram[first, second])
        out[method] = mse
        out[method + "_bias2"] = bias2
        out[method + "_variance"] = mse - bias2
    return out


def read_rows(files, questions):
    groups = []
    main, aux, traces = set(), set(), set()
    for seed_idx, seed in enumerate(SEEDS):
        directory = f"seeds/{seed}/"
        policy = sealed(files[directory + "policies.json"])
        seals = []
        for phase, start, size in (("cal", 416, 8), ("confirm", 448, 32)):
            for idx in range(size):
                path = directory + f"{phase}/row_{idx:03d}.json"
                if path not in files:
                    continue
                qid = start + size * seed_idx + idx
                row = sealed(files[path])
                seals.append(json.loads(files[path])["sha256"])
                check((row["seed"], row["phase"], row["index"]) == (seed, phase, idx), path)
                data = files[row["trace_path"]]
                trace = sealed(data)
                check(row["trace_sha256"] == json.loads(data)["sha256"], path)
                check(row["semantic_id"] == trace["semantic_id"] == questions[str(qid)]["semantic_id"], path)
                check(trace["prompt"] == policy["prompts"][phase][idx], path)
                traces.add(row["trace_path"])
                main.update(trace["seeds"])
                aux.add(row["aux_key"])
                group = inspect_group(files, row, trace, qid)
                if phase == "confirm":
                    groups.append(group)
            if phase == "cal":
                check(sealed(files[directory + "calibration.json"])["rows"] == seals, phase)
        if len(seals) == 40:
            check(sealed(files[directory + "finished.json"])["rows"] == seals, seed)
    check(len(main) == 4 * len(aux) == 4 * len(traces) == 4 * 117, "duplicate stream or trace")
    check(sum("/row_" in key for key in files) == 117, "unexpected receipt")
    remaining = [path for path in files if path.endswith("/trace.json") and path not in traces]
    check(len(remaining) == 1 and sealed(files[remaining[0]])["semantic_id"] == questions["509"]["semantic_id"],
          "unsealed trace")
    return groups


def mean(rows, field):
    return statistics.fmean(statistics.fmean(r[field] for r in rows if r["seed"] == seed)
                            for seed in sorted({r["seed"] for r in rows}))


def compare(rows, candidate, reference):
    def gain(selection):
        return 1 - mean(selection, candidate) / mean(selection, reference)

    mixed = [r for r in rows if r["mixed"]]
    return {
        "gain": gain(rows),
        "seed_gains": [gain([r for r in rows if r["seed"] == s]) for s in SEEDS],
        "two_complete_seeds": gain([r for r in rows if r["seed"] != SEEDS[1]]),
        "pooled_equal_question": 1 - sum(r[candidate] for r in rows) / sum(r[reference] for r in rows),
        "mixed_only_equal_seed": gain(mixed),
        "wins_on_mixed": sum(r[candidate] < r[reference] for r in mixed),
        "loss_ids": [r["question"] for r in mixed if r[candidate] > r[reference]],
    }


def audit():
    files, questions = archives()
    overlap = check_splits(questions)
    rows = read_rows(files, questions)
    mixed = [r for r in rows if r["mixed"]]
    constant = [r for r in rows if not r["mixed"]]
    missing = sorted(set(range(448, 544)) - {r["question"] for r in rows})
    check(missing == [509, 510, 511], "prefix changed")
    metrics = {}
    for method in METHODS:
        mse = mean(rows, method)
        bias2 = mean(rows, method + "_bias2")
        metrics[method] = {
            "mse": mse, "bias_squared_estimate": bias2, "bias_squared_fraction": bias2 / mse,
            "variance_estimate": mean(rows, method + "_variance"),
            "mixed_zero_mse": sum(r[method] == 0 for r in mixed),
            "bytes_per_replica": sum(r["bytes"][method] for r in rows),
        }
    return {
        "scope": "EXP-002 v1.2 RUN-001 sealed confirmation prefix, descriptive secondary audit",
        "execution_sha256": EXECUTION,
        "evidence_index_canonical_sha256": canonical(json.loads((EVIDENCE / "index.json").read_bytes())),
        "split_checks": overlap,
        "verified": [
            "All sealed calibration and confirmation groups matched raw archives and released questions.",
            "No duplicate primary stream seeds or auxiliary group keys across the sealed groups.",
            "Ptail and MC winner IDs match. Disclosed masses agree on intersections with TOP32.",
            "TOP32 replica packets are identical. One stored error direction determines its conditional MSE.",
            "All constant-reward Gram matrices are zero. Zero-risk groups enter both mean risks before division."
        ],
        "confirmation": {
            "groups": len(rows), "missing": missing, "mixed": len(mixed),
            "constant_reward": len(constant), "all_zero_rewards": sum(r["correct"] == 0 for r in rows),
            "responses": 8 * len(rows), "correct": sum(r["correct"] for r in rows),
            "positions": sum(r["count"] for r in rows),
            "winner_outside_head_count_across_two_replicas": sum(r["winner_outside_both_replicas_total"] for r in rows),
            "mean_head_mass": sum(r["head_mass"] for r in rows) / sum(r["count"] for r in rows),
            "seconds_mixed": statistics.fmean(r["seconds"] for r in mixed),
            "seconds_constant": statistics.fmean(r["seconds"] for r in constant)
        },
        "seed_order": list(SEEDS),
        "metrics_equal_seed": metrics,
        "gain_definition": "1 - mean(candidate MSE) / mean(reference MSE). Equal groups within seed, then equal seeds.",
        "descriptive_sensitivity": {f"{candidate}_vs_{base}": compare(rows, candidate, base)
                                    for candidate in ("Ptail", "TOP32") for base in ("MC", "MC32", "J")},
        "limitations": [
            "The frozen primary is G vs MC. Formal intervals and deletions require complete confirmation.",
            "Time censoring may depend on rewards and length. No values were imputed for the three missing groups.",
            "MC uses 4 bytes per token. Ptail uses 12 and TOP32 uses 384. J shares the 12-byte packet and uses public clocks.",
            "Same-budget packed multi-ID MC at 12 and 384 bytes, independent query counts and runtime remain open.",
            "This checks archived fields. Full logits, hidden competitors, Jacobians and BF16 rounding require device replay.",
            "Split checks cannot rule out undocumented prior access, prior design choices or pretraining contamination."
        ]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    results = json.dumps(audit(), indent=2, allow_nan=False)
    if args.save:
        with Path(__file__).with_suffix(".json").open("x", encoding="utf-8", newline="\n") as output:
            output.write(results + "\n")
    print(results)
