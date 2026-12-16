"""Read-only verification of the expanded v1.1 RUN-002. Python 3.11+.

In the frozen job image pass --release with the deployment root. This mode
re-grades all traces from the pinned inputs and recomputes all 5,000 draws.
In the Windows checkout use --archive for receipt and file verification.
Supply --hashes to reuse SHA-256 values independently measured during transfer.
Without it the verifier streams every committed weight file once.
The JSON report goes to stdout. Return codes 0, 1, 2, 3 mean verified,
failed integrity, incomplete evidence, and unavailable prerequisite.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
import tarfile


FREEZE = "b7395a8e97f25c5ca035afda4b90d3224e11629142c2f70792f5b0228227fab5"
FILES = {
    "metrics.csv", "report.md", "logs/bootstrap.json", "logs/statistics.json",
    "logs/calibration.json", "logs/influence.json", "logs/self_eval.csv", "logs/updates.csv",
    "figures/primary.svg", "figures/calibration.svg", "figures/cost.svg", "figures/strata.svg",
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def freeze(root, release):
    release = release.resolve()
    config = read(root / "execution_freeze.json")
    raw = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    check(hashlib.sha256(raw.encode()).hexdigest() == FREEZE, "Execution freeze changed")
    check(read(root / "verified.json") == {"execution": FREEZE}, "Qualification seal changed")
    allocation = dict(started=config["window_start"], end=config["end"])
    check(read(root / "allocation.json") == allocation, "Allocation clock changed")

    code_paths = [release / "code"]
    if (release / "release.json").is_file():
        source = (release / "release.json").read_bytes()
    else:
        bundle = release / "runs/RUN-002/release_6486504.tar.gz"
        with tarfile.open(bundle) as archive:
            source = archive.extractfile("release.json").read()
        code_paths.extend([release.parent / "v0.6/code", release.parent / "v0.6/engineering"])
    check(hashlib.sha256(source).hexdigest() == config["release_sha256"], "Release digest changed")
    for name, expected in json.loads(source)["files"].items():
        path = release / name
        if name.startswith("code/"):
            path = next((p / path.name for p in code_paths if (p / path.name).is_file()), path)
        blob = path.read_bytes().replace(b"\r\n", b"\n")
        check(hashlib.sha256(blob).hexdigest() == expected, f"Frozen source changed: {name}")
    sys.path[:0] = [str(path) for path in code_paths]
    return config


def weight_hashes(path):
    """Read RUN-002-relative entries, optionally prefixed by an archive root."""
    contents = path.read_text(encoding="utf-8-sig")
    if contents.lstrip().startswith(("{", "[")):
        rows = json.loads(contents)
        if isinstance(rows, dict):
            rows = rows.get("files", rows)
        if isinstance(rows, dict):
            rows = [dict(path=key, sha256=value) for key, value in rows.items()]
    else:
        rows = []
        for line in contents.splitlines():
            checksum, name = line.split(maxsplit=1)
            rows.append(dict(path=name.removeprefix("*"), sha256=checksum))
    records = {}
    for row in rows:
        parts = PurePosixPath(row["path"].replace("\\", "/")).parts
        if "RUN-002" in parts:
            parts = parts[parts.index("RUN-002")+1:]
        if not parts or parts[0] != "seeds" or not parts[-1].endswith(".pt"):
            continue
        name = "/".join(parts)
        check(name not in records and ".." not in parts, f"Ambiguous hash entry {name}")
        check(re.fullmatch("[a-fA-F0-9]{64}", row["sha256"]), f"Missing SHA-256 for {name}")
        records[name] = row
    return records


def publication(root, config, report):
    folder = root / "result"
    manifest = read(folder / "run_manifest.json")
    marker = read(root / "complete.json")
    check(marker == {"sha256": sha(folder / "run_manifest.json")}, "Publication seal mismatch")
    check(manifest["status"] == "COMPLETE" and manifest["execution"] == config, "Wrong result")
    check(manifest["started"] == config["window_start"] < manifest["finished"] <= config["end"],
          "Result outside frozen allocation")
    check(set(manifest["files"]) == FILES, "Publication file set changed")
    for name, expected in manifest["files"].items():
        check(sha(folder / name) == expected, f"Result digest mismatch: {name}")
    check(re.fullmatch("[0-9a-f]{32}", manifest["attempt"]), "Invalid attempt")
    attempt = root / "attempts" / manifest["attempt"]
    check(not list(attempt.glob("*.error.json")) and not (attempt / "interruption.json").exists(),
          "Winning attempt recorded an error or interruption")
    hardware = read(attempt / "hardware.json")
    check(len(set(hardware["devices"])) == 6, "Expected six distinct devices")
    report.update(manifest_sha256=marker["sha256"], attempt=attempt.name,
                  started=manifest["started"], finished=manifest["finished"], worker_logs={})
    for slot, seed in enumerate(config["seeds"]):
        log = (attempt / f"train_{slot}.log").read_text(encoding="utf-8", errors="replace")
        end = log.rfind(f"EVAL {seed} B32 32")
        errors = [m.start() for m in re.finditer(r"(?<!\d)107004(?!\d)", log)]
        report["worker_logs"][seed] = dict(
            eval_b32_logged=end >= 0, code_107004=len(errors),
            all_107004_after_eval=bool(errors) and end >= 0 and min(errors) > end,
            destroy_rtmodel=log.lower().count("destroy rtmodel failed"),
            tracebacks=log.count("Traceback (most recent call last)"),
        )
    # job11.run_phase returns only after all three worker poll() values are zero.
    report["worker_exit_evidence"] = "inferred from job11.run_phase and sealed publication"
    return manifest


def training(root, seed, config, selection, hashes, args):
    import compare11
    import train11
    import worker11 as worker
    from runtime11 import digest

    case = root / "seeds" / str(seed)
    history = train11._history(case, config, seed, verify_files=hashes is None and not args.defer_weight_hashes)
    check(len(history) == 32, f"Expected 32 paired checkpoints for {seed}")
    check(read(case / "verified_08.json") == dict(arms=["A", "B"], index_sha256=digest(history[7])),
          f"Milestone restore receipt changed for {seed}")
    check(read(case / "training_identity.json") == dict(seed=seed, identity=config, engineering=False),
          f"Training identity mismatch for {seed}")
    if not args.archive:
        plan, tokenizer, valid = worker._inputs(seed, config)
    prompts, updates = [], []
    for entry in history:
        step, update = entry["step"], entry["update"]
        check(update["model"] == config["model"] and update["prompt_groups"] == 8 and update["responses"] == 64,
              f"Training metadata mismatch at {seed}/{step}")
        for arm, state in entry["arms"].items():
            if hashes is not None:
                name = train11._weights(case, entry, arm).relative_to(root).as_posix()
                check(name in hashes, f"Missing independent weight digest for {name}")
                record = hashes[name]
                check(record["sha256"].lower() == state["sha256"] and
                      record.get("size", state["bytes"]) == state["bytes"], f"Weight hash/size mismatch for {name}")
        for i in range(8):
            position = (step - 1) * 8 + i
            trace = read(case / "checkpoints" / entry["directory"] / f"group_{i}.json")
            check(trace["semantic_id"] == selection["train"][position], f"Wrong training group {seed}/{position}")
            compare11._check_trace(trace, seed, position, None)
            if not args.archive:
                row, prompt = plan["train"][position]
                worker._verify_trace(trace, row, prompt, seed, "train", tokenizer, valid, device="npu:0")
            prompts.append(trace["prompt"])
        updates.append(dict(update, save_s=entry["save_s"], save_end=entry["save_end"], finished=entry["finished"],
                            elapsed_s=update["compute_s"] + entry["save_s"]))
    check(read(case / "schedule.json") == dict(ids=selection["train"], prompts_sha256=digest(prompts)),
          f"Prompt or ID order changed for {seed}")
    check(worker.retrieve(case / "updates.json") == updates, f"Training summary changed for {seed}")
    worker._check_barrier(root, "training", FREEZE, seed, digest(history[-1]))
    return updates


def archived_diagnostics(root, seed, selection, updates):
    """Validate the transferred journals without opening a model or tokenizer."""
    import worker11 as worker
    from runtime11 import digest

    case = root / "seeds" / str(seed)
    check(worker.retrieve(case / "finished.json") == worker._finish(case, FREEZE, seed),
          f"Invalid seed completion seal for {seed}")
    policies = worker.retrieve(case / "policies.json")
    check(policies["seed"] == seed and policies["execution"] == FREEZE, "Policy run changed")
    for arm in ("A", "B"):
        check(policies[arm+"32"] == updates[-1]["arms"][arm]["state"]["bf16_sha256"], "Wrong policy")
    result = dict(seed=seed, updates=updates, batches=[], eval={}, calibration=worker.retrieve(case / "calibration.json"))
    selection["initial"] = selection["cal"][:4] + selection["hold"][:4]
    for split in ("cal", "hold", "initial"):
        rows = []
        base = case / "diagnostics" / split
        for index, sid in enumerate(selection[split]):
            row = worker.retrieve(base / f"row_{index:03d}.json")
            trace = worker.retrieve(base.parent / "traces" / f"{sid}.json")
            binding = row["binding"]
            check(binding["policies_sha256"] == digest(policies) and binding["label"] == split
                  and binding["index"] == index and binding["seed"] == seed and row["semantic_id"] == sid,
                  f"Diagnostic binding mismatch {seed}/{split}/{index}")
            worker._check_row(row, binding, trace)
            rows.append(row)
            if (index+1) % 8 == 0:
                receipt = worker.retrieve(base / f"batch_{index//8:02d}.json")
                check(receipt == worker._batch_receipt(seed, split, index-7, rows[-8:], receipt.get("basis")),
                      f"Batch mismatch {seed}/{split}/{index//8}")
                if split == "hold":
                    result["batches"].append(receipt["basis"])
        result[split] = rows
        if split == "cal":
            worker._check_barrier(root, "calibration", FREEZE, seed, result["calibration"])
        else:
            worker._check_barrier(root, split, FREEZE, seed, rows)
    for point in worker.POINTS:
        folder = case / "eval" / point
        traces = []
        for i, sid in enumerate(selection["eval"]):
            entry = worker.retrieve(folder / f"{i:02d}.json")
            binding = entry["binding"]
            check(binding["policies_sha256"] == digest(policies) and binding["label"] == point
                  and binding["index"] == i and binding["seed"] == seed and entry["trace"]["semantic_id"] == sid,
                  f"Evaluation binding mismatch {seed}/{point}/{i}")
            traces.append(entry["trace"])
        seal = dict(label=point, policy=digest(policies), traces=[digest(t) for t in traces])
        check(worker.retrieve(folder / "complete.json") == seal, f"Invalid self-evaluation seal for {seed}/{point}")
        result["eval"][point] = traces
    return result


def check_statistics(folder, data, config, manifest, archive):
    import stats11 as stats
    logs = folder / "logs"
    saved = read(logs / "statistics.json")
    check(saved["verdict"] == manifest["verdict"], "Manifest verdict differs from statistics")
    check(saved["deleted"] == read(logs / "influence.json") and len(saved["deleted"]) == 291,
          "Incomplete leave-one-out evidence")
    check(read(logs / "calibration.json") == {str(d["seed"]): d["calibration"] for d in data},
          "Calibration report differs from seed receipts")
    if archive:
        stats.validate_data(data)
        verdict = stats.decision(saved["metrics"], saved["seeds"], saved["deleted"], config["error_bounds"])
        check(saved["verdict"] == verdict, "Frozen decision rules disagree with reported verdict")
    else:
        recomputed = stats.analyze(data, error_bounds=config["error_bounds"])
        for name in saved:
            check(saved[name] == recomputed[name], f"Recomputed {name} differs")
        check(recomputed["bootstrap"] == read(logs / "bootstrap.json"), "Bootstrap replay differs")
        check(stats.report_markdown(data, recomputed) == (folder / "report.md").read_text(encoding="utf-8"),
              "Report replay differs")
    with (folder / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        actual = list(csv.DictReader(stream))
    expected = []
    for name, metric in saved["metrics"].items():
        for group, row in [("pooled", metric), *metric["seeds"].items()]:
            lower, upper = row["ci95"] or [None, None]
            lo, hi = row.get("ci975") or [None, None]
            expected.append(dict(metric=name, group=group, estimate=row["value"], seed_mean=row.get("seed_mean"),
                                 seed_sd=row.get("seed_sd"), bootstrap_sd=row["bootstrap_sd"], valid=row["valid"],
                                 ci95_low=lower, ci95_high=upper, ci975_low=lo, ci975_high=hi))
    check(actual == [{k: "" if v is None else str(v) for k, v in row.items()} for row in expected],
          "CSV disagrees with statistics")
    return dict(metrics=len(saved["metrics"]), bootstrap_draws=stats.DRAWS, deleted=len(saved["deleted"]),
                verdict=saved["verdict"], effects={name: saved["metrics"][name] for name in ("d", "g", "r", "gain_U")})


def verify(args, report):
    root = args.root.resolve()
    release = args.release.resolve()
    if (root / "stop.json").exists() or list((root / "seeds").glob("*/stopped.json")):
        stopped = read(root / "stop.json") if (root / "stop.json").exists() else {"status": "FAILED"}
        report.update(status=stopped["status"], stop=stopped)
        return 2 if stopped["status"] == "PARTIAL" else 1
    if not (root / "complete.json").is_file():
        report.update(status="PARTIAL", reason="Awaiting complete.json")
        return 2
    config = freeze(root, release)
    manifest = publication(root, config, report)
    import worker11 as worker
    from runtime11 import digest

    inputs = read(release / "input_check.json")
    if not args.archive:
        for section, field in (("model_check", "model"), ("dataset_check", "root")):
            record = inputs[section]
            for filename, expected in record["hashes"].items():
                check(sha(Path(record[field]) / filename) == expected, f"Input mismatch: {filename}")
    hashes = weight_hashes(args.hashes) if args.hashes else None
    if hashes is not None:
        report["hash_manifest_sha256"] = sha(args.hashes)
    pins = read(release / "split_summary.json")
    data = []
    report["seeds"] = {}
    for seed in config["seeds"]:
        case = root / "seeds" / str(seed)
        ids = worker.retrieve(case / "selection.json")
        plan = pins["tiers"]["large"]["seeds"][str(seed)]
        for split, pin in (("train", pins["training"][str(seed)]), ("cal", plan["calibration"]),
                           ("hold", plan["holdout"]), ("eval", pins["shared"]["eval_initial_A32_B32"])):
            check(len(ids[split]) == pin["count"] and digest(ids[split]) == pin["ids_sha256"],
                  f"Frozen split mismatch {seed}/{split}")
        updates = training(root, seed, config, ids, hashes, args)
        result = archived_diagnostics(root, seed, ids, updates) if args.archive else worker.collect(root, seed)
        data.append(result)
        report["seeds"][seed] = dict(
            paired_steps=len(updates), calibration=len(result["cal"]), holdout=len(result["hold"]),
            mixed_cal=result["calibration"]["mixed"], mixed_hold=sum(len(set(r["rewards"])) > 1 for r in result["hold"]),
            initial=len(result["initial"]), batches=len(result["batches"]),
            eval={name: len(rows) for name, rows in result["eval"].items()},
            nonzero={arm: sum(u["arms"][arm]["delta_l2"] > 0 for u in updates) for arm in ("A", "B")},
        )
    report.update(check_statistics(root / "result", data, config, manifest, args.archive))
    report["weight_files"] = 2 * sum(s["paired_steps"] for s in report["seeds"].values())
    if args.defer_weight_hashes:
        report.update(status="PARTIAL", reason="Weight sizes verified, independent hashes pending")
        return 2
    report.update(status="COMPLETE", weight_hashes="external" if args.hashes else "streamed")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Downloaded or mounted RUN-002 directory")
    parser.add_argument("--release", type=Path, help="Deployment or local v1.1 directory")
    parser.add_argument("--archive", action="store_true", help="Check archive receipts without model inputs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--hashes", type=Path, help="Independent SHA-256 inventory, JSON or sha256sum")
    mode.add_argument("--defer-weight-hashes", action="store_true", help="Return PARTIAL while hashing runs separately")
    args = parser.parse_args()
    if args.release is None:
        args.release = Path(__file__).resolve().parent.parent.parent.parent
    sys.dont_write_bytecode = True
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="6", TOKENIZERS_PARALLELISM="false",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    report = dict(run="EXP-002/v1.1/RUN-002", mode="archive" if args.archive else "frozen_replay",
                  verifier_sha256=sha(Path(__file__)), execution_sha256=FREEZE)
    try:
        code = verify(args, report)
    except FileNotFoundError as exc:
        report.update(status="PARTIAL", missing=str(exc))
        code = 2
    except (ImportError, PermissionError, MemoryError) as exc:
        report.update(status="BLOCKED", reason=str(exc))
        code = 3
    except Exception as exc:
        report.update(status="FAILED", reason=f"{type(exc).__name__}: {exc}")
        code = 1
    print(json.dumps(report, allow_nan=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
