"""Describe the frozen v1.2 run using only a CPU replay directory.

Run after replay_run.py --keep NEW_DIRECTORY. The result is supplementary
accounting and an identity for the observed directions. There is no refitting.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
from statistics import fmean, median
import tarfile
from tempfile import TemporaryDirectory

import check_receipts
import numerical_sensitivity
from replay_run import FILES, RUN, entries, file_sha, require, worker12


def row_detail(root, row):
    timing = row["timing"]
    mixed = len(set(row["rewards"])) > 1
    expected = set(row["labels"]) if mixed else set()
    require([d["pair"] for d in timing] == list(range(4)), "Microbatch order changed")
    require(all(set(d["vjp_s"]) == expected for d in timing), "Incomplete VJP timing")
    blocks = check_receipts.read(root / row["payload_path"] / "auxiliary.json")["blocks"]
    pieces = check_receipts.read(root / row["payload_path"] / "cost.json")
    trace = check_receipts.envelope(root / row["trace_path"])
    tokens, gram, labels = row["valid_tokens"], row["gram"], row["labels"]
    require(sum(d["rows"] for d in blocks) == 2*tokens and len(pieces) == len(blocks),
            "Unexpected replica count")
    terms = Counter()
    for stream in (0, 1):
        mc = labels.index(f"MC.{stream}")
        g = labels.index(f"G.{stream}")
        terms["mc"] += gram[mc][mc]/2
        terms["g"] += gram[g][g]/2
        terms["control"] += (gram[mc][mc]+gram[g][g]-2*gram[mc][g])/2
        terms["cancellation"] += gram[mc][mc]-gram[mc][g]
    wins = {}
    for method, ref in check_receipts.CONTRASTS.items():
        def mse(name):
            base = "MC" if name == "P" else name
            indices = [labels.index(f"{base}.{i}") for i in ([0] if base == "TOP32" else [0, 1])]
            return fmean(gram[i][i] for i in indices)
        wins[f"{method}_vs_{ref}"] = int(mse(method) < mse(ref))
    timings = Counter()
    for block in pieces:
        timings.update(block["seconds"])
    vjp_s = Counter()
    for d in timing:
        vjp_s.update(d["vjp_s"])
    reason = Counter(o["reason"] for o in trace["outcomes"])
    return dict(seed=row["seed"], mixed=mixed, tokens=tokens, terms=terms, wins=wins,
                seconds=row["elapsed_s"], gram=row["gram_s"], sample=row["sample_s"],
                forward_sum=math.fsum(d["forward_s"] for d in timing),
                hbm=max(row["hbm_peak_bytes"]), rss=row["max_rss_kib"], vjp_s=vjp_s,
                vjps=len(expected), shared_cpu_timings=timings, reasons=reason,
                truncated=sum(o["truncated"] for o in trace["outcomes"]),
                agreement=sum(d["matches"] for d in blocks),
                ties=sum(sum(d["ties"].values()) for d in blocks),
                p_sum=math.fsum(d["p_max_sum"] for d in timing),
                tv_sum=math.fsum(d["tv_sum"] for d in timing),
                q_sum=math.fsum(d["q_head_sum"] for d in timing),
                fallbacks={k: sum(d["diagnostics"][k]["fallback"] for d in blocks)
                           for k in ("C24", "C32", "J")},
                extras={k: sum(d["extras"][k] for d in blocks) for k in ("MC24", "MC32")})


def by_phase(rows, public, gain):
    durations = {}
    for label, active in (("constant", False), ("mixed", True)):
        subset = [r["seconds"] for r in rows if r["mixed"] == active]
        if subset:
            durations[label] = dict(groups=len(subset), mean_s=fmean(subset), median_s=median(subset),
                                    min_s=min(subset), max_s=max(subset))
    seeds = [[r for r in rows if r["seed"] == seed] for seed in worker12.SEEDS]
    means = {k: fmean(fmean(r["terms"][k] for r in group) for group in seeds)
             for k in ("mc", "g", "control", "cancellation")}
    risk = means["mc"]
    require(math.isclose(risk, public["methods"]["MC"]["mse"], rel_tol=1e-11),
            "MC mean changed")
    require(math.isclose((means["cancellation"]-means["control"])/risk, gain, abs_tol=1e-12),
            "G decomposition mismatch")
    tokens = sum(r["tokens"] for r in rows)
    output = dict(
        groups=len(rows), mixed=sum(r["mixed"] for r in rows), tokens=tokens,
        active_tokens=sum(r["tokens"] for r in rows if r["mixed"]),
        truncated=sum(r["truncated"] for r in rows), ties=sum(r["ties"] for r in rows),
        mean_p_max=math.fsum(r["p_sum"] for r in rows)/tokens,
        mean_q_head32=math.fsum(r["q_sum"] for r in rows)/tokens,
        mean_tv=math.fsum(r["tv_sum"] for r in rows)/tokens,
        matching_winners=sum(r["agreement"] for r in rows),
        gradient_directions=sum(r["vjps"] for r in rows), elapsed_by_group=durations,
        peak_torch_allocated_bytes_per_device=max(r["hbm"] for r in rows),
        peak_rss_kib_per_worker=max(r["rss"] for r in rows),
        group_sums_s={k: math.fsum(r[k] for r in rows) for k in ("seconds", "sample", "gram", "forward_sum")},
        g_energy=dict(**means, control_fraction=means["control"]/risk,
                      cancellation_fraction=means["cancellation"]/risk))
    for key in ("wins", "reasons", "vjp_s", "shared_cpu_timings", "extras", "fallbacks"):
        total = Counter()
        for r in rows:
            total.update(r[key])
        output[key] = dict(total)
    require(tokens == public["tokens"] and output["mixed"] == public["mixed"] and
            sum(output["reasons"].values()) == public["responses"] and
            output["reasons"].get("correct", 0) == public["correct"] and
            math.isclose(output["mean_tv"], public["mean_token_tv"], abs_tol=1e-12) and
            math.isclose(output["mean_q_head32"], public["mean_token_q_top32"], abs_tol=1e-12),
            "Phase metadata mismatch")
    return output


def device_activity(attempt, freeze):
    """Summarize the two-line sections of npu-smi, preserving the raw samples."""
    header = re.compile(r"^\|\s*(\d+)\s+910B2\s*\|\s*(\S+)\s*\|")
    detail = re.compile(r"^\|\s*\d+\s*\|\s*[\dA-Fa-f:.]+\s*\|\s*(\d+)\s+"
                        r"\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)\s*\|")
    observations = {device: [] for device in freeze["devices"]}
    failed = 0
    records = (attempt / "devices.jsonl").read_bytes().splitlines()
    for raw in records:
        sample = json.loads(raw)
        if sample["code"]:
            failed += 1
            continue
        lines = sample["devices"].splitlines()
        seen = set()
        for line, next_line in zip(lines, lines[1:]):
            card = header.match(line)
            if not card:
                continue
            device, health = card.groups()
            measurement = detail.match(next_line)
            if device not in observations or not measurement:
                continue
            require(device not in seen, "Duplicate device in one sample")
            seen.add(device)
            ai, used, capacity = map(int, measurement.groups())
            require(0 <= ai <= 100 and 0 <= used <= capacity, "Device telemetry out of range")
            observations[device].append((ai, used, health))
    return dict(
        controller_samples=len(records), smi_errors=failed,
        scope="Unweighted snapshots from attempt start through the stated cut, including startup and barriers",
        per_device={device: dict(parsed=len(items), positive_core_samples=sum(i[0]>0 for i in items),
                                 mean_ai_core_pct=fmean(i[0] for i in items) if items else None,
                                 peak_hbm_mb=max((i[1] for i in items), default=None),
                                 health=dict(Counter(i[2] for i in items)))
                    for device, items in observations.items()})


def read_telemetry(path, freeze):
    """Read a time-bounded controller snapshot. Never merge it with terminal worker logs."""
    with tarfile.open(path) as archive, TemporaryDirectory() as temp:
        members = entries(archive)
        header = json.load(archive.extractfile(members.pop("snapshot.json")))
        require(members.keys() == header["sha256"].keys(), "Telemetry inventory mismatch")
        for name, member in members.items():
            raw = archive.extractfile(member).read()
            require(check_receipts.sha(raw) == header["sha256"][name], "Changed controller snapshot")
            if name == "devices.jsonl":
                (Path(temp)/name).write_bytes(raw)
        hardware = json.load(archive.extractfile(members["hardware.json"]))
        cmd = json.load(archive.extractfile(members["command.json"]))
        require(hardware["devices"] == freeze["devices"] and
                cmd["argv"][2] == freeze["release_sha256"] and
                cmd["argv"][-1] == freeze["review_sha256"], "Snapshot execution differs")
        return dict(archive=path.name, at=header["at"], id=header["controller"],
                    progress=header["progress"], start=cmd["utc_start"], os=hardware["os"],
                    workers=header["workers"], devices=device_activity(Path(temp), freeze))


def build(work, run):
    root = work / "RUN-001"
    summary = check_receipts.read(run / "summary.json")
    audit = check_receipts.read(work / "audit.json")
    numerical = numerical_sensitivity.review(run, run_root=root, smoke_root=work / "smoke-r1")
    require(audit["execution"] == numerical["execution"] and
            audit["rows_sha256"] == numerical["rows_sha256"] and
            summary["groups"] == audit["groups"] == numerical["groups"], "Mixed audit cuts")
    rows = [row for seed in worker12.SEEDS for row in worker12.collect(root, seed)]
    require(check_receipts.digest([worker12.digest(r) for r in rows]) == audit["rows_sha256"],
            "Inconsistent row order or archive")
    desc = {phase: by_phase([row_detail(root, r) for r in rows if r["phase"] == phase],
                            audit["phases"][phase], summary["comparisons"][phase]["G_vs_MC"]["gain"])
            for phase in ("cal", "confirm")}
    index = check_receipts.read(run / "evidence/index.json")
    last = index["bundles"][-1]
    freeze = check_receipts.read(run / "execution_freeze.json")
    attempts = []
    for attempt in sorted((root / "attempts").glob("*")):
        cmd = check_receipts.read(attempt / "command.json")
        status = attempt / "success.json"
        hardware = check_receipts.read(attempt / "hardware.json")
        require(hardware["devices"] == freeze["devices"], "Different devices in execution freeze")
        slots = [check_receipts.read(path) for path in sorted(attempt.glob("slot_*.json"))]
        for slot in slots:
            require(freeze["snapshots"][str(slot["seed"])] == slot["snapshot_sha256"] and
                    freeze["pairs"][freeze["seeds"].index(slot["seed"])] == slot["pair"],
                    "Device mapping differs from the frozen schedule")
        attempts.append(dict(id=attempt.name, start=cmd["utc_start"], argv=cmd["argv"],
                             os=hardware["os"], slots=slots, devices=device_activity(attempt, freeze),
                             success=check_receipts.read(status) if status.exists() else None))
    command = ["bash", "/root/work/hajimi2026/exp002-v12-1216/r1/launch.sh", "run",
               freeze["release_sha256"], "--engineering", "smoke-r1", "--review", freeze["review_sha256"]]
    if attempts:
        require(all(attempt["argv"][1:] == command[2:] for attempt in attempts), "Launcher argv mismatch")
    if summary["status"] == "COMPLETE":
        require(last["final"] and any(attempt["success"] for attempt in attempts),
                "Missing terminal evidence")
    manifest = dict(
        run="EXP-002/v1.2/RUN-001", status=summary["status"], cut_utc=last["at"],
        terminal_bundle=last["final"], closed_rows=last["counts"], responses=audit["responses"],
        tokens=audit["tokens"], attempts=attempts, command=command,
        hx_jobs=dict(restore="j-19c2e8f89d0e4fc5b83c9ac27a75", smoke="j-f54777e7cf9d25e4a2d42f5a40e1",
                     controller="j-a75a13dfbee12a197a26eed51324"),
        platform="single host, six Ascend 910B2, three independent learner pairs",
        controller_start_utc="2026-12-16T15:16:08.994+00:00",
        execution_sha256=audit["execution"], ordered_rows_sha256=audit["rows_sha256"],
        calibration_sha256=check_receipts.CALIBRATION, implementation_commit=freeze["commit"],
        protocol_commit="d6de15584924a181fb001d13275bf0e1dd4ac1de",
        review_commit="e4c944c1ed711db4f89abe7d2e71d741cb490a7b",
        code_package_sha256=index["release_sha256"], environment=freeze,
        optimizations=["linked_sampling", "graph sampling", "four width-2 microbatches",
                       "veRL activation offload", "seven projection backward",
                       "ordered KV Triton", "eight adjoint segments", "FP32 accumulation",
                       "tiled full-parameter FP64 Gram"],
        times="Group times include two parallel lanes. Per-direction and CPU block times overlap.",
        costs="One replica per position. L0 is a dense FP32 row equivalent. Other bytes are encoded.",
        primary=summary["primary"], bootstrap=summary["bootstrap"], equal_wall_clock=summary["equal_wall_clock"],
        scope=audit["scope"], tokenizer_verified=audit["tokenizer_verified"])
    manifest["device_snapshots"] = sorted(
        (read_telemetry(path, freeze) for path in (run/"logs").glob("telemetry_*.tar.gz")),
        key=lambda item: item["at"])
    if last["final"]:
        controller = check_receipts.read(run/"logs/controller.json")
        require(controller["job_id"] == manifest["hx_jobs"]["controller"] and controller["finished_at"],
                "Incomplete controller receipt")
        for source, name in (("stdout", "execution.log"), ("stderr", "error.log")):
            require((run/"logs"/name).stat().st_size == controller[source+"_bytes"],
                    f"Partial {source} archive")
        failed = controller["exit_code"] != 0
        if not failed:
            require(summary["status"] == "COMPLETE" and numerical["sealed_seeds"] == 3,
                    "Successful job without all seed receipts")
        err = (run/"logs/error.log").read_text(encoding="utf-8", errors="replace")
        if failed:
            controller["termination"] = "time_limit" if "TimeoutError: Wall clock limit" in err else "inspect_log"
        else:
            controller["termination"] = "completed"
        manifest["controller"] = controller
    for name, data in (("receipt_audit.json", audit), ("numerical.json", numerical), ("diagnostics.json", desc)):
        (run / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
                                + "\n", encoding="utf-8", newline="\n")
    names = [*FILES, "execution_freeze.json", "evidence/index.json", "receipt_audit.json",
             "numerical.json", "diagnostics.json"]
    names.extend(p.relative_to(run).as_posix() for p in sorted((run / "logs").glob("*")) if p.is_file())
    manifest["sha256"] = {name: file_sha(run / name) for name in names}
    (run / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True,
                                                     allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(manifest["status"], last["counts"], audit["rows_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="Directory produced by replay_run.py --keep")
    parser.add_argument("--run", type=Path, default=RUN)
    options = parser.parse_args()
    build(options.work, options.run)
