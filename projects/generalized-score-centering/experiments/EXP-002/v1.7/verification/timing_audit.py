"""Cross-check D22-C elapsed times against sealed receipts and UTC worker logs."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta
import hashlib
import io
import json
import math
from pathlib import Path
import statistics

from independent_r34 import (
    ARMS, BUNDLE_SHA, COMMIT, SEEDS, TIMED, digest, log_events, number,
    read_archive, require, same, sha, verify_logs,
)


STAGES = ("rollout_s", "draw6_s", "conditional_s", "MC6_encode_s", "C23_encode_s")
UTC_TOLERANCE_S = 0.005


def utc(value):
    parsed = datetime.fromisoformat(value)
    require(parsed.utcoffset() == timedelta(0), f"Expected explicit UTC timestamp: {value}")
    return parsed


def elapsed(left, right):
    return (utc(right["time"]) - utc(left["time"])).total_seconds()


def residual(observed, timed, context):
    remainder = observed - timed
    require(remainder >= -UTC_TOLERANCE_S, f"{context}: component timers exceed measured wall by {-remainder:.6f}s")
    return remainder


def trajectory_logs(files, record, seal_sha):
    seed, step = record["seed"], record["step"]
    prefix = f"{seed}/step-{step:02}"
    groups = [json.loads(files[f"{prefix}/group-{pos:03}/receipt.json"])
              for pos in range(8 * (step - 1), 8 * step)]
    reload_s = verify_logs(files, record, seal_sha, groups)
    logfile, events, sealed = log_events(files, seed, step, "update", "sealed", seal_sha)
    stamps = [utc(event["time"]) for event in events]
    require(stamps == sorted(stamps), f"{logfile}: nonmonotone UTC events")
    started, = [event for event in events if event["event"] == "start"]
    starts = [event for event in events if event["event"] == "arm"]
    ends = [event for event in events if event["event"] == "updated"]
    require([event["arm"] for event in starts] == [event["arm"] for event in ends] == list(ARMS),
            f"{logfile}: incorrect update order")
    wall_s = number(record["wall_s"], f"{logfile} wall", positive=True)
    evaluation_s = number(record.get("eval_s", 0.), f"{logfile} eval")
    shared = record["common"]
    common_timed = math.fsum(number(shared[stage], f"{logfile} {stage}", positive=True) for stage in STAGES)
    all_arm_timed = 0.
    arms = {}
    for index, (start, end) in enumerate(zip(starts, ends, strict=True)):
        arm = start["arm"]
        context = f"{logfile}/{arm}"
        require((start["seed"], start["step"]) == (seed, step) and elapsed(start, end) > 0,
                f"{context}: arm bounds")
        if index:
            require(elapsed(ends[index - 1], start) >= 0, f"{context}: overlapping arms")
        components = record["arms"][arm]["costs"]
        timed = {key: number(components.get(key, 0.), f"{context} {key}")
                 for key in (*TIMED, "checkpoint_s")}
        arm_s = math.fsum(timed.values())
        all_arm_timed += arm_s
        observed_s = elapsed(start, end)
        allocated_shared = shared["rollout_s"]
        if arm != "L0":
            allocated_shared += shared["draw6_s"] + shared[f"{arm}_encode_s"]
        if arm == "C23":
            allocated_shared += shared["conditional_s"]
        bounds = [e for e in events if e["event"] == "backward" and e["arm"] == arm]
        arm_result = dict(
            started_utc=start["time"], updated_utc=end["time"], arm_event_wall_s=observed_s,
            components=timed, recorded_arm_component_sum_s=arm_s,
            unallocated_arm_event_s=residual(observed_s, arm_s, context),
            attributed_s=allocated_shared + arm_s - timed["checkpoint_s"],
            attributed_with_checkpoint_s=allocated_shared + arm_s,
            serial_attributed_with_arm_event_s=allocated_shared + observed_s)
        if bounds:
            last_backward = bounds[-1]
            to_backward = elapsed(start, last_backward)
            from_backward = elapsed(last_backward, end)
            before = math.fsum(timed[k] for k in ("decode_s", "h2d_s", "forward_s", "backward_s"))
            after = math.fsum(timed[k] for k in ("d2h_s", "optimizer_s", "checkpoint_s"))
            arm_result.update(last_backward_utc=last_backward["time"],
                              to_last_backward_s=to_backward, from_last_backward_s=from_backward,
                              unallocated_pre_backward_s=residual(to_backward, before, context + " pre"),
                              unallocated_post_backward_s=residual(from_backward, after, context + " post"))
        arms[arm] = arm_result
    archive_wall_s = elapsed(started, sealed)
    require(0 <= elapsed(ends[-1], sealed) and evaluation_s >= 0, f"{logfile}: endpoint bounds")
    unallocated_logged_s = residual(archive_wall_s, wall_s + evaluation_s, f"{logfile} start to seal")
    closure = dict(logfile=logfile, seed=seed, step=step, start_utc=started["time"],
                   seal_utc=sealed["time"], logged_start_to_seal_s=archive_wall_s,
                   joint_training_wall_s=wall_s, init_timer_s=shared["init_s"],
                   evaluation_s=evaluation_s, completed_reload_s=reload_s,
                   unallocated_start_to_seal_s=unallocated_logged_s,
                   unallocated_training_wall_s=residual(wall_s, common_timed + all_arm_timed, logfile),
                   common=shared, arms=arms)
    return closure, events


def checked_snapshots(path):
    response = json.loads(path.read_bytes())
    data = response["data"]
    stdout = data["preview"]["stdout"]
    raw = stdout["text"]
    require(response["ok"] and data["state"] == "SUCCEEDED" and data["exit_code"] == 0
            and stdout["truncated"] is False and len(raw.encode()) == data["stdout_bytes"],
            f"{path.name}: incomplete probe output")
    payload = json.loads(raw)
    stamps = [utc(sample.get("utc", sample.get("time"))) for sample in payload["samples"]]
    require(utc(data["started_at"]) <= stamps[0] < stamps[-1] <= utc(data["finished_at"])
            and stamps == sorted(stamps), f"{path.name}: sample time bounds")
    return data, payload, stamps


def counters(text, sep=None):
    return {k: int(v) for k, v in (line.split(sep, 1) for line in text.splitlines())}


def cpu_evidence(cpu_path, trace_path, s1, s1_log, s3_log):
    cpu_meta, cpu, cpu_stamps = checked_snapshots(cpu_path)
    trace_meta, trace, trace_stamps = checked_snapshots(trace_path)
    require(all(cpu_meta[k] == trace_meta[k] for k in ("instance", "host", "boot")),
            "CPU probes came from different instances")
    process_ids = {sample["pid"] for sample in cpu["samples"] + trace["samples"]}
    require(len(process_ids) == 1, "Probe samples did not use the same training process")
    recovery = Path(__file__).resolve().parents[2] / "v0.6/code/recovery_gate.py"
    recovery_bytes = recovery.read_bytes().replace(b"\r\n", b"\n")
    same(sha(recovery_bytes), trace["sha"], "Runtime recovery source pin")
    require(trace["code"].encode() in recovery_bytes and len(trace["code"]) > 5000,
            "Runtime source excerpt does not match the frozen optimizer")
    copied_s1 = [json.loads(row) for row in trace[str(SEEDS[0])]]
    copied_s3 = [json.loads(row) for row in trace[str(SEEDS[2])]]
    require(bool(copied_s1) and all(row in s1_log for row in copied_s1),
            "S1 probe log excerpt mismatch")
    if s3_log:
        require(all(row in s3_log for row in copied_s3), "S3 probe excerpt differs from final archived log")
    copied_tail = [json.loads(row) for row in cpu["log_tail"]]
    require(copied_tail == copied_s3[-len(copied_tail):] and copied_tail[-1]["arm"] == "MC6"
            and copied_tail[-1]["event"] == "backward", "The two S3 probes bind to different training phases")
    s3_backward_utc = utc(copied_tail[-1]["time"])
    require(utc(s1["arms"]["MC6"]["updated_utc"]) < s3_backward_utc < trace_stamps[0]
            and trace_stamps[-1] < cpu_stamps[0], "CPU probe overlap or chronology error")
    if s3_log:
        s3_update = next(row for row in s3_log if row["event"] == "updated" and row["arm"] == "MC6")
        require(cpu_stamps[-1] < utc(s3_update["time"]), "CPU samples exceed S3 MC6 optimizer window")
    first, last = cpu["samples"][0], cpu["samples"][-1]
    sample_s = (cpu_stamps[-1] - cpu_stamps[0]).total_seconds()
    raw_s = last["raw"] - first["raw"]
    wall_s = last["wall"] - first["wall"]
    require(abs(wall_s - sample_s) < UTC_TOLERANCE_S and abs(raw_s - wall_s) < UTC_TOLERANCE_S,
            "Wall and raw monotonic clocks disagree over the S3 sampling interval")
    cgroup_before, cgroup_after = (counters(sample["cpu"]) for sample in (first, last))
    vm_keys = ("allocstall_movable", "pgscan_direct", "compact_stall", "compact_fail",
               "compact_success", "compact_migrate_scanned", "thp_fault_alloc", "thp_fault_fallback")
    trace_begin, trace_end = trace["samples"][0], trace["samples"][-1]
    return dict(
        device_host=cpu_meta["host"], training_pid=next(iter(process_ids)), sampled_seed=SEEDS[2],
        sampled_step=4, sampled_arm="MC6", trace_matches_archived_s1=True,
        trace_matches_archived_s3=bool(s3_log), runtime_recovery_sha256=trace["sha"],
        s1_direct_cpu_sample=False, s3_last_backward_utc=s3_backward_utc.isoformat(),
        cpu_sample_start_utc=first["utc"], cpu_sample_end_utc=last["utc"], sample_s=sample_s,
        monotonic_raw_s=raw_s, realtime_epoch_s=wall_s, realtime_minus_raw_s=wall_s - raw_s,
        kernel_cpu_s=(last["system"] - first["system"]) / cpu["hz"],
        user_cpu_s=(last["user"] - first["user"]) / cpu["hz"],
        total_cpu_s_in_trace=(trace_end["cpu"] - trace_begin["cpu"]) / cpu["hz"],
        minor_faults=last["minor"] - first["minor"], major_faults=last["major"] - first["major"],
        rss_kb_delta=int(last["status"]["VmRSS"].split()[0]) - int(first["status"]["VmRSS"].split()[0]),
        host_wide_vm_delta={key: last["vm"][key] - first["vm"][key] for key in vm_keys},
        cgroup_cpu_throttling_delta={key: cgroup_after[key] - cgroup_before[key]
                                    for key in ("nr_throttled", "throttled_time")},
        training_process_io_delta={key: value - counters(first["io"], ":")[key]
                                   for key, value in counters(last["io"], ":").items()},
        thp=cpu["thp"], cpu_receipt_sha256=sha(cpu_path.read_bytes()),
        trace_receipt_sha256=sha(trace_path.read_bytes()))


def cost_sensitivity(rows):
    pairs = []
    for row in rows:
        plain, conditional = (row["arms"][arm] for arm in ARMS[1:])
        pairs.append(dict(seed=row["seed"], step=row["step"],
                          attributed_s=conditional["attributed_s"] - plain["attributed_s"],
                          arm_event_s=conditional["arm_event_wall_s"] - plain["arm_event_wall_s"],
                          optimizer_s=conditional["components"]["optimizer_s"] - plain["components"]["optimizer_s"]))
    total = math.fsum(row["attributed_s"] for row in pairs)
    complement = [math.fsum(other["attributed_s"] for other in pairs if other is not row) for row in pairs]
    return dict(total_attributed_s=total, total_arm_event_s=math.fsum(r["arm_event_s"] for r in pairs),
                paired_median_attributed_s=statistics.median(r["attributed_s"] for r in pairs),
                attributed_sum_excluding_optimizer_components_s=math.fsum(
                    r["attributed_s"] - r["optimizer_s"] for r in pairs),
                pairs=pairs, leave_one_out=[dict(seed=r["seed"], step=r["step"], attributed_s=delta)
                                           for r, delta in zip(pairs, complement, strict=True)])


def verify_terminal_timings(files, rows):
    terminal = json.loads(files["complete.json"])
    require((terminal["status"], terminal["steps"], terminal["arms"], terminal["metrics_sha256"])
            == ("COMPLETE", 12, 36, sha(files["metrics.csv"])), "Invalid terminal metrics")
    expected = {(row["seed"], row["step"], arm): (row, row["arms"][arm])
                for row in rows for arm in ARMS}
    for row in csv.DictReader(io.StringIO(files["metrics.csv"].decode())):
        key = (int(row["seed"]), int(row["step"]), row["arm"])
        context = f"metrics.csv {key}"
        require(key in expected, context + ": unexpected row")
        joint, arm = expected.pop(key)
        for field, value in {
            "attributed_s": arm["attributed_s"], "with_checkpoint_s": arm["attributed_with_checkpoint_s"],
            "step_wall_s": joint["joint_training_wall_s"], "eval_s": joint["evaluation_s"],
            **{stage: joint["common"][stage] for stage in STAGES}, **arm["components"],
        }.items():
            same(float(value), float(row[field] or 0.), f"{context} {field}")
    require(not expected, "Terminal metrics are missing timing rows")


def audit(path, *, prefix=False, cpu_path=None, trace_path=None):
    files = read_archive(path)
    identity = json.loads(files["identity.json"])
    require((identity["bundle"], identity["commit"], identity["seeds"], identity["arms"])
            == (BUNDLE_SHA, COMMIT, list(SEEDS), list(ARMS)), "Execution identity mismatch")
    rows, raw_events = [], {}
    for seed in SEEDS:
        parent = None
        for step in range(1, 5):
            src = f"{seed}/step-{step:02}"
            if f"{src}/seal.json" not in files:
                require(prefix and step > 1
                        and not any(f"{seed}/step-{later:02}/seal.json" in files for later in range(step + 1, 5)),
                        f"{seed}: missing or discontinuous step {step}")
                break
            seal = json.loads(files[f"{src}/seal.json"])
            require((seal["seed"], seal["step"], seal["parent"], seal["experiment"])
                    == (seed, step, parent, digest(identity)), f"{src}: seal identity or lineage mismatch")
            rec = files[f"{src}/step.json"]
            same(seal["files"]["step.json"], sha(rec), f"{src}: metrics receipt hash")
            for pos in range(8 * (step - 1), 8 * step):
                name = f"group-{pos:03}/receipt.json"
                same(seal["files"][name], sha(files[f"{src}/{name}"]), f"{src}: group receipt hash")
            parent = digest(seal)
            marker = json.loads(files[f"{seed}/reload-{step:02}.json"])
            same(dict(seed=seed, step=step, seal=parent, arms=ARMS, verified=True), marker,
                 f"{src}: reload record")
            record = json.loads(rec)
            require((record["seed"], record["step"], record["engineering"]) == (seed, step, False),
                    f"{src}: mismatched sealed record")
            verified, raw_events[seed, step] = trajectory_logs(files, record, parent)
            rows.append(verified)
    complete = len(rows) == 12 and {"complete.json", "metrics.csv"}.issubset(files)
    require(prefix or complete, "A formal audit requires the full archive")
    if complete:
        verify_terminal_timings(files, rows)
    evidence = None
    if cpu_path and trace_path:
        s1, = [row for row in rows if (row["seed"], row["step"]) == (SEEDS[0], 4)]
        evidence = cpu_evidence(cpu_path, trace_path, s1, raw_events[SEEDS[0], 4], raw_events.get((SEEDS[2], 4)))
    with path.open("rb") as source:
        archive_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    return dict(status="COMPLETE" if complete else "PARTIAL", verified_steps=len(rows),
                archive_sha256=archive_sha256, timings=rows, cpu_and_runtime_evidence=evidence,
                c23_minus_mc6_seconds=cost_sensitivity(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--prefix", action="store_true")
    parser.add_argument("--cpu", type=Path, help="Optional S3 CPU snapshot evidence")
    parser.add_argument("--optrace", type=Path, help="Optional process, code and log evidence")
    args = parser.parse_args()
    if bool(args.cpu) != bool(args.optrace):
        parser.error("Supply --cpu and --optrace together")
    result = audit(args.archive, prefix=args.prefix, cpu_path=args.cpu, trace_path=args.optrace)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
