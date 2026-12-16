"""Launch one independently recoverable pair per frozen seed. Linux Ascend only."""
import argparse
import ctypes
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import uuid

import input12
from job11 import CORPUS, STORE, sha, verify_inputs, stop_processes
from runtime11 import SEEDS, MODEL, check_time, digest, pair_for, publish, read
from worker11 import retrieve


RELEASE = Path(__file__).resolve().parents[1]
BASE = STORE / "ckpt/exp002-v12"
DEADLINE = 1797464487
VERSION = "EXP-002/v1.2"


def verify(release_sha):
    manifest = RELEASE / "release.json"
    if sha(manifest) != release_sha:
        raise ValueError("Release SHA mismatch")
    config = read(manifest)
    if config["protocol"] != VERSION or not re.fullmatch("[a-f0-9]{40}", config["commit"]):
        raise ValueError("Unidentified code revision")
    for name, value in config["files"].items():
        if sha(RELEASE / name) != value:
            raise ValueError(f"Source changed: {name}")
    modules = {str(path.relative_to(RELEASE)) for path in (RELEASE / "code").rglob("*.py")}
    if modules != {name for name in config["files"] if name.endswith(".py")}:
        raise ValueError("Unregistered module in release")
    if config["files"]["protocol_freeze.md"] != input12.PROTOCOL_SHA:
        raise ValueError("Protocol freeze changed")
    input12.input_manifest()
    return config


def snapshot(slot):
    return BASE/"inputs"/f"A32_{SEEDS[slot]}.pt"


def verify_snapshot(slot):
    pin = input12.input_manifest()["snapshots"][str(SEEDS[slot])]
    file = snapshot(slot)
    if file.is_symlink() or file.stat().st_size != pin["bytes"] or sha(file) != pin["sha256"]:
        raise ValueError(f"Snapshot changed for slot {slot}")
    return pin["sha256"]


def configuration(manifest, hardware, smoke):
    pin = read(RELEASE/"input_check.json")
    import triton
    versions = dict(numpy=importlib.metadata.version("numpy"), triton=str(triton.__version__))
    versions.update(hardware["packages"])
    return dict(protocol=VERSION, commit=manifest["commit"], release_sha256=sha(RELEASE/"release.json"),
                protocol_sha256=input12.PROTOCOL_SHA, inputs_sha256=input12.MANIFEST_FILE_SHA256,
                model=MODEL, model_files=pin["model_check"]["hashes"],
                data_files=pin["dataset_check"]["hashes"], snapshots={
                    seed: meta["sha256"] for seed, meta in input12.input_manifest()["snapshots"].items()},
                seeds=list(SEEDS), main_stream=["v1.0", "probe"], aux_stream="EXP-002/v1.2/independent_aux",
                main_settings=dict(temperature=1, vocabulary=151936, width=2, group=8, limit=1024,
                                   template="D", enable_thinking=False, updates=0),
                schedule=dict(cal=[416, 440], confirm=[448, 544], smoke="author_smoke"),
                metrics=dict(primary="G_vs_MC", minimum=0.05, draws=5000, bootstrap=20261216),
                precision=dict(learner="BF16", accumulator="FP32", gram="FP64", row_sum=2e-6,
                               mass=1.e-12, split=8, tile=128, direct_warning=.005),
                devices=hardware["devices"], python=hardware["python"], packages=versions,
                machine=hardware["machine"], pairs=[pair_for(i) for i in range(3)],
                deadline_utc=DEADLINE, smoke=smoke)


def smoke_evidence(folder, release_sha):
    from worker12 import collect
    record = read(folder/"execution_freeze.json")
    if not record["smoke"] or record["release_sha256"] != release_sha:
        raise ValueError("Engineering smoke was from a different release")
    rows = collect(folder, SEEDS[0], smoke=True)
    if len(rows) != 1 or not (folder/"seeds"/str(SEEDS[0])/"finished.json").is_file():
        raise ValueError("Engineering smoke incomplete")
    row = rows[0]
    checks = list((folder/"seeds"/str(SEEDS[0])/"smoke/replays").glob("*/verified.json"))
    if not any(retrieve(p) == dict(row_sha256=digest(row), execution=digest(record),
                                    trace_sha256=row["trace_sha256"], aux_sha256=row["aux_sha256"])
               for p in checks):
        raise ValueError("Boundary recovery receipt missing")
    if "linearity" not in row or len(row["diagnostic_gram"]) != 20:
        raise ValueError("Direct reference check missing")
    return dict(root=str(folder), row_sha256=digest(row), linearity=row["linearity"])


def child(args, root):
    parent = os.getppid()
    if (ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) or parent != os.getppid()
            or parent != int(os.environ["GSC_CONTROLLER"])):
        raise InterruptedError("Lost launcher")
    lock = int(os.environ["GSC_LOCK"])
    if not os.path.samestat(os.fstat(lock), (root/"run.lock").stat()):
        raise ValueError("Invalid launcher lock")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    identity = read(root/"execution_freeze.json")
    if (identity["smoke"] != (args.mode == "smoke") or identity["release_sha256"] != args.release
            or digest(identity) != os.environ["GSC_EXECUTION"]):
        raise ValueError("Unexpected execution freeze")
    from worker12 import run
    run(root, args.slot, snapshot(args.slot), smoke=identity["smoke"])


def launch(args, root, lock, manifest):
    hardware = verify_inputs(RELEASE)
    smoke = args.mode == "smoke"
    ident = configuration(manifest, hardware, smoke)
    attempt = root/"attempts"/uuid.uuid4().hex
    attempt.mkdir(parents=True, exist_ok=False)
    publish(attempt/"hardware.json", hardware)
    publish(attempt/"command.json", dict(argv=sys.argv, utc_start=time.time()))
    if not smoke:
        if not args.review or not args.engineering:
            raise ValueError("Missing independent review or smoke evidence")
        audit = RELEASE / "implementation_audit.md"
        if sha(audit) != args.review or "IMPLEMENTATION_PASS" not in audit.read_text():
            raise ValueError("Implementation review mismatch")
        ident.update(review_sha256=args.review, smoke_evidence=smoke_evidence(BASE/args.engineering, args.release))
    publish(root/"execution_freeze.json", ident)
    slots = (0,) if smoke else (0, 1, 2)
    jobs = {}
    next_log = 0.
    print("ATTEMPT", str(attempt), digest(ident), flush=True)
    try:
        while True:
            check_time()
            for slot in slots:
                if slot in jobs or not snapshot(slot).is_file():
                    continue
                checkpoint = verify_snapshot(slot)
                check_time()
                pair = pair_for(slot)
                env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=pair, EXP002_PAIR=pair,
                           GSC_CONTROLLER=str(os.getpid()), GSC_LOCK=str(lock.fileno()),
                           GSC_EXECUTION=digest(ident))
                command = [sys.executable, "-Bu", str(Path(__file__).resolve()),
                           *sys.argv[1:], "--slot", str(slot)]
                publish(attempt/f"slot_{slot}.json", dict(pair=pair, seed=SEEDS[slot],
                        snapshot_sha256=checkpoint, command=command, time=time.time()))
                with (attempt/f"slot_{slot}.log").open("xb") as log:
                    jobs[slot] = subprocess.Popen(command, env=env, cwd=CORPUS, stdout=log, stderr=log,
                                                  pass_fds=(lock.fileno(),))
                print("START", slot, pair, jobs[slot].pid, flush=True)
            exit_codes = {i: p.poll() for i, p in jobs.items()}
            if any(v not in (0, None) for v in exit_codes.values()):
                raise RuntimeError(f"Worker failure {exit_codes}")
            if len(jobs) == len(slots) and all(code == 0 for code in exit_codes.values()):
                break
            if time.monotonic() >= next_log:
                smi = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=25)
                counts = [len(list((root/"seeds"/str(s)).glob("*/row_*.json"))) for s in SEEDS]
                with (attempt/"devices.jsonl").open("a") as file:
                    print(json.dumps(dict(at=time.time(), devices=smi.stdout, code=smi.returncode,
                                          progress=counts, workers=exit_codes)), file=file)
                print("PROGRESS", counts, exit_codes, round(DEADLINE-time.time()), flush=True)
                next_log = time.monotonic()+60
            time.sleep(3)
        if smoke:
            print("SMOKE_EVIDENCE", smoke_evidence(root, args.release), flush=True)
        else:
            from worker12 import collect
            import stats12
            rows = [row for seed in SEEDS for row in collect(root, seed)]
            if len(rows) != 120:
                raise ValueError("Expected all frozen groups")
            stats12.summarize(rows, attempt/"analysis")
        publish(attempt/"success.json", dict(time=time.time(), workers=exit_codes))
    finally:
        stop_processes(list(jobs.values()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("check", "smoke", "run"))
    parser.add_argument("release")
    parser.add_argument("--name", default="RUN-001")
    parser.add_argument("--review")
    parser.add_argument("--engineering")
    parser.add_argument("--slot", type=int, choices=range(3))
    args = parser.parse_args()
    manifest = verify(args.release)
    if args.mode == "check":
        print(json.dumps(verify_inputs(RELEASE)), flush=True)
        return
    if args.mode == "smoke":
        if not re.fullmatch("smoke-[a-z0-9-]+", args.name):
            raise ValueError("Use a separate engineering root")
    elif args.name != "RUN-001" or not re.fullmatch("smoke-[a-z0-9-]+", args.engineering or ""):
        raise ValueError("Unexpected scientific run directory")
    os.environ["GSC_DEADLINE"] = str(DEADLINE)
    check_time()
    root = BASE / args.name
    if args.slot is not None:
        child(args, root)
        return
    root.mkdir(parents=True, exist_ok=True)
    with (root/"run.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch(args, root, lock, manifest)


if __name__ == "__main__":
    main()
