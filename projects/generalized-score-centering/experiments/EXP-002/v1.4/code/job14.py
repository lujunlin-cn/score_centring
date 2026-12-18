"""EXP-002/v1.4. One host, three isolated pairs, one immutable run identity."""
import argparse
import ctypes
from datetime import datetime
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
import traceback
import uuid

import input14

RELEASE = input14.ROOT
RUNTIME = Path("/root/work/filestorage/hajimi2026/runtime-v14-jax072")
RUNTIME_SHA = "8417a3514377a2a19221a591ecc5719ad68e7fc3c46c938e8492419e0bfbb779"
CUTOFF = int(datetime.fromisoformat("2026-12-19T10:33:00+08:00").timestamp())

sys.path.insert(1, str(input14.UPSTREAM / "code"))
from job11 import CORPUS, STORE, sha, verify_inputs, stop_processes
from runtime11 import SEEDS, MODEL, check_time, digest, pair_for, publish, read

BASE = STORE / "ckpt/exp002-v14"
SCRIPT = Path(__file__).resolve()


def verify_release(expected):
    index = RELEASE / "release.json"
    if sha(index) != expected:
        raise ValueError("Wrong release SHA")
    manifest = read(index)
    files = manifest["files"]
    if (manifest["protocol"] != input14.VERSION or not re.fullmatch("[0-9a-f]{40}", manifest["git_sha"])
            or files["inputs.json"] != "408473434e92b9cc3a337e637e51c0d24c2c066e2c7504b130c7d026efb339a1"):
        raise ValueError("Wrong protocol or release")
    for name, pin in files.items():
        path = RELEASE / name
        if path.is_symlink() or sha(path) != pin:
            raise ValueError(f"Release member changed: {name}")
    if {p.relative_to(RELEASE).as_posix() for p in RELEASE.rglob("*.py")} != {
            k for k in files if k.endswith(".py")}:
        raise ValueError("Unexpected Python source")
    input14.verify_upstream()
    return manifest


def check_runtime():
    import triton
    index = RUNTIME / "runtime.json"
    if sha(index) != RUNTIME_SHA:
        raise ValueError("JAX runtime inventory changed")
    files = read(index)
    actual = {p.relative_to(RUNTIME).as_posix() for p in RUNTIME.rglob("*")
              if p.is_file() and p != index and "__pycache__" not in p.parts and p.suffix != ".pyc"}
    if actual != set(files) or files["losses.py"] != input14.LOSS_SHA:
        raise ValueError("Unexpected JAX runtime inventory")
    for name, pin in files.items():
        path = RUNTIME / name
        if path.is_symlink() or sha(path) != pin:
            raise ValueError(f"JAX file differs: {name}")
    subprocess.run([sys.executable, "-B", str(RELEASE / "verification/test_wires14.py")],
                   check=True, timeout=180, cwd=CORPUS)
    versions = {"triton_import": triton.__version__, "triton_path": triton.__file__}
    for name in ("numpy", "torch", "torch-npu", "transformers", "verl"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            raise
    for name in ("triton", "triton-ascend", "triton_ascend"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def smoke_proof(root, release_sha):
    import worker14
    import stats14
    identity = read(root / "execution_freeze.json")
    if (identity["mode"] != "smoke" or identity["release_sha256"] != release_sha
            or identity["run"] != root.name or identity["freeze_sha256"] != digest(
                {k: v for k, v in identity.items() if k != "freeze_sha256"})):
        raise ValueError("Mismatched smoke release or identity")
    proof = {}
    for seed in SEEDS:
        row, = worker14.collect(root, seed, "smoke", require_finished=True)
        costs = row["timing"]
        if (len(costs) != 4 or any(c["pair"] != i or c["jax_s"] <= 0
                or set(c["vjp_s"]) != set(stats14.LABELS)
                or min(c["vjp_s"].values()) <= 0 for i, c in enumerate(costs))):
            raise ValueError("Missing full smoke backward")
        directory = root / "seeds" / str(seed) / "smoke/replays"
        checks = sorted(directory.glob("*/verified.json"))
        if not checks:
            raise ValueError("Missing replay seal")
        proof[str(seed)] = {"row": digest(row), "replays": [
            worker14.verify_boundary(root, row, path) for path in checks]}
    return proof


def freeze(args, root, manifest, hardware, versions):
    pin = read(input14.UPSTREAM / "input_check.json")
    receipts = read(RELEASE / "inputs.json")
    snapshots = {s: p["sha256"] for s, p in receipts["snapshots"].items()}
    settings = dict(protocol=input14.VERSION, run=root.name, mode=args.mode,
                    git_sha=manifest["git_sha"], files=manifest["files"], release_sha256=args.release,
                    command=sys.argv, model=MODEL, code_root=str(RELEASE / "code"),
                    old_release=str(input14.UPSTREAM), upstream_sha256=input14.BASE_SHA,
                    model_files=pin["model_check"]["hashes"], data_files=pin["dataset_check"]["hashes"],
                    snapshots=snapshots, inputs_sha256=manifest["files"]["inputs.json"],
                    losses_sha256=input14.LOSS_SHA, jax_root=str(RUNTIME / "jax_cpu"),
                    runtime_sha256=RUNTIME_SHA, author=receipts["author"],
                    environment=dict(python=hardware["python"], machine=hardware["machine"],
                                     packages=versions, jax="0.7.2", jax_backend="cpu"),
                    seed_slots=list(SEEDS), pairs=[pair_for(i) for i in range(3)],
                    topology="1x6 Ascend 910B2", deadline_epoch=args.deadline,
                    schedule={str(s): list(input14.indices(s, args.mode)) for s in SEEDS},
                    main_stream=["v1.0", "probe"], auxiliary_domain="EXP-002/v1.3",
                    group=8, width=2, limit=1024, template="D", thinking=False, updates=0,
                    temperature=1, vocabulary=151936, auxiliary_draws=6, conditional_resamples=23,
                    replicas=2, precision=["BF16", "FP32", "FP64"], row_sum_tolerance=2e-6,
                    bootstrap={"seed": 20261217, "draws": 5000})
    if args.mode == "development":
        review = RELEASE / "implementation_audit.md"
        if (sha(review) != args.review or "IMPLEMENTATION_PASS" not in review.read_text()
                or manifest["git_sha"] not in review.read_text() or args.release not in review.read_text()):
            raise ValueError("Missing release-specific independent audit")
        smoke = BASE / args.smoke
        proof = smoke_proof(smoke, args.release)
        prior = read(smoke / "execution_freeze.json")
        if prior["environment"] != settings["environment"] or not (smoke / "complete.json").is_file():
            raise ValueError("Environment changed or incomplete smoke")
        settings.update(review_sha256=args.review, smoke_evidence=proof, smoke_run=args.smoke)
    settings["freeze_sha256"] = digest(settings)
    publish(root / "execution_freeze.json", settings)
    return digest(settings)


def worker(args, root):
    import worker14
    parent = os.getppid()
    if (ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) or os.getppid() != parent
            or parent != int(os.environ["GSC_CONTROLLER"])):
        raise InterruptedError("Lost controller")
    fd = int(os.environ["GSC_LOCK"])
    if not os.path.samestat(os.fstat(fd), (root / "run.lock").stat()):
        raise ValueError("Unexpected lock file")
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    identity = read(root / "execution_freeze.json")
    if (digest(identity) != os.environ["GSC_EXECUTION"] or identity["mode"] != args.mode
            or identity["run"] != args.name or identity["release_sha256"] != args.release
            or os.environ["ASCEND_RT_VISIBLE_DEVICES"] != pair_for(args.slot)
            or os.environ["EXP002_PAIR"] != pair_for(args.slot)):
        raise ValueError("Invalid runtime identity")
    worker14.run(root, args.slot, args.mode, stop_after_smoke=args.stage == "initial")


def launch_stage(args, root, attempt, lock, identity, stage):
    jobs = []
    next_sample = 0
    try:
        for slot, seed in enumerate(SEEDS):
            pair = pair_for(slot)
            env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=pair, EXP002_PAIR=pair,
                       GSC_CONTROLLER=str(os.getpid()), GSC_LOCK=str(lock.fileno()), GSC_EXECUTION=identity)
            command = [sys.executable, "-Bu", str(SCRIPT), *sys.argv[1:],
                       "--slot", str(slot), "--stage", stage]
            log = attempt / f"slot_{slot}_{stage}.log"
            with log.open("xb") as stream:
                child = subprocess.Popen(command, env=env, cwd=CORPUS, stdout=stream,
                                         stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
            jobs.append(child)
            publish(log.with_suffix(".json"), dict(at=time.time(), pid=child.pid, command=command,
                    pair=pair, seed=seed, cwd=str(CORPUS), execution=identity))
            print("START", stage, slot, seed, child.pid, flush=True)
        while True:
            check_time()
            codes = [job.poll() for job in jobs]
            if any(code not in (None, 0) for code in codes):
                for slot, code in enumerate(codes):
                    if code:
                        print((attempt / f"slot_{slot}_{stage}.log").read_bytes()[-4096:].decode(
                            "utf-8", errors="replace"), flush=True)
                if all(code in (None, 0, -9, -15) for code in codes):
                    raise InterruptedError(f"Externally interrupted {codes}")
                raise RuntimeError(f"Seed failure {stage} {codes}")
            if codes == [0, 0, 0]:
                break
            if time.monotonic() >= next_sample:
                info = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=20)
                counts = [len(list((root / "seeds" / str(s) / args.mode).glob("row_*.json"))) for s in SEEDS]
                with (attempt / "devices.jsonl").open("a") as f:
                    print(json.dumps(dict(at=time.time(), stage=stage, codes=codes, progress=counts,
                                          smi=info.stdout, exit=info.returncode, stderr=info.stderr)), file=f)
                print("PROGRESS", stage, counts, codes, int(args.deadline - time.time()), flush=True)
                next_sample = time.monotonic() + 30
            time.sleep(2)
    finally:
        stop_processes(jobs)
        publish(attempt / f"{stage}_exits.json", dict(at=time.time(), exits=[p.returncode for p in jobs]))


def controller(args, root, lock, manifest):
    if (root / "stopped.json").exists():
        raise RuntimeError("Run reached a persistent stop")
    attempt = root / "logs" / uuid.uuid4().hex
    attempt.mkdir(parents=True)
    (root / "figures").mkdir(exist_ok=True)
    publish(attempt / "command.json", dict(argv=sys.argv, started=time.time()))
    try:
        hardware = verify_inputs(input14.UPSTREAM)
        publish(attempt / "hardware.json", hardware)
        versions = check_runtime()
        import worker14
        import stats14
        identity = freeze(args, root, manifest, hardware, versions)
        print("FROZEN", identity, attempt, flush=True)
        if (root / "complete.json").is_file():
            print("PREVIOUSLY_COMPLETED", read(root / "complete.json"), flush=True)
            return
        if args.mode == "smoke":
            launch_stage(args, root, attempt, lock, identity, "initial")
            launch_stage(args, root, attempt, lock, identity, "replay")
            publish(attempt / "smoke_evidence.json", smoke_proof(root, args.release))
        else:
            launch_stage(args, root, attempt, lock, identity, "development")
        rows = [row for seed in SEEDS for row in worker14.collect(root, seed, args.mode, require_finished=True)]
        summary = stats14.summarize(rows, attempt / "analysis")
        if summary["status"] != "COMPLETE" or summary["phase"] != args.mode:
            raise ValueError("Incomplete aggregate")
        success = dict(at=time.time(), attempt=attempt.name, execution=identity, rows=len(rows),
                       summary_sha256=sha(attempt / "analysis/summary.json"))
        publish(attempt / "success.json", success)
        publish(root / "complete.json", success)
        print("COMPLETE", args.mode, success, flush=True)
    except BaseException as error:
        failure = dict(at=time.time(), attempt=attempt.name, traceback=traceback.format_exc())
        publish(attempt / "failure.json", failure)
        if not isinstance(error, (InterruptedError, TimeoutError, KeyboardInterrupt)):
            publish(root / "stopped.json", failure)
        raise


def interrupt(number, frame):
    if number == signal.SIGALRM:
        raise TimeoutError("Device deadline")
    raise InterruptedError("Controller received SIGTERM")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "development"))
    parser.add_argument("release")
    parser.add_argument("--name", required=True)
    parser.add_argument("--deadline", type=int, required=True)
    parser.add_argument("--review")
    parser.add_argument("--smoke")
    parser.add_argument("--slot", type=int, choices=range(3))
    parser.add_argument("--stage", choices=("initial", "replay", "development"))
    args = parser.parse_args()
    if not re.fullmatch(r"RUN-\d{3}", args.name) or not time.time() < args.deadline <= CUTOFF:
        parser.error("Invalid run or expired deadline")
    if args.mode == "development" and (not args.review or not re.fullmatch(
            r"RUN-\d{3}", args.smoke or "") or args.name != "RUN-001"):
        parser.error("Development requires the signed smoke run and independent review")
    root = (BASE if args.mode == "smoke" else BASE / "development") / args.name
    os.environ.update(GSC_LAYOUT="six", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="6", TOKENIZERS_PARALLELISM="false",
                      EXP002_JAX_ROOT=str(RUNTIME / "jax_cpu"), EXP002_LOSSES=str(RUNTIME / "losses.py"),
                      GSC_DEADLINE=str(args.deadline))
    os.chdir(CORPUS)
    manifest = verify_release(args.release)
    if args.slot is not None:
        worker(args, root)
        return
    if args.stage is not None or not os.path.ismount(STORE):
        parser.error("Invalid stage or missing storage")
    root.mkdir(exist_ok=True, parents=True)
    if root.resolve() != root:
        raise ValueError("Redirected run directory")
    with (root / "run.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, interrupt)
        signal.signal(signal.SIGALRM, interrupt)
        check_time()
        signal.setitimer(signal.ITIMER_REAL, args.deadline - time.time())
        try:
            controller(args, root, lock, manifest)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == "__main__":
    main()
