"""Freeze the host configuration and execute the protocol in order."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import re
import shlex
import subprocess
import sys
import time
import traceback

from .baselines import p0, p5a, p5b
from .checks import Evidence, Mismatch, TOLERANCE
from .exact import Q
from .linear_cases import p1, p2
from .variance_cases import p3, p4a, p4b, p4c

EXPERIMENTS = (
    ("P0", p0), ("P1", p1), ("P2", p2), ("P3", p3),
    ("P4a", p4a), ("P4b", p4b), ("P4c", p4c), ("P5a", p5a), ("P5b", p5b),
)
RUN = Path(__file__).resolve().parents[2]
SPEC = RUN.parents[1] / "spec.md"
SPEC_SHA256 = "733e2688bdc295d58a70ddae5bcbd6c5a5f133762f186264f52662e04f1833ae"
CPU_MASK = ("ASCEND_RT_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")


def timestamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def command_output(*command):
    return subprocess.check_output(command, cwd=RUN, text=True, encoding="utf-8").strip()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def json_value(value):
    if isinstance(value, Q):
        return str(value)
    raise TypeError(f"Cannot encode {type(value)}")


def write_json(path, value, mode="x"):
    with path.open(mode, encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, default=json_value, ensure_ascii=False, indent=2)
        handle.write("\n")


def source_and_environment(code_commit):
    if digest(SPEC) != SPEC_SHA256:
        raise RuntimeError("spec.md bytes differ from the frozen protocol")
    git_root = Path(command_output("git", "rev-parse", "--show-toplevel"))
    code_rel = (RUN / "code").relative_to(git_root).as_posix()
    code_tree = command_output("git", "rev-parse", f"{code_commit}:{code_rel}")
    if code_tree != command_output("git", "rev-parse", f"HEAD:{code_rel}"):
        raise RuntimeError("The checked-out code tree differs from the reviewed tree")
    if command_output("git", "status", "--porcelain", "--untracked-files=all", "--", f":(top){code_rel}"):
        raise RuntimeError("The source tree contains changes outside the reviewed commit")
    hardware = command_output("npu-smi", "info")
    cards = re.findall(r"^\|\s*(\d+)\s+(910B2)\s*\|", hardware, flags=re.MULTILINE)
    if len(cards) != 1:
        raise RuntimeError("Expected exactly one visible Ascend 910B2 per npu-smi info")
    if any(os.environ.get(name) != "" for name in CPU_MASK):
        raise RuntimeError("Set both accelerator visibility variables to empty strings")
    cpu = next(line.split(":", 1)[1].strip() for line in command_output("lscpu").splitlines()
               if line.startswith("Model name:"))
    return {
        "git_commit": command_output("git", "rev-parse", "HEAD"),
        "code_commit": command_output("git", "rev-parse", code_commit),
        "code_tree_sha": code_tree,
        "source_sha256": {
            path.relative_to(RUN).as_posix(): digest(path)
            for path in sorted((RUN / "code").rglob("*.py"))
        },
        "python": sys.version,
        "interpreter": sys.executable,
        "os": platform.platform(),
        "cpu": cpu,
        "npu_model": "Huawei Ascend 910B2",
        "visible_npu_count": len(cards),
        "gpu_used": False,
        "actual_device": "CPU",
        "accelerator_visibility": {name: os.environ[name] for name in CPU_MASK},
        "working_directory": str(RUN / "code"),
        "config": {
            "protocol": "EXP-001 v0.2", "input_version_sha256": SPEC_SHA256,
            "arithmetic": "fractions.Fraction",
            "enumeration": "deterministic complete finite state spaces",
            "random_seed": None, "external_data": False, "float_tolerance": TOLERANCE,
            "order": [key for key, _ in EXPERIMENTS],
        },
    }


def freeze(code_commit):
    manifest = source_and_environment(code_commit)
    manifest.update(experiment="EXP-001", execution_freeze_time=timestamp(), command=shlex.join([
        "env", "ASCEND_RT_VISIBLE_DEVICES=", "CUDA_VISIBLE_DEVICES=", "LC_ALL=C",
        sys.executable, "-B", "-m", "implementation.runner", "--run",
    ]))
    write_json(RUN / "verification" / "execution_freeze.json", manifest)
    print(f"Execution Freeze recorded for {manifest['code_commit']}")


def run():
    manifest = json.loads((RUN / "verification" / "execution_freeze.json").read_text(encoding="utf-8"))
    current = source_and_environment(manifest["code_commit"])
    if any(manifest[key] != value for key, value in current.items()):
        raise RuntimeError("Host, code or configuration no longer matches Execution Freeze")
    outputs = ("run_manifest.json", "metrics.csv", "logs/execution.log", "logs/error.log",
               "verification/exact_results.json", "report.md")
    if any((RUN / path).exists() for path in outputs):
        raise FileExistsError("RUN-001 already contains formal artifacts")
    (RUN / "logs").mkdir(exist_ok=True)
    (RUN / "figures").mkdir(exist_ok=True)
    lock = RUN / "verification" / "formal_started"
    with lock.open("x", encoding="utf-8") as handle:
        handle.write(timestamp() + "\n")
    manifest.update(run_id=RUN.name, started_at=timestamp())
    exact_results = {name: {"status": "BLOCKED"} for name, _ in EXPERIMENTS}
    run_status, exit_code = "COMPLETE", 0
    failed_experiment = None
    start = time.monotonic()
    with (
        (RUN / "logs/execution.log").open("x", encoding="utf-8", buffering=1) as stdout,
        (RUN / "logs/error.log").open("x", encoding="utf-8", buffering=1) as stderr,
        (RUN / "metrics.csv").open("x", encoding="utf-8", newline="") as metrics,
        redirect_stdout(stdout),
        redirect_stderr(stderr),
    ):
        writer = csv.DictWriter(metrics, fieldnames=(
            "experiment", "metric", "analytic", "enumerated", "absolute_error", "check", "status",
        ))
        writer.writeheader()
        print(f"{manifest['started_at']} START {manifest['command']}")
        for name, experiment in EXPERIMENTS:
            evidence = Evidence(name)
            print(f"{timestamp()} START {name}")
            try:
                experiment(evidence)
                exact_results[name] = dict(status="CONFIRMED", **evidence.details)
                print(f"{timestamp()} CONFIRMED {name} {len(evidence.metrics)} comparisons")
            except (Exception, KeyboardInterrupt) as exc:
                failed_experiment = name
                if isinstance(exc, Mismatch):
                    run_status, status = "FAILED", "REFUTED"
                else:
                    run_status, status = "PARTIAL", "BLOCKED"
                exact_results[name] = dict(status=status, error=str(exc), **evidence.details)
                exit_code = 1
                traceback.print_exc()
                print(f"{timestamp()} {status} {name} {exc}")
            finally:
                writer.writerows(evidence.metrics)
                metrics.flush()
            if exit_code:
                break
        print(f"{timestamp()} {run_status} exit={exit_code}")
    manifest.update(ended_at=timestamp(), elapsed_seconds=time.monotonic() - start,
                    status=run_status, exit_code=exit_code, first_failed_experiment=failed_experiment)
    write_json(RUN / "verification/exact_results.json", exact_results)
    write_json(RUN / "run_manifest.json", manifest)
    if exit_code:
        with (RUN / "report.md").open("x", encoding="utf-8") as report:
            report.write(f"# EXP-001 / {RUN.name}\n\n**{run_status}**\n\n"
                         f"Stopped at {failed_experiment}. See the raw logs and exact results.\n")
    print(f"{run_status} ({RUN})")
    return exit_code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", metavar="REVIEWED_CODE_COMMIT")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        freeze(args.freeze)
        return 0
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
