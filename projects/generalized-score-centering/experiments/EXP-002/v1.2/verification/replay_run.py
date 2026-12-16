"""Replay the committed v1.2 receipts on a CPU with Python 3.11 and NumPy.

python -B verification/replay_run.py --jobs 4
Add --tokenizer /path/to/tokenizer.json for decoded-text verification.
--keep NEW_DIRECTORY preserves the extracted receipts and replicated analysis.
No models are loaded. The original VJPs are represented by their stored Gram.
"""
import argparse
from contextlib import nullcontext
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys
import tarfile
from tempfile import TemporaryDirectory

import check_receipts

VERSION = Path(__file__).resolve().parents[1]
RUN = VERSION / "runs" / "RUN-001"
sys.path.insert(0, str(VERSION / "code"))
import stats12
import worker12

RELEASE = "bc7e31fe728d0b9b2b251a0f121e1a3c1dcb6894183ce8a237d605b98a62906e"
FILES = ("summary.json", "groups.csv", "costs.csv", "metrics.csv", "bootstrap.csv", "sensitivity.csv")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def entries(archive):
    """Reject non-files, repeated names and paths outside the receipt tree."""
    members = {}
    for item in archive:
        name = item.name
        parts = name.split("/")
        if (not item.isfile() or name in members or
                any(not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", p) or p.endswith(".")
                    for p in parts)):
            raise ValueError(f"Unexpected archive member {name!r}")
        members[name] = item
    return members


def check_release(path, freeze):
    require(file_sha(path) == RELEASE, "Unrecognized code package")
    with tarfile.open(path) as archive:
        members = entries(archive)
        data = archive.extractfile(members.pop("release.json")).read()
        require(check_receipts.sha(data) == freeze["release_sha256"], "Release SHA mismatch")
        manifest = json.loads(data)
        require(manifest["commit"] == freeze["commit"] and manifest["protocol"] == freeze["protocol"],
                "Release identity differs from execution freeze")
        require(members.keys() == manifest["files"].keys(), "Missing or extra release files")
        for name, member in members.items():
            expected = manifest["files"][name]
            require(check_receipts.sha(archive.extractfile(member).read()) == expected,
                    f"Changed release file {name}")
            if name.startswith("code/") and name.endswith("12.py"):
                raw = (VERSION / name).read_bytes().replace(b"\r\n", b"\n")
                require(check_receipts.sha(raw) == expected, f"Frozen local file changed {name}")


def install_bundle(evidence, data, info):
    name = info["archive"]
    require(re.fullmatch(r"(groups|smoke)_\d{3}\.tar\.gz", name), "Unexpected bundle name")
    path = evidence / name
    require(path.is_file() and path.stat().st_size == info["size"] and file_sha(path) == info["sha256"],
            f"Archive digest mismatch {name}")
    with tarfile.open(path) as archive:
        members = entries(archive)
        idx = json.load(archive.extractfile(members.pop("bundle_index.json")))
        require(PurePosixPath(idx["root"]).name == info["root"] and
                all(idx[key] == info[key] for key in ("at", "counts", "starts", "final")),
                f"Inconsistent bundle identity {name}")
        require(members.keys() == idx["files"].keys() and len(members) == info["files"],
                f"Missing or extra files in {name}")
        for rel, item in members.items():
            size, digest = idx["files"][rel]
            raw = archive.extractfile(item).read()
            require(size == len(raw) and check_receipts.sha(raw) == digest, f"Invalid receipt {rel}")
            target = data / rel
            if target.exists():
                require(file_sha(target) == digest, f"Conflicting versions of {rel}")
            else:
                target.parent.mkdir(exist_ok=True, parents=True)
                with target.open("xb") as stream:
                    stream.write(raw)


def restore(run, work):
    evidence = run / "evidence"
    listing = check_receipts.read(evidence / "index.json")
    require(listing["release_sha256"] == RELEASE, "Unrecognized release hash")
    totals = {"smoke-r1": [0, 0, 0], "RUN-001": [0, 0, 0]}
    closed = set()
    seen = set()
    for bundle in listing["bundles"]:
        phase = bundle["root"]
        require(phase in totals and phase not in closed and bundle["starts"] == totals[phase],
                "Bundle gap, reordering or repeated terminal receipt")
        require(bundle["archive"] not in seen, "Repeated evidence bundle")
        seen.add(bundle["archive"])
        root = work / phase
        install_bundle(evidence, root, bundle)
        counts = [len(list((root / "seeds" / str(seed)).glob("*/row_*.json")))
                  for seed in worker12.SEEDS]
        require(counts == bundle["counts"], f"Row count mismatch at {bundle['archive']}")
        totals[phase] = counts
        if bundle["final"]:
            closed.add(phase)
    require(totals["smoke-r1"] == [1, 0, 0] and "smoke-r1" in closed, "Incomplete smoke evidence")
    require(totals["RUN-001"] == listing["counts"], "Wrong terminal counts")
    root = work / "RUN-001"
    freeze = check_receipts.read(root / "execution_freeze.json")
    require(check_receipts.read(run / "execution_freeze.json") == freeze, "Freeze differs from archive")
    check_release(evidence / "release.tar.gz", freeze)
    return totals["RUN-001"]


def verify_publication(run, audit):
    manifest = check_receipts.read(run / "run_manifest.json")
    require(audit["rows_sha256"] == manifest["ordered_rows_sha256"] and
            audit["execution"] == manifest["execution_sha256"] and
            audit["groups"] == sum(manifest["closed_rows"]), "Manifest refers to a different cut")
    expected = set(FILES) | {"execution_freeze.json", "evidence/index.json", "receipt_audit.json",
                             "numerical.json", "diagnostics.json"}
    require(expected.issubset(manifest["sha256"]), "Missing published hashes")
    for name, sha in manifest["sha256"].items():
        require(name in expected or re.fullmatch(r"logs/[\w.-]+", name), "Invalid published path")
        require(file_sha(run / name) == sha, f"Changed published file {name}")
    published = check_receipts.read(run / "receipt_audit.json")
    # Tokenizer decoding is optional for an outside reader with no model directory.
    same_value({k: v for k, v in published.items() if k != "tokenizer_verified"},
               {k: v for k, v in audit.items() if k != "tokenizer_verified"}, "receipt_audit")


def same_value(left, right, loc):
    if isinstance(left, dict):
        require(isinstance(right, dict) and left.keys() == right.keys(), f"Fields differ at {loc}")
        for key in left:
            same_value(left[key], right[key], f"{loc}/{key}")
    elif isinstance(left, list):
        require(isinstance(right, list) and len(left) == len(right), f"Lengths differ at {loc}")
        for i, (a, b) in enumerate(zip(left, right)):
            same_value(a, b, f"{loc}/{i}")
    elif isinstance(left, float):
        require(type(right) in (float, int) and math.isclose(left, right, abs_tol=1e-10, rel_tol=2e-10),
                f"Value differs at {loc}")
    else:
        require(type(left) is type(right) and left == right, f"Mismatch at {loc}")


def compare_tables(left, right):
    """Compare CPU and device summaries, allowing floating reduction roundoff."""
    same_value(check_receipts.read(left / "summary.json"),
               check_receipts.read(right / "summary.json"), "summary")
    for name in FILES[1:]:
        with (left / name).open(encoding="utf-8", newline="") as a, \
             (right / name).open(encoding="utf-8", newline="") as b:
            for i, (row_a, row_b) in enumerate(zip(csv.reader(a), csv.reader(b), strict=True)):
                for j, (x, y) in enumerate(zip(row_a, row_b, strict=True)):
                    if x != y:
                        require(any(char in x for char in ".eE") and
                                math.isclose(float(x), float(y), abs_tol=1e-10, rel_tol=2e-10),
                                f"Mismatch in {name}, row {i}, column {j}")


def replay(run, work, jobs, tokenizer, *, building=False):
    counts = restore(run, work)
    print(f"Verified release, bundles and per-file hashes. Seed groups {counts}", flush=True)
    check_receipts.audit(work / "smoke-r1", smoke=True, tokenizer=tokenizer)
    root = work / "RUN-001"
    rows = [row for seed in worker12.SEEDS for row in worker12.collect(root, seed)]
    analysis = work / "analysis"
    summary = stats12.summarize(rows, analysis)
    compare_tables(analysis, run)
    native = list(root.glob("attempts/*/analysis"))
    for folder in native:
        compare_tables(analysis, folder)
    if summary["status"] == "COMPLETE":
        require(len(native) == 1 and (native[0].parent / "success.json").is_file(),
                "Complete run requires the controller's final analysis and success receipt")
    print("Frozen analysis reproduced. Checking wire payloads, rewards and Gram statistics.", flush=True)
    result = check_receipts.audit(root, tokenizer=tokenizer, jobs=jobs, analysis=run)
    require(result["groups"] == sum(counts) and result["status"] == summary["status"] and
            result["statistical_decision"] == summary["primary"]["statistical_decision"],
            "Independent verification disagrees with grouped evidence")
    (work / "audit.json").write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n",
                                     encoding="utf-8", newline="\n")
    if building:
        from describe_run import build
        build(work, run)
    verify_publication(run, result)
    print(json.dumps({k: result[k] for k in ("status", "groups", "responses", "tokens", "rows_sha256",
                                              "tokenizer_verified", "analysis_checks",
                                              "statistical_decision", "decision")}, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--keep", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--create-manifest", action="store_true",
                        help="Publisher only. Regenerate the derived manifest for the staged evidence.")
    args = parser.parse_args()
    if args.create_manifest and not args.tokenizer:
        parser.error("Publication requires the pinned tokenizer")
    if args.keep:
        args.keep.mkdir(parents=True, exist_ok=False)
    with (nullcontext(args.keep) if args.keep else TemporaryDirectory()) as work:
        replay(args.run, Path(work), args.jobs, args.tokenizer, building=args.create_manifest)


if __name__ == "__main__":
    main()
