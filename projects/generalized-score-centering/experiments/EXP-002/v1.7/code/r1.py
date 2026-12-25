"""Per-question SGD geometry from the sealed R16b confirmation archive."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import tarfile
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve()
V15 = HERE.parents[2] / "v1.5"
sys.path[:0] = [str(V15 / "analysis"), str(V15 / "verification")]
import stats17
from finalize_r16b import GROUP_DIRS


ARCHIVE_SHA256 = "f66e16af1af8527292a0837788249ce61b887b97587e747060df8304615556dc"
# A32 payload hashes from the independently verified R16b checkpoint inventory.
CHECKPOINTS = {
    2026121401: "dbd75baa01f1584eb80aa612461507bc42038827bfe9d00ec9aabb844f3e69cc",
    2026121402: "af3ad2c56217ee0ed6f183a26c9b23895d8f3a6da9fc1b6be3dc82a195827da9",
    2026121403: "6eaffdf352e5f61d6b79a5558c44921be14a92f9f26d9bba69c71a206e363db8",
}
MANIFEST = V15 / "diagnostics" / "confirmation_inputs.json"
SEEDS = stats17.SEEDS
GROUPS = stats17.GROUPS_PER_SEED
METHODS = ("MC6", "C23")
LABELS = stats17.LABELS
LR = 0.01
EPSILON = 1e-6


def digest(data):
    if not isinstance(data, bytes):
        data = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                          allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def read_members(archive, roots):
    """Only read the three sealed branches. R4 also contains superseded S2/S3 rows."""
    receipts, blobs = {}, {}
    prefixes = tuple(folder + "/" for folder in roots.values())
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("R16b confirmation archive SHA-256 mismatch")
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r|gz") as bundle:
            for entry in bundle:
                name = entry.name
                if not entry.isfile() or not name.startswith(prefixes):
                    continue
                if name in receipts or name in blobs:
                    raise ValueError(f"Duplicate archive member {name}")
                raw = bundle.extractfile(entry).read()
                if name.endswith(".json"):
                    receipts[name] = json.loads(raw)
                elif name.endswith(".bin"):
                    blobs[name] = {"bytes": len(raw), "sha256": digest(raw)}
    return receipts, blobs


def verify_group(row, trace, packets, blobs, stem):
    sid, seed, split = row["semantic_id"], row["seed"], row["split_index"]
    outcomes = trace["outcomes"]
    rewards = [item["reward"] for item in outcomes]
    lengths = [len(item["tokens"]) for item in outcomes]
    keys = [int(digest(["v1.0", seed, "probe", sid, k])[:16], 16) & ((1 << 63) - 1)
            for k in range(0, 8, 2)]
    if (digest(trace) != row["trace_sha256"] or trace["semantic_id"] != sid
            or trace["seeds"] != keys or trace["width"] != 2
            or rewards != row["rewards"] or rewards != trace["rewards"]
            or trace["advantages"] != [2 * (r - sum(rewards) / 8) for r in rewards]
            or row["mixed"] != (len(set(rewards)) > 1)
            or lengths != row["lengths"] or sum(lengths) != trace["valid_tokens"]
            or any(digest(t["tokens"]) != t["token_sha256"] for t in outcomes)
            or digest([t["q_sha256"] for t in outcomes]) != trace["q_sha256"]):
        raise ValueError(f"Invalid behavior trace for {stem}")
    if (digest(packets) != row["packets_sha256"] or lengths != packets["lengths"]
            or len(packets["pairs"]) != 4):
        raise ValueError(f"Invalid packet receipt for {stem}")
    key = digest(f"EXP-002/v1.3/key/confirmation/{seed}/{split}/{sid}".encode())
    group_key = digest([key, row["trace_sha256"]])
    for pair, record in enumerate(packets["pairs"]):
        audit = record["audit"]
        n, m = lengths[2 * pair:2 * pair + 2]
        time, lane = np.nonzero(np.arange(max(n, m))[:, None] < [n, m])
        positions = sum(lengths[:2 * pair]) + time + lane * n
        if (audit["group_key"] != group_key or audit["pair"] != pair
                or audit["positions"] != positions.tolist() or audit["rows"] != n + m
                or set(record["wire"]) != set(LABELS[1:8])):
            raise ValueError(f"Invalid packet alignment for {stem} pair {pair}")
        for label, expected in record["wire"].items():
            name = f"{stem}/packets/pair_{pair}/{label.replace('.', '_')}.bin"
            size = stats17.WIDTHS[label.split(".")[0]] * (n + m)
            if (blobs.pop(name, None) != expected or expected["bytes"] != size
                    or expected["sha256"] != audit["wire_sha256"][label]):
                raise ValueError(f"Payload mismatch for {name}")


def load_archive(archive):
    roots = {seed: "/".join(folder.parts[-2:]) for seed, folder in GROUP_DIRS.items()}
    receipts, blobs = read_members(archive, roots)
    # The confirmation launcher hashed the Windows (CRLF) copy before upload.
    manifest = MANIFEST.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    if digest(json.loads(manifest)) != stats17.MANIFEST_DIGEST:
        raise ValueError("Changed confirmation manifest")
    verified = {"archive_sha256": ARCHIVE_SHA256, "payloads": len(blobs), "seeds": {}}
    rows = []
    for seed in SEEDS:
        root = roots[seed]
        identity = receipts[f"{root}/identity.json"]
        if (identity["seed"] != seed or identity["protocol"] != "EXP-002/v1.5"
                or identity["checkpoint_sha256"] != CHECKPOINTS[seed]
                or identity["manifest_sha256"] != digest(manifest)
                or identity["labels"] != list(LABELS)):
            raise ValueError(f"Changed A32 identity for {seed}")
        selected = []
        for index in range(GROUPS):
            stem = f"{root}/group_{index:03d}"
            row = receipts[stem + ".json"]
            if (row["seed"], row["index"], row["group"]) != (seed, index, index):
                raise ValueError(f"Mismatched receipt {stem}")
            trace = receipts[f"{root}/trace_{index:03d}.json"]
            verify_group(row, trace, receipts[f"{stem}/packets.json"], blobs, stem)
            selected.append(row)
        summary = receipts[f"{root}/summary.json"]
        expected = dict(protocol="EXP-002/v1.5", seed=seed, model="Qwen3-1.7B",
                        groups=GROUPS, responses=8 * GROUPS, labels=list(LABELS),
                        checkpoint_sha256=CHECKPOINTS[seed],
                        correct=sum(sum(r["rewards"]) for r in selected),
                        mixed_groups=sum(r["mixed"] for r in selected),
                        valid_tokens=sum(r["valid_tokens"] for r in selected))
        seal = receipts[f"{root}/complete.json"]
        if summary != expected or seal != {"groups": GROUPS, "summary_sha256": digest(summary)}:
            raise ValueError(f"Invalid R16b seal for {seed}")
        verified["seeds"][str(seed)] = dict(root=root, identity=identity, summary=summary, seal=seal)
        rows.extend(selected)
    # The original collector verifies coefficients, IDs, costs, Gram PSD and all
    # four exact cross-term identities before any new metric is calculated.
    phase, ordered, records = stats17._collect(rows)
    if phase != "confirmation" or len(records) != GROUPS * len(SEEDS) or blobs:
        raise ValueError("Incomplete confirmation or unbound packet files")
    verified["identity_checks"] = sum(len(measure[2]) for _, measure in records.values())
    return ordered, verified


def sgd_metrics(gram, column, tokens):
    """Compute scalar quantities for one packet without choosing a vector basis."""
    scale = (14.0 / tokens) ** 2
    reference = float(gram[0, 0]) * scale
    estimate = float(gram[column, column]) * scale
    inner = float(gram[0, column] + gram[column, 0]) * scale / 2
    ref_norm, norm = math.sqrt(reference), math.sqrt(estimate)
    ref_rate = LR * min(1.0, 1.0 / (ref_norm + EPSILON))
    rate = LR * min(1.0, 1.0 / (norm + EPSILON))
    ref_update, update = ref_rate * ref_norm, rate * norm
    grad_error = math.fsum((reference, estimate, -2 * inner))
    update_error = math.fsum((ref_update**2, update**2, -2 * ref_rate * rate * inner))
    # Only absorb arithmetic roundoff when two displacements coincide.
    if grad_error < -8 * math.ulp(reference + estimate) or update_error < -8 * math.ulp(
            ref_update**2 + update**2):
        raise ValueError("Negative squared error")
    return {
        "gradient_mse": max(0.0, grad_error),
        "update_mse": max(0.0, update_error),
        "direction_cosine": inner / (ref_norm * norm) if ref_norm and norm else None,
        "reference_gradient_norm": ref_norm, "gradient_norm": norm,
        "gradient_norm_abs_error": abs(norm - ref_norm),
        "gradient_norm_relative_error": abs(norm - ref_norm) / ref_norm if ref_norm else None,
        "reference_update_norm": ref_update, "update_norm": update,
        "update_norm_abs_error": abs(update - ref_update),
        "update_norm_relative_error": abs(update - ref_update) / ref_update if ref_update else None,
        "linearized_loss_change_l0": -ref_rate * reference,
        "linearized_loss_change": -rate * inner,
        "linearized_loss_abs_error": abs(ref_rate * reference - rate * inner),
    }


def average(rows, fields, unit):
    result = {unit: len(rows)}
    for field in fields:
        valid = [row[field] for row in rows if row[field] is not None]
        result[field] = statistics.fmean(valid) if valid else None
        if field == "direction_cosine" or field.endswith("_relative_error"):
            result[f"{field}_{unit}"] = len(valid)
    return result


def reduce_metrics(rows):
    replicas, groups, metrics = [], [], []
    for row in rows:
        gram = np.asarray(row["gram"], dtype=np.float64)
        info = {key: row[key] for key in (*stats17.IDENTITY, "valid_tokens", "mixed",
                                          "trace_sha256", "packets_sha256")}
        for method in METHODS:
            packets = []
            for replica in (0, 1):
                column = LABELS.index(f"{method}.{replica}")
                values = sgd_metrics(gram, column, row["valid_tokens"])
                packets.append(values)
                replicas.append(dict(info, method=method, replica=replica, **values))
            fields = packets[0].keys()
            groups.append(dict(info, method=method, **average(packets, fields, "replicas")))
    for seed in SEEDS:
        for method in METHODS:
            selected = [r for r in groups if r["seed"] == seed and r["method"] == method]
            metrics.append(dict(seed=seed, method=method, seeds=1,
                                **average(selected, fields, "groups")))
    for method in METHODS:
        selected = [r for r in metrics if r["method"] == method]
        total = average(selected, fields, "seeds")
        for key in selected[0]:
            if key == "groups" or key.endswith("_groups"):
                total[key] = sum(row[key] for row in selected)
        metrics.append(dict(seed="all", method=method, **total))
    return replicas, groups, metrics


def compare(groups):
    errors = np.array([row["update_mse"] for row in groups]).reshape(len(SEEDS), GROUPS, 2)
    rng = np.random.Generator(np.random.PCG64(stats17.RNG_SEED))
    indices = rng.integers(GROUPS, size=(stats17.DRAWS, len(SEEDS), GROUPS), dtype=np.int64)
    samples = errors[np.arange(len(SEEDS))[:, None], indices].mean(axis=2).mean(axis=1)
    baseline, candidate = samples.T
    valid = baseline > 0
    gain = np.full(len(samples), np.nan)
    gain[valid] = 1.0 - candidate[valid] / baseline[valid]
    draws = [dict(draw=i, mc6_update_mse=m, c23_update_mse=c,
                  gain=float(gain[i]) if valid[i] else None)
             for i, (m, c) in enumerate(samples)]
    seed_means = errors.mean(axis=1)
    mean_m, mean_c = seed_means.mean(axis=0)
    seed_gains = [float(1 - c / m) if m > 0 else None for m, c in seed_means]
    comparison = dict(
        gain=float(1 - mean_c / mean_m) if mean_m > 0 else None, seed_gains=seed_gains,
        seed_sd=statistics.stdev(seed_gains) if None not in seed_gains else None,
        ci95=np.percentile(gain[valid], [2.5, 97.5], method="linear").tolist() if valid.any() else None,
        valid_resamples=int(valid.sum()), invalid_resamples=int((~valid).sum()),
        generator="PCG64", seed=stats17.RNG_SEED, draws=len(samples),
        indices_sha256=digest(indices.astype("<i8", copy=False).tobytes()),
    )
    return comparison, draws


def write_json(path, obj):
    text = json.dumps(obj, allow_nan=False, indent=2, sort_keys=True)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def run(archive, output):
    if output.exists():
        raise FileExistsError(output)
    rows, audit = load_archive(archive)
    replicas, groups, metrics = reduce_metrics(rows)
    comparison, draws = compare(groups)
    summary = dict(
        protocol="EXP-002/v1.7", stage="R1", status="COMPLETE", scope="per_group_A32",
        seeds=list(SEEDS), groups=len(rows), mixed_groups=sum(r["mixed"] for r in rows),
        valid_tokens=sum(r["valid_tokens"] for r in rows), metrics=metrics, comparison=comparison,
        weighting="mean of defined packet values within group, then group means within seed, then seeds",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as stage:
        folder = Path(stage) / "r1"
        (folder / "logs").mkdir(parents=True)
        (folder / "figures").mkdir()
        write_json(folder / "logs/verification.json", audit)
        write_json(folder / "summary.json", summary)
        for name, records in (("replicas", replicas), ("groups", groups),
                              ("metrics", metrics), ("bootstrap", draws)):
            with (folder / f"{name}.csv").open("x", encoding="utf-8", newline="") as stream:
                fields = dict.fromkeys(field for record in records for field in record)
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(records)
        report = (
            "# R1 · Per-group A32 update diagnostics\n\n"
            f"Verified {len(rows)} groups, including {summary['mixed_groups']} mixed groups. "
            f"The estimated reduction in mean squared SGD displacement error is "
            f"{comparison['gain']:.3%} (paired 95% interval "
            f"{comparison['ci95'][0]:.3%} to {comparison['ci95'][1]:.3%}).\n\n"
            "Each packet is scaled and clipped separately. All zero energies count. "
            "Blank angles and relative errors have undefined denominators. "
            "The intervals condition on the three seeds. These are hypothetical single-group "
            "updates at fixed A32 checkpoints. Actual eight-group updates require R2 and R3.\n"
        )
        (folder / "report.md").write_text(report, encoding="utf-8", newline="\n")
        files = {path.relative_to(folder).as_posix(): digest(path.read_bytes())
                 for path in folder.rglob("*") if path.is_file()}
        sources = [HERE, HERE.parents[1] / "protocol_freeze.md", MANIFEST,
                   V15 / "analysis/stats17.py", V15 / "verification/finalize_r16b.py"]
        write_json(folder / "run_manifest.json", dict(
            protocol=summary["protocol"], stage="R1", status="COMPLETE", seeds=list(SEEDS),
            archive_sha256=ARCHIVE_SHA256, python=sys.version, numpy=np.__version__,
            learning_rate=LR, clip_norm=1.0, epsilon=EPSILON, parameter_updates=0,
            sources_sha256={p.name: digest(p.read_bytes()) for p in sources}, outputs_sha256=files,
        ))
        folder.rename(output)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.archive, args.output)
    print(json.dumps(result["comparison"], allow_nan=False, sort_keys=True))
