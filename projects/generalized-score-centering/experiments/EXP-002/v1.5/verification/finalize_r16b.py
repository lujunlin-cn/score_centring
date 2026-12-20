"""Finalize EXP-002 v1.5 R16b confirmation after all three seeds are complete.

The script refuses partial coverage, validates every sealed group with stats17,
then runs the frozen Gram, bootstrap, sensitivity, and cost analysis.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from stats17 import GROUPS_PER_SEED, SEEDS, summarize, validate_row


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "analysis" / "final_r16b"
GROUP_DIRS = {
    2026121401: Path("/root/work/filestorage/ckpt/exp002-v16-r16b-confirm-r4/2026121401"),
    2026121402: Path("/root/work/filestorage/ckpt/exp002-v16-r16b-confirm-qwen4/2026121402"),
    2026121403: Path("/root/work/filestorage/ckpt/exp002-v16-r16b-confirm-qwen4/2026121403"),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_rows(group_dirs: dict[int, Path]) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    coverage: dict[str, dict] = {}
    for seed in SEEDS:
        folder = group_dirs[seed]
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        complete = folder / "complete.json"
        if not complete.is_file():
            raise RuntimeError(f"Missing complete.json for seed {seed}")
        paths = sorted(folder.glob("group_*.json"))
        indices = []
        seed_rows = []
        for path in paths:
            row = json.loads(path.read_text(encoding="utf-8"))
            validate_row(row)
            if row["seed"] != seed or row["index"] in indices:
                raise ValueError(f"Duplicate or mismatched row {path}")
            indices.append(row["index"])
            seed_rows.append(row)
        expected = list(range(GROUPS_PER_SEED))
        if indices != expected:
            raise RuntimeError(f"Incomplete or unordered seed {seed}: {indices}")
        rows.extend(seed_rows)
        coverage[str(seed)] = {
            "groups": len(seed_rows),
            "complete_sha256": _sha256(complete),
            "first_group": indices[0],
            "last_group": indices[-1],
        }
    return rows, coverage


def _write_confirmation_csv(path: Path, rows: list[dict]) -> None:
    fields = (
        "phase", "seed", "group", "index", "split_index", "semantic_id",
        "trace_sha256", "packets_sha256", "valid_tokens", "rewards", "lengths",
        "mixed", "elapsed_s", "sample_s", "serialization_s", "gram_s",
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            out = {key: row.get(key) for key in fields}
            out["rewards"] = json.dumps(row["rewards"], separators=(",", ":"))
            out["lengths"] = json.dumps(row["lengths"], separators=(",", ":"))
            writer.writerow(out)


def _write_report(path: Path, summary: dict, coverage: dict) -> None:
    primary = summary["primary"]
    lines = [
        "# EXP-002 v1.5 R16b Confirmation Report",
        "",
        f"Generated at {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Execution status",
        "",
        "All three seeds have 48/48 sealed confirmation groups. Every group passed `stats17.validate_row` before aggregation.",
        "",
        f"Primary decision: **{primary['decision']}**",
        f"Reasons: {', '.join(primary['reasons']) if primary['reasons'] else 'none'}",
        "",
        "## Coverage",
        "",
    ]
    for seed, item in coverage.items():
        lines.append(f"- Seed {seed}: {item['groups']}/48 groups, complete receipt SHA-256 `{item['complete_sha256']}`")
    lines.extend([
        "",
        "## Frozen analysis",
        "",
        "The analysis uses the full 12×12 parameter Gram receipts, checks the C23/MC6 and DC23/DMC6 Gram identities, runs the pre-registered 5,000 PCG64 bootstrap, leave-one-seed and leave-one-group sensitivity, worst-five ordering, and payload/time cost summaries.",
        "",
        f"Bootstrap index SHA-256: `{summary['bootstrap']['indices_sha256']}`",
        f"Total valid response tokens: {summary['total_valid_tokens']}",
        "",
        "This report does not itself replace the GPT Independent Result Audit. EXP-002 may only be marked DONE after that audit and Human review.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def finalize(output: Path = DEFAULT_OUTPUT, group_dirs: dict[int, Path] | None = None) -> dict:
    if output.exists():
        raise FileExistsError(output)
    rows, coverage = _read_rows(group_dirs or GROUP_DIRS)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows, output)
    _write_confirmation_csv(ROOT / "confirmation_results.csv", rows)
    shutil.copy2(output / "metrics.csv", ROOT / "metrics.csv")
    _write_report(ROOT / "report.md", summary, coverage)
    manifest = {
        "protocol": "EXP-002/v1.5",
        "release": "R16b",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "coverage": coverage,
        "analysis_directory": str(output),
        "summary": summary,
    }
    (ROOT / "finalization_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--s1", type=Path, default=GROUP_DIRS[2026121401])
    parser.add_argument("--s2", type=Path, default=GROUP_DIRS[2026121402])
    parser.add_argument("--s3", type=Path, default=GROUP_DIRS[2026121403])
    args = parser.parse_args()
    group_dirs = {2026121401: args.s1, 2026121402: args.s2, 2026121403: args.s3}
    print(json.dumps(finalize(args.output, group_dirs), indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
