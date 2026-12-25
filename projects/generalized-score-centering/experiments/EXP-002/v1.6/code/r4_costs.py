"""R4: preserve measured end-to-end costs from sealed confirmation receipts."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for path in sorted(args.input.glob("*/group_*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if not row.get("mixed", False):
            continue
        required = ("seed", "index", "semantic_id", "valid_tokens", "sample_s", "serialization_s",
                    "gram_s", "elapsed_s", "payload_bytes", "auxiliary_calls", "conditional_resamples",
                    "wire_bytes", "audit_replica_bytes", "audit_json_bytes")
        missing = [key for key in required if key not in row]
        if missing:
            raise ValueError(f"missing {missing} in {path}")
        payload = row["payload_bytes"]
        calls = row["auxiliary_calls"]
        rows.append({"seed": row["seed"], "index": row["index"], "semantic_id": row["semantic_id"],
                     "valid_tokens": row["valid_tokens"], "sample_s": row["sample_s"],
                     "serialization_s": row["serialization_s"], "gram_s": row["gram_s"],
                     "elapsed_s": row["elapsed_s"], "conditional_resamples": row["conditional_resamples"],
                     "wire_bytes": row["wire_bytes"], "audit_replica_bytes": row["audit_replica_bytes"],
                     "audit_json_bytes": row["audit_json_bytes"], "MC6_bytes": payload["MC6"],
                     "C23_bytes": payload["C23"], "MC6_calls": calls["MC6"], "C23_calls": calls["C23"]})
    if not rows:
        raise SystemExit("no measured mixed receipts")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "r4_costs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    total = {key: sum(row[key] for row in rows) for key in rows[0] if key not in ("seed", "index", "semantic_id")}
    total["groups"] = len(rows)
    total["mean_elapsed_s"] = total["elapsed_s"] / len(rows)
    total["mean_sample_s"] = total["sample_s"] / len(rows)
    total["mean_gram_s"] = total["gram_s"] / len(rows)
    status = "COMPLETE" if len(rows) == 144 else "PARTIAL"
    (args.output / "r4_summary.json").write_text(json.dumps({"status": status, "planned_groups": 144, "measured_receipts": total}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": status, "planned_groups": 144, "groups": len(rows), "elapsed_s": total["elapsed_s"]}, sort_keys=True))


if __name__ == "__main__":
    main()
