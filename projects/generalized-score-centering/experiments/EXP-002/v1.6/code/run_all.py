"""Run R1-R4 and write a single machine-readable status receipt."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def run(command):
    completed = subprocess.run(command, check=True, text=True, capture_output=True)
    return completed.stdout.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    r1 = run([sys.executable, str(here / "r1_gram_updates.py"), "--input", str(args.input), "--output", str(args.output / "r1")])
    r2r3 = run([sys.executable, str(here / "r2_r3_paired_train.py"), "--input", str(args.input), "--output", str(args.output / "r2_r3"), "--updates", "1"])
    r4 = run([sys.executable, str(here / "r4_costs.py"), "--input", str(args.input), "--output", str(args.output / "r4")])
    values = {"r1": json.loads(r1), "r2_r3": json.loads(r2r3), "r4": json.loads(r4)}
    receipt = {"status": "COMPLETE" if all(value.get("status") == "COMPLETE" for value in values.values()) else "PARTIAL", **values,
               "full_model_vjp": False, "scope": "archived Gram-exact paired-update supplement"}
    (args.output / "run_manifest.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
