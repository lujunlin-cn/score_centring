"""Recheck the decision packet against the archived JSON and CSV without writing source evidence."""

import csv
import io
import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = {
    "check_identification": "identification",
    "check_energy_only": "energy_only",
    "check_fixed_support": "fixed_support",
    "check_targets": "targets",
    "token_evidence": "token_evidence",
    "group_evidence": "group_evidence",
    "support_witness": "support_witness",
    "center_budget": "center_budget",
    "direction_check": "direction_check",
    "scale_check": "scale_check",
}


def check(expected, actual, label):
    if isinstance(expected, dict):
        if expected.keys() != actual.keys():
            raise ValueError(f"keys at {label}")
        for key in expected:
            check(expected[key], actual[key], f"{label}.{key}")
    elif isinstance(expected, list):
        for i, (left, right) in enumerate(zip(expected, actual, strict=True)):
            check(left, right, f"{label}[{i}]")
    elif isinstance(expected, float):
        if not math.isclose(expected, actual, rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError(f"numeric value at {label}")
    elif expected != actual or type(expected) is not type(actual):
        raise ValueError(f"mismatch at {label}")


def verify():
    for program, receipt in FILES.items():
        output = subprocess.check_output([sys.executable, "-B", str(HERE / (program + ".py"))])
        expected = json.loads((HERE / (receipt + ".json")).read_bytes())
        check(expected, json.loads(output), program)
        print("PASS", program, flush=True)
    output = subprocess.check_output([sys.executable, "-B", str(HERE / "group_evidence.py"), "--rows"])
    actual = list(csv.DictReader(io.StringIO(output.decode("utf-8"))))
    with (HERE / "holdout.csv").open(encoding="utf-8", newline="") as fp:
        expected = list(csv.DictReader(fp))
    if len(expected) != 192:
        raise ValueError("Wrong holdout row count")
    for row, result in zip(expected, actual, strict=True):
        if row.keys() != result.keys():
            raise ValueError("Changed CSV columns")
        for key, value in row.items():
            if value == result[key]:
                continue
            if key in {
                "seed",
                "index",
                "id",
                "correct",
                "mixed",
                "diagonal_positive",
                "full_positive",
                "sign_min_index",
                "sign_max_index",
            }:
                raise ValueError(f"Changed group identity or label at {row['id']}")
            check(float(value), float(result[key]), f"CSV {key}")
    print("PASS holdout.csv", len(actual), flush=True)


if __name__ == "__main__":
    verify()
