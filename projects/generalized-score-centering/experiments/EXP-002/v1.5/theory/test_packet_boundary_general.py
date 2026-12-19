"""Small exact regression suite for the packet-boundary certificates."""
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[6]
SCRIPT = Path(__file__).with_name("packet_boundary.py")


def main():
    raw = subprocess.check_output([sys.executable, "-B", str(SCRIPT)], cwd=ROOT, text=True)
    rows = json.loads(raw)
    assert [(r["draws"], r["layers"]) for r in rows] == [(3, 2), (6, 24)]
    assert rows[0]["bias_quadratic_coefficient"] == "9/2"
    assert rows[1]["bias_quadratic_coefficient"] == "619/2"
    assert rows[0]["augmented_rank"] == rows[0]["restricted_rank"] + 1
    assert rows[1]["augmented_rank"] == rows[1]["restricted_rank"] + 1
    assert Fraction(rows[1]["bias_quadratic_coefficient"]) > 0
    print("PASS packet-boundary exact certificates")


if __name__ == "__main__":
    main()
