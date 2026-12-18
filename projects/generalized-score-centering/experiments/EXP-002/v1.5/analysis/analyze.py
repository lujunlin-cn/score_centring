"""Analyze sealed v1.5 fixed-trajectory receipts without changing them.

Input can be one JSON array, an object containing ``rows``, a JSONL file, or a
directory containing row JSON files. The output directory must be new. The
analysis module validates every receipt before calculating risks, costs and the
pre-registered 5,000-group bootstrap.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

from stats17 import summarize


def _decode(path: Path):
    if path.suffix == ".jsonl":
        rows = []
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
            rows.extend(_rows_from_value(value, path))
        return rows
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON receipt: {path}") from exc
    return _rows_from_value(value, path)


def _rows_from_value(value, source: Path):
    if isinstance(value, list):
        if not all(isinstance(item, dict) for item in value):
            raise ValueError(f"Non-object receipt in {source}")
        return value
    if isinstance(value, dict) and isinstance(value.get("rows"), list):
        if not all(isinstance(item, dict) for item in value["rows"]):
            raise ValueError(f"Non-object row in {source}")
        return value["rows"]
    if isinstance(value, dict) and isinstance(value.get("row"), dict):
        return [value["row"]]
    if isinstance(value, dict) and "gram" in value and "phase" in value:
        return [value]
    return []


def read_rows(source: str | Path) -> list[dict]:
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_file():
        rows = _decode(path)
    else:
        rows = []
        for child in sorted(path.rglob("*.json")) + sorted(path.rglob("*.jsonl")):
            if child.name in {"summary.json", "run_manifest.json"}:
                continue
            rows.extend(_decode(child))
    if not rows:
        raise ValueError(f"No sealed analysis rows found under {path}")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Receipt JSON, JSONL, or directory")
    parser.add_argument("--output", required=True, help="New analysis directory")
    args = parser.parse_args(argv)
    rows = read_rows(args.input)
    summary = summarize(rows, args.output)
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
