import csv
import json
from pathlib import Path

import numpy as np

from job13 import SEEDS, GROUPS_PER_SEED
from stats13 import LABELS, summarize


def _row(seed, index):
    rng = np.random.default_rng(seed + index)
    basis = rng.normal(size=(len(LABELS), 6))
    gram = basis @ basis.T
    return {
        "phase": "development",
        "seed": seed,
        "index": index,
        "semantic_id": f"synthetic-{seed}-{index}",
        "rewards": [0, 1] * 4,
        "lengths": [4] * 8,
        "valid_tokens": 32,
        "elapsed_s": 1.0,
        "sample_s": 0.1,
        "gram_s": 0.2,
        "labels": list(LABELS),
        "gram": gram.tolist(),
        "payload_bytes": {"MC6": 12, "Ptail": 12, "C23": 12,
                           "TOP32": 256, "DMC6": 12, "DC23": 12},
    }


def test_complete_synthetic_summary(tmp_path):
    rows = [_row(seed, index) for seed in SEEDS for index in range(GROUPS_PER_SEED)]
    summary = summarize(rows, tmp_path / "analysis")
    assert summary["status"] == "COMPLETE"
    assert summary["bootstrap"]["draws"] == 5000
    assert summary["primary"]["decision"] in {"UNRESOLVED", "SUPPORTED", "REVERSE"}
    with (tmp_path / "analysis" / "sensitivity.csv").open(newline="") as stream:
        assert sum(1 for _ in csv.reader(stream)) > 1
    json.loads((tmp_path / "analysis" / "summary.json").read_text())
