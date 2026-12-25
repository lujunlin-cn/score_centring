"""R1: exact SGD-geometry diagnostics from archived 12x12 Gram receipts."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

LABELS = ("L0", "MC6.0", "MC6.1", "Ptail.0", "Ptail.1", "C23.0",
          "C23.1", "TOP32.0", "DMC6.0", "DMC6.1", "DC23.0", "DC23.1")
METHODS = ("MC6", "C23")
SEEDS = (2026121401, 2026121402, 2026121403)
LR = 0.01


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def gram_vectors(gram):
    matrix = np.asarray(gram, dtype=np.float64)
    if matrix.shape != (12, 12) or not np.isfinite(matrix).all():
        raise ValueError("invalid Gram shape or non-finite value")
    matrix = (matrix + matrix.T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    if eigenvalues.min() < -1e-7 * max(1.0, float(np.max(np.abs(matrix)))):
        raise ValueError("Gram is materially indefinite")
    eigenvalues = np.maximum(eigenvalues, 0.0)
    return eigenvectors @ np.diag(np.sqrt(eigenvalues))


def find_groups(root: Path):
    for seed in SEEDS:
        seed_root = root / str(seed)
        if not seed_root.is_dir():
            continue
        for path in sorted(seed_root.glob("group_*.json")):
            row = read_json(path)
            if row.get("labels") != list(LABELS):
                raise ValueError(f"label order changed in {path}")
            rewards = row.get("rewards")
            if not isinstance(rewards, list) or len(rewards) != 8:
                raise ValueError(f"missing rewards in {path}")
            if not row.get("mixed", False):
                continue
            yield seed, path, row


def one(seed, path, row):
    vectors = gram_vectors(row["gram"])
    idx = {name: i for i, name in enumerate(LABELS)}
    g0 = vectors[idx["L0"]]
    output = []
    for method in METHODS:
        left = (vectors[idx[f"{method}.0"]] + vectors[idx[f"{method}.1"]]) / 2.0
        delta = left - g0
        g0_norm = float(np.linalg.norm(g0))
        est_norm = float(np.linalg.norm(left))
        delta_norm = float(np.linalg.norm(delta))
        cosine = float(np.dot(g0, left) / (g0_norm * est_norm)) if g0_norm and est_norm else None
        linear_l0 = -LR * float(np.dot(g0, g0))
        linear_est = -LR * float(np.dot(g0, left))
        output.append({
            "seed": seed, "group": row["group"], "index": row["index"],
            "semantic_id": row["semantic_id"], "method": method,
            "reference_gradient_norm": g0_norm,
            "estimated_gradient_norm": est_norm,
            "gradient_mse": delta_norm ** 2,
            "update_mse": (LR * delta_norm) ** 2,
            "update_norm": LR * est_norm,
            "update_norm_relative_error": (LR * abs(est_norm - g0_norm) / (LR * g0_norm)
                                            if g0_norm else None),
            "direction_cosine": cosine,
            "linearized_loss_change_l0": linear_l0,
            "linearized_loss_change_estimate": linear_est,
            "linearized_loss_change_error": abs(linear_est - linear_l0),
        })
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for seed, path, row in find_groups(args.input):
        rows.extend(one(seed, path, row))
    if not rows:
        raise SystemExit("no mixed Gram groups found")
    args.output.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0])
    with (args.output / "r1_update_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader(); writer.writerows(rows)
    observed_groups = len(rows) // 2
    summary = {"status": "COMPLETE" if observed_groups == 144 else "PARTIAL",
               "representation": "gram_exact_surrogate", "planned_groups": 144,
               "groups": observed_groups, "seeds": sorted({r["seed"] for r in rows}),
               "learning_rate": LR, "methods": {}}
    for method in METHODS:
        selected = [r for r in rows if r["method"] == method]
        summary["methods"][method] = {
            "groups": len(selected),
            "mean_gradient_mse": float(np.mean([r["gradient_mse"] for r in selected])),
            "mean_update_mse": float(np.mean([r["update_mse"] for r in selected])),
            "mean_direction_cosine": float(np.mean([r["direction_cosine"] for r in selected])),
            "mean_update_norm_relative_error": float(np.mean([r["update_norm_relative_error"] for r in selected])),
            "mean_linearized_loss_change_error": float(np.mean([r["linearized_loss_change_error"] for r in selected])),
        }
    (args.output / "r1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
