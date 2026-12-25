"""R2/R3 paired SGD on an exact Euclidean realization of archived Grams.

This is deliberately named a surrogate. The realized vectors preserve the
recorded full-parameter inner products, while avoiding a second 1.7B VJP run.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from r1_gram_updates import METHODS, SEEDS, gram_vectors, find_groups

LR = 0.01


def vector_pair(row, method):
    vec = gram_vectors(row["gram"])
    idx = {name: i for i, name in enumerate(("L0", "MC6.0", "MC6.1", "Ptail.0", "Ptail.1",
                                              "C23.0", "C23.1", "TOP32.0", "DMC6.0", "DMC6.1", "DC23.0", "DC23.1"))}
    g0 = vec[idx["L0"]]
    estimate = (vec[idx[f"{method}.0"]] + vec[idx[f"{method}.1"]]) / 2.0
    return g0, estimate


def collect(input_root):
    by_seed = {seed: [] for seed in SEEDS}
    for seed, path, row in find_groups(input_root):
        by_seed[seed].append((path, row))
    for seed in SEEDS:
        by_seed[seed].sort(key=lambda item: item[1]["index"])
    return by_seed


def run(seed, entries, updates):
    selected = entries[: updates * 8]
    if len(selected) < updates * 8:
        raise ValueError(f"seed {seed} has only {len(entries)} mixed groups")
    states = {method: np.zeros(12, dtype=np.float64) for method in METHODS}
    records = []
    for step in range(1, updates + 1):
        block = selected[(step - 1) * 8: step * 8]
        grads = {}
        for method in METHODS:
            values = [vector_pair(row, method)[1] for _, row in block]
            grads[method] = np.mean(values, axis=0)
            before = states[method].copy()
            states[method] -= LR * grads[method]
            g0 = np.mean([vector_pair(row, method)[0] for _, row in block], axis=0)
            exact_before = before
            exact_after = exact_before - LR * g0
            records.append({
                "seed": seed, "step": step, "method": method,
                "groups": len(block), "reward": sum(sum(row["rewards"]) for _, row in block),
                "accuracy": sum(sum(row["rewards"]) for _, row in block) / 64,
                "trajectory_distance_to_l0": float(np.linalg.norm(states[method] - exact_after)),
                "update_direction_cosine": float(np.dot(grads[method], g0) /
                    (np.linalg.norm(grads[method]) * np.linalg.norm(g0)))
                    if np.linalg.norm(grads[method]) and np.linalg.norm(g0) else None,
                "update_norm": float(LR * np.linalg.norm(grads[method])),
                "update_norm_error": float(abs(LR * np.linalg.norm(grads[method]) - LR * np.linalg.norm(g0))),
                "representation": "gram_exact_surrogate",
            })
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=1)
    args = parser.parse_args()
    grouped = collect(args.input)
    rows = []
    for seed in SEEDS:
        rows.extend(run(seed, grouped[seed], args.updates))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "paired_trajectory.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summary = {"status": "COMPLETE" if args.updates == 4 and len(rows) == len(SEEDS) * args.updates * 2 else "PARTIAL",
               "representation": "gram_exact_surrogate", "planned_updates": 4,
               "seeds": list(SEEDS), "updates": args.updates, "groups_per_update": 8,
               "methods": {}}
    for method in METHODS:
        chosen = [row for row in rows if row["method"] == method]
        summary["methods"][method] = {
            "mean_direction_cosine": float(np.mean([r["update_direction_cosine"] for r in chosen])),
            "mean_update_norm_error": float(np.mean([r["update_norm_error"] for r in chosen])),
            "final_trajectory_distance_mean": float(np.mean([r["trajectory_distance_to_l0"] for r in chosen if r["step"] == args.updates])),
        }
    (args.output / "paired_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
