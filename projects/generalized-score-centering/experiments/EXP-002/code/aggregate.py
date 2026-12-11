"""Aggregate model and seed runs without pooling their prompt clusters."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import mean, stdev

from analysis_metrics import estimate, percentile
from countdown_data import read_rows, stable_seed, write_json


def load_condition(folder):
    summary = json.loads((folder / "summary.json").read_text())
    groups = [row for row in read_rows(folder / "groups.jsonl") if "local_energy_ht" in row["metrics"][0]]
    half = len(groups) // 2
    return (tuple(group["behavior"]["semantic_id"] for group in groups),
            [group["metrics"] for group in groups[:half]],
            [group["metrics"] for group in groups[half:]], summary["gram"])


def paired(before, after, seed):
    base_ids, base_cal, base_eval, base_gram = before
    other_ids, other_cal, other_eval, other_gram = after
    if base_ids != other_ids:
        raise RuntimeError("Paired conditions used different prompt groups")
    cs, es = range(len(base_cal)), range(len(base_eval))
    left = estimate(base_cal, base_eval, base_gram, cs, es)
    right = estimate(other_cal, other_eval, other_gram, cs, es)
    keys = [key for key in left if left[key] is not None and right.get(key) is not None]
    results = {key: [] for key in keys}
    rng = random.Random(stable_seed(seed, "bootstrap"))
    for _ in range(1000):
        cal, heldout = rng.choices(cs, k=len(cs)), rng.choices(es, k=len(es))
        a = estimate(base_cal, base_eval, base_gram, cal, heldout)
        b = estimate(other_cal, other_eval, other_gram, cal, heldout)
        for key in keys:
            if a.get(key) is not None and b.get(key) is not None:
                results[key].append(b[key] - a[key])
    output = {}
    for key, values in results.items():
        values.sort()
        output[key] = dict(delta=right[key] - left[key], valid_resamples=len(values),
                           sample_sd=stdev(values) if len(values) > 1 else None,
                           ci95=[percentile(values, .025), percentile(values, .975)] if values else None)
    return output


def aggregate(root):
    observations, between_seeds = [], defaultdict(list)
    complete = set()
    for manifest_path in sorted(root.glob("RUN-*/*/run_manifest.json")):
        run = manifest_path.parent
        outcome = json.loads((run / "outcome.json").read_text())
        if outcome["status"] != "COMPLETE":
            raise RuntimeError(f"Aggregate requires a completed case: {run}")
        manifest = json.loads(manifest_path.read_text())
        seed, model = manifest["seed"], Path(manifest["model"]).name
        complete.add((model, seed))
        conditions = {p.parent.name: load_condition(p.parent) for p in (run / "verification").glob("*/summary.json")}
        comparisons = [("shared0", name) for name in conditions if name != "shared0"]
        comparisons += [pair for pair in [("A16", "B16"), ("A64", "B64")] if all(x in conditions for x in pair)]
        for start, end in comparisons:
            observations.append(dict(seed=seed, model=model, start=start, end=end,
                                     paired=paired(conditions[start], conditions[end], seed)))
        summary = json.loads((run / "verification" / "A64" / "summary.json").read_text())
        for name in ("reward_weighted_cross", "variance_gap_relative"):
            entry = summary["metrics"].get(name)
            between_seeds[(model, name)].append(dict(seed=seed, value=entry["value"] if entry else None,
                                                     policy_signal=summary["policy_signal"]))
    expected = {(f"Qwen3.5-{size}-Base", seed) for size in ("0.8B", "2B")
                for seed in (2026121102, 2026121103, 2026121104)}
    if complete != expected:
        raise RuntimeError(f"Missing or unexpected completed model/seed cases: {complete ^ expected}")
    across = []
    for (model, metric), values in sorted(between_seeds.items()):
        usable = [row["value"] for row in values if row["value"] is not None and row["policy_signal"]]
        across.append(dict(model=model, metric=metric, per_seed=values, meaningful_seeds=len(usable),
                           mean=mean(usable) if usable else None,
                           sample_sd=stdev(usable) if len(usable) > 1 else None,
                           same_direction=all(x > 0 for x in usable) or all(x < 0 for x in usable) if len(usable) == 3 else None))
    write_json(root / "paired_summary.json", {"comparisons": observations, "across_seeds": across})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    aggregate(parser.parse_args().root)
