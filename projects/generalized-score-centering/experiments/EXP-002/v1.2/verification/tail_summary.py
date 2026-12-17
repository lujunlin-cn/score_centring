"""Recheck the post hoc six-card spot checks against the sealed binary evidence."""
import hashlib
import json
from pathlib import Path

import numpy as np

from independent_tail_audit import SEEDS, archives, check, mean, read_rows, sealed
from tail_replay import CASES, UPSTREAM_SHA


ROOT = Path(__file__).parent / "tail-replay"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified(tag):
    folder = ROOT / tag
    receipt = json.loads((folder/"receipt.json").read_bytes())
    check(receipt["state"] == "SUCCEEDED" and receipt["exit_code"] == 0, tag)
    for name in ("stdout", "stderr"):
        path = folder / (name + ".log")
        check(path.stat().st_size == receipt[name + "_bytes"], path)
        check(sha(path) == receipt[name + "_sha256"], path)
    if tag == "jax":
        check(sha(ROOT.parent/"tail_replay.py") == receipt["script_sha256"], "replay changed")
    results = {}
    for seed, idx, pin in CASES:
        path = folder / f"{seed}.json"
        check(sha(path) == receipt["results"][path.name], path)
        item = json.loads(path.read_bytes())
        check(item["sealed_row_sha256"] == pin and item["seed"] == seed and item["index"] == idx, path)
        check(item["script"] == receipt["script_sha256"], "different replay program")
        if tag == "jax":
            check(item["upstream"] == UPSTREAM_SHA, "losses.py mismatch")
        results[seed] = item
    return results


def replay_metrics(row, replay):
    labels = replay["labels"]
    g = np.asarray(replay["gram"])
    check(len(labels) == len(set(labels)) and g.shape == (len(labels),)*2, "Gram layout")
    check(np.isfinite(g).all() and np.array_equal(g, g.T), "Gram values")
    check(np.linalg.eigvalsh(g)[0] >= -1e-12*np.trace(g), "Gram positivity")
    check(replay["trace_sha256"] == row["trace_sha256"], "trace mismatch")
    check(replay["counts"]["positions"] == row["valid_tokens"], "wrong row count")
    old = [row["labels"].index(k) for k in labels[:6]]
    original = np.array(row["gram"])[np.ix_(old, old)]
    diff = g[:6,:6] - original
    drift = np.max(np.abs(diff) / np.sqrt(np.outer(original.diagonal(), original.diagonal())))
    check(float(drift) == replay["normalized_gram_drift"], "unexpected Gram difference")
    coord = dict(zip(labels, np.eye(len(labels)), strict=True))

    def norm2(x):
        return float(x @ g @ x)

    def contrast(error, direct, reference):
        residual = direct - reference
        return {"error_vjp": norm2(error), "direct_difference": norm2(residual),
                "direct_over_error_vjp": norm2(residual) / norm2(error),
                "relative_vector_difference": np.sqrt(norm2(residual-error) / norm2(error))}

    def variant(x, base):
        delta = x-base
        d = norm2(delta)
        cross = float(2*delta @ g @ base)
        check(abs(norm2(x) - norm2(base) - d - cross) < 1e-9*norm2(x), "energy identity")
        return {"energy": norm2(x), "versus_base_ratio": norm2(x)/norm2(base),
                "difference_norm2": d, "cross_term": cross}

    mc = coord["MC.0"]
    top = coord["TOP32.0"]
    single = coord["Ptail.0"]
    mc_mean = (norm2(mc) + norm2(coord["MC.1"])) / 2
    pt_mean = (norm2(single) + norm2(coord["Ptail.1"])) / 2
    result = {"max_normalized_gram_change": float(drift), "mc_mse": mc_mean,
              "top_mse": norm2(top), "ptail_mse": pt_mean, "top_vs_mc": 1-norm2(top)/mc_mean,
              "ptail_vs_mc": 1-pt_mean/mc_mean, "counts": replay["counts"]}
    if "direct_MC" in coord:
        for name in ("MC", "TOP32", "Ptail"):
            result[name] = contrast(coord[name+".0"], coord["direct_"+name], coord["L0"])
        result["swapped_over_ideal"] = norm2(coord["swapped_TOP32"]) / norm2(top)
        result["torch_fp32"] = variant(coord["fp32_TOP32"], top)
        result["separate_top_vs_separate_mc0"] = 1 - (
            result["TOP32"]["direct_difference"] / result["MC"]["direct_difference"])
    else:
        result["floor_only"] = variant(coord["floor_only"], top)
        result["full_drift_over_l0"] = np.sqrt(norm2(coord["jax_full"]-coord["L0"]) / norm2(coord["L0"]))
        for name in ("TOP32", "Ptail"):
            jax = coord["jax_"+name]
            result[name] = contrast(jax, coord["jax_direct_"+name], coord["jax_full"])
            result[name]["relative_to_ideal"] = variant(jax, coord[name+".0"])
        result["jax_top_vs_historical_mc"] = 1-norm2(coord["jax_TOP32"])/mc_mean
    return result


def summary():
    files, questions = archives()
    groups = read_rows(files, questions)
    observed = {}
    for method in ("Ptail", "TOP32"):
        hardest = max((x for x in groups if x["mixed"]), key=lambda x: x[method]/x["MC"])
        observed[method] = hardest["question"]
    samples = {}
    for tag in ("initial", "jax"):
        samples[tag] = {}
        for seed, replay in verified(tag).items():
            i = replay["index"]
            path = f"seeds/{seed}/confirm/row_{i:03d}.json"
            row = sealed(files[path])
            check(json.loads(files[path])["sha256"] == replay["sealed_row_sha256"], "seal")
            qid = 448 + 32*SEEDS.index(seed) + i
            check(qid == replay["question"] and row["semantic_id"] == questions[str(qid)]["semantic_id"], qid)
            samples[tag][qid] = replay_metrics(row, replay)
    stats = {"all": [], "mixed": []}
    for r in groups:
        path = f"seeds/{r['seed']}/confirm/row_{(r['question']-448)%32:03d}.json"
        group = sealed(files[path])
        folder = group["payload_path"]
        trace = sealed(files[group["trace_path"]])
        y = np.concatenate([s["tokens"] for s in trace["outcomes"]])
        pair = np.dtype([("id", "<u4"), ("q", "<f8")])
        head = np.frombuffer(files[folder+"/TOP32_0.bin"], pair).reshape(-1,32)
        one = np.stack([np.frombuffer(files[folder+f"/Ptail_{j}.bin"], pair) for j in range(2)])
        per_group = dict(positions=len(y), main_outside=int(np.sum((head["id"] != y[:,None]).all(1))),
                         head_mass=float(head["q"].sum()), winner_mass=float(one["q"].sum())/2,
                         winner_top1=int((one["id"] == head["id"][:,0]).sum()),
                         q_tail_below_floor=int((1-head["q"].sum(1)<1e-6).sum()))
        stats["all"].append(per_group)
        if r["mixed"]:
            stats["mixed"].append(per_group)
    coverage = {}
    for key, subset in stats.items():
        totals = {k: sum(item[k] for item in subset) for k in subset[0]}
        n = totals["positions"]
        coverage[key] = dict(positions=n, main_outside=totals["main_outside"],
                             winner_frequency_at_top1=totals["winner_top1"]/(2*n),
                             winner_probability=totals["winner_mass"]/n,
                             top_mass=totals["head_mass"]/n, q_tail_below_floor=totals["q_tail_below_floor"])
    # A single group per update would rescale all its energies by (14/N)^2.
    normalized = [{**r, **{k: r[k]*(14/r['count'])**2 for k in ('MC','Ptail','TOP32')}} for r in groups]
    return {"scope": "Post hoc checks, 93/96 confirmed groups. NPU checks are three stress cases.",
            "largest_error_relative_to_mc": observed, "coverage": coverage,
            "single_group_token_normalized_gains": {
                k: 1-mean(normalized,k)/mean(normalized,"MC") for k in ("Ptail", "TOP32")},
            "replay": samples}


if __name__ == "__main__":
    print(json.dumps(summary(), indent=2, allow_nan=False))
