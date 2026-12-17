"""Offline receipt audit for the 45 mixed groups. Output JSON to stdout."""
import argparse
from collections import Counter
import json
import statistics

import numpy as np

from independent_tail_audit import SEEDS, archives, check, mean, read_rows, sealed
from tail_direct import LABELS, HELPER_SHA
from tail_replay import UPSTREAM_SHA
from tail_summary import ROOT, sha


def load_all(stage, mixed, files):
    path = ROOT / stage
    receipt = json.loads((path / "receipt.json").read_bytes())
    check(receipt["state"] == "SUCCEEDED" and receipt["exit_code"] == 0, stage)
    check(receipt["script_sha256"] == sha(ROOT.parent / f"tail_{stage}.py"), "runner SHA")
    for name in ("stdout", "stderr"):
        log = path / f"{name}.log"
        check(log.stat().st_size == receipt[name+"_bytes"] and sha(log) == receipt[name+"_sha256"], log)
    observed = {}
    for s in SEEDS:
        data = path / f"{s}.json"
        check(sha(data) == receipt["results"][data.name], data)
        for r in json.loads(data.read_bytes()):
            key = f"seeds/{s}/confirm/row_{r['index']:03d}.json"
            orig = sealed(files[key])
            number = r["question"]
            check(r["seed"] == s and number == 448+32*SEEDS.index(s)+r["index"], "number")
            check(json.loads(files[key])["sha256"] == r["row_sha256"], "unbound group")
            check(orig["trace_sha256"] == r["trace_sha256"] and number not in observed, key)
            if stage == "direct":
                check(r["script"] == receipt["script_sha256"] and r["upstream"] == UPSTREAM_SHA
                      and r["helper"] == HELPER_SHA and r["labels"] == LABELS, "direct code")
            observed[number] = r
    check(set(observed) == {r["question"] for r in mixed}, "mixed coverage")
    return observed


def forward_check(groups, files):
    mixed = [r for r in groups if r["mixed"]]
    raw = load_all("forward", mixed, files)
    out = Counter()
    for r in mixed:
        counters = raw[r["question"]]["counts"]
        check(counters["positions"] == r["count"], "missing positions")
        check(counters["winner_outside"] == r["winner_outside_both_replicas_total"], "winner coverage")
        check(abs(counters["sum_behavior_tail"] - (r["count"]-r["head_mass"])) < 1e-9, "q tail")
        out.update(counters)
    n = out["positions"]
    check(n == 90620 and len(mixed) == 45, "unexpected source scope")
    return dict(mixed_groups=len(mixed), counts=out, token_means={
        k.removeprefix("sum_"): v/n for k,v in out.items() if k.startswith("sum_")})


def errors(gram):
    g = np.array(gram, dtype=float)
    check(g.shape == (6, 6) and np.isfinite(g).all() and np.array_equal(g, g.T), "bad direct matrix")
    check(np.linalg.eigvalsh(g)[0] >= -1e-12*np.trace(g) and g[0,0] > 0, "invalid Gram")
    # The initial coordinate is the full-vocabulary reference. Subtract it
    # from each direct gradient before taking squared norms and cross products.
    relative = g[1:,1:] - g[1:,:1] - g[:1,1:] + g[0,0]
    check((relative.diagonal() > 0).all(), "zero or negative mixed error")
    result = {"full_norm2": g[0,0], "TOP32": relative[0,0], "TOP32_bias2": relative[0,0]}
    for key, i in (("MC", 1), ("Ptail", 3)):
        result[key] = (relative[i,i]+relative[i+1,i+1])/2
        result[key+"_bias2"] = relative[i,i+1]
    return result


def direct_check(groups, files):
    mixed = [r for r in groups if r["mixed"]]
    direct = load_all("direct", mixed, files)
    rows = []
    for original in groups:
        row = dict(original)
        if row["mixed"]:
            row.update(errors(direct[row["question"]]["gram"]))
        else:
            check(all(row[k] == 0 for k in ("MC", "Ptail", "TOP32")), "nonzero constant")
            row["full_norm2"] = 0
        rows.append(row)
    report = {}
    for key in ("MC", "Ptail", "TOP32"):
        energy = mean(rows, key)
        bias = mean(rows, key+"_bias2")
        ratios = [r[key]/o[key] for r,o in zip(rows,groups,strict=True) if r["mixed"]]
        losses = [r["question"] for r in rows if r[key] > r["MC"]]
        gains = []
        for seed in SEEDS:
            selection = [r for r in rows if r["seed"] == seed]
            gains.append(1-mean(selection,key)/mean(selection,"MC"))
        report[key] = dict(mse=energy, bias2=bias, variance=energy-bias,
                           mse_over_full_energy=energy/mean(rows,"full_norm2"),
                           gain=1-energy/mean(rows,"MC"), gain_per_seed=gains,
                           loss_ids=losses, wins=sum(1 for r in rows if r[key] < r["MC"]),
                           ratio_to_frozen_mse=energy/mean(groups,key),
                           mixed_min_median_max=[min(ratios),statistics.median(ratios),max(ratios)])
    return dict(groups=len(rows), mixed=len(mixed), by_seed=[sum(r["seed"]==s for r in rows) for s in SEEDS],
                measurements=report, direct_group_errors=[{
                    k:r[k] for k in ("question","seed","count","full_norm2","MC","Ptail","TOP32")
                } for r in rows])


def run(direct):
    files, questions = archives()
    groups = read_rows(files, questions)
    output = {"scope": "post hoc, 93/96 confirmation groups, frozen v1.2 unchanged",
              "forward": forward_check(groups, files)}
    if direct:
        output["direct"] = direct_check(groups, files)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.direct), indent=2, allow_nan=False))
