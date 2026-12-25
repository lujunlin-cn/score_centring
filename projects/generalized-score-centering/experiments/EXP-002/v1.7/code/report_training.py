"""Create the D22-C formal tables from verified portable receipts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import tarfile
from tempfile import TemporaryDirectory

from check_training import ARMS, SEEDS, require, verify


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def summarize(records):
    costs, contrasts = [], []
    for row in records:
        common = row["common"]
        measured = {}
        tokens = row["tokens"]
        for arm in ARMS:
            entry = row["arms"][arm]
            times = entry["costs"]
            six = common["draw6_s"] if arm != "L0" else 0.
            redraw = common["conditional_s"] if arm == "C23" else 0.
            encode = common.get(arm + "_encode_s", 0.)
            transfer = times.get("h2d_s", 0.) + times.get("d2h_s", 0.)
            total = (common["rollout_s"] + six + redraw + encode + transfer +
                     times.get("decode_s", 0.) + times.get("forward_s", 0.) +
                     times.get("backward_s", 0.) + times["optimizer_s"])
            measured[arm] = total
            costs.append(dict(seed=row["seed"], step=row["step"], arm=arm, tokens=tokens,
                attributed_s=total, attributed_ms_per_token=total * 1000/tokens,
                checkpoint_inclusive_s=total+times["checkpoint_s"], rollout_s=common["rollout_s"],
                draw6_s=six, conditional_s=redraw, encode_s=encode, decode_s=times.get("decode_s", 0.),
                forward_s=times.get("forward_s", 0.), backward_s=times.get("backward_s", 0.),
                h2d_s=times.get("h2d_s", 0.), d2h_s=times.get("d2h_s", 0.),
                h2d_bytes=times.get("h2d_bytes", 0), d2h_bytes=times.get("d2h_bytes", 0),
                optimizer_s=times["optimizer_s"], checkpoint_s=times["checkpoint_s"],
                wire_bytes=entry["wire_bytes"], sampler_peak_bytes=common["sampler_peak_allocated_bytes"],
                learner_peak_bytes=times["peak_allocated_bytes"]))
        mc, joint = [row["arms"][arm] for arm in ARMS[1:]]
        extra = measured["C23"] - measured["MC6"]
        decrease = mc["update"]["error2"] - joint["update"]["error2"]
        contrasts.append(dict(seed=row["seed"], step=row["step"], mixed=row["mixed"],
            train_accuracy=row["accuracy"], extra_s=extra, extra_ms_per_token=extra*1000/tokens,
            reduction_per_extra_second=decrease / extra if extra > 0 else None,
            update_reduction_abs=decrease, mc6_trajectory_error2=mc["trajectory_error2"],
            c23_trajectory_error2=joint["trajectory_error2"], actual_joint_wall_s=row["wall_s"],
            init_s=common["init_s"], eval_s=row.get("eval_s", 0.)))
    return costs, contrasts


def build(archive, stage, output):
    records = verify(archive, stage)
    costs, contrasts = summarize(records)
    if output.exists():
        raise FileExistsError(output)
    steps = 4 if stage == "full" else 1
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / "report"
        (folder / "logs").mkdir(parents=True)
        (folder / "figures").mkdir()
        with tarfile.open(archive, "r:gz") as source:
            for member in source:
                if member.name.startswith("logs/") and member.name.endswith(".log"):
                    data = source.extractfile(member).read()
                    (folder / "logs" / Path(member.name).name).write_bytes(data)
                if member.name in ("identity.json", "r2.json", "metrics.csv", "complete.json"):
                    (folder / member.name).write_bytes(source.extractfile(member).read())
        if stage == "full":
            with (folder / "metrics.csv").open(encoding="utf-8") as stream:
                metrics = list(csv.DictReader(stream))
            for cost in costs:
                record, = [r for r in metrics if r["arm"] == cost["arm"] and int(r["seed"]) == cost["seed"]
                           and int(r["step"]) == cost["step"]]
                require(abs(float(record["attributed_s"]) - cost["attributed_s"]) < 1e-7,
                        "Disagreement over cost attribution")
        else:
            metrics = []
            for r in records:
                for arm in ARMS:
                    e = r["arms"][arm]
                    metrics.append(dict(seed=r["seed"], arm=arm, step=1, correct=r["correct"],
                        eval_accuracy=r["evaluation"][arm]["accuracy"], tokens=r["tokens"],
                        gradient_norm=e["sgd"]["norm"], update_norm=e["sgd"]["delta_l2"],
                        update_error2=e.get("update", {}).get("error2"),
                        cosine=e.get("update", {}).get("cosine"),
                        trajectory_error2=e.get("trajectory_error2")))
            write_csv(folder / "metrics.csv", metrics)
        write_csv(folder / "costs.csv", costs)
        write_csv(folder / "contrasts.csv", contrasts)
        lines = ["# D22-C paired 1.7B updates", "",
                 "The table compares distances to the independently evolving full-vocabulary learner. "
                 "Each ratio pools squared distances over the three seeds before division. "
                 "Positive gains indicate a smaller pooled distance.", "",
                 "| Update | Six draws | Conditional redraws | Gain | Seeds improved | Seed gain SD |",
                 "| ---: | ---: | ---: | ---: | ---: | ---: |"]
        by_step = []
        for step in range(1, steps+1):
            group = [r for r in contrasts if r["step"] == step]
            mc = [r["mc6_trajectory_error2"] for r in group]
            joint = [r["c23_trajectory_error2"] for r in group]
            gains = [1 - c / m if m else None for m, c in zip(mc, joint)]
            gain = 1 - sum(joint)/sum(mc) if sum(mc) else None
            improved = sum(c < m for m, c in zip(mc, joint))
            sd = statistics.stdev(gains) if None not in gains else None
            by_step.append(dict(step=step, gains=gains, gain=gain, positive=improved, sd=sd))
            def percent(value):
                return "undefined" if value is None else f"{value:.3%}"
            lines.append(f"| {step} | {statistics.mean(mc):.7g} | {statistics.mean(joint):.7g} | "
                         f"{percent(gain)} | {improved}/3 | {percent(sd)} |")
        lines += ["", "## Separately generated validation responses", "",
                  "Each row uses four validation prompts per seed, eight responses per prompt. "
                  "The same validation prompts were used for all arms. These descriptive measurements "
                  "are distinct from the rewards of the single shared training sampler.", "",
                  "| Update | Full vocabulary | Six draws | Conditional redraws |", "| ---: | ---: | ---: | ---: |"]
        for step in (1, 4) if steps == 4 else (1,):
            group = [r for r in records if r["step"] == step]
            scores = [sum(r["evaluation"][arm]["correct"] for r in group) for arm in ARMS]
            lines.append(f"| {step} | {scores[0]}/96 | {scores[1]}/96 | {scores[2]}/96 |")
        extra = sum(r["extra_s"] for r in contrasts)
        decrease = sum(r["update_reduction_abs"] for r in contrasts)
        wall = sum(r["actual_joint_wall_s"] for r in contrasts)
        tokens = sum(r["tokens"] for r in records)
        lines += ["", "## Costs", "",
                  f"Total response tokens {tokens:,}. Joint update wall time {wall:.1f} s. "
                  f"Conditional redraws added {extra:.2f} attributed seconds across {len(records)} batches "
                  f"({extra*1000/tokens:.5f} ms per valid token). "
                  f"Total conditional sampling time was {sum(r['conditional_s'] for r in costs):.2f} s.", ""]
        if extra > 0:
            lines.append(f"Aggregate squared displacement error reduction per additional second was {decrease/extra:.7g}.")
        else:
            lines.append("Incremental cost was nonpositive, so the per-extra-second statistic is undefined.")
        lines += ["", "The serial cost model assigns shared stages once per arm and excludes diagnostic "
                  "comparisons and checkpoints. The separate checkpoint-inclusive column adds saving time. "
                  "HBM is peak allocated memory. Device traffic includes dense inputs and returned gradients. "
                  "The 96-bit message is a logical sampler interface. Transfer inside rollout and master "
                  "projection are included in rollout and optimizer times. Arm order may affect timings. "
                  "Joint update wall excludes initialization, validation and restart verification.", "",
                  "Three seeds and four validation prompts give limited evidence on task accuracy. "
                  "Beyond the first update gradient differences include evolving parameter states. "
                  "The optimizer clips using FP32 reductions. The trajectory comparisons use FP64 products."]
        (folder / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
        manifest = dict(stage=stage, status="COMPLETE", archive_sha256=checksum(archive), seeds=SEEDS,
                        steps_per_seed=steps, response_tokens=tokens, trajectory=by_step,
                        outputs={p.relative_to(folder).as_posix(): checksum(p)
                                 for p in folder.rglob("*") if p.is_file()})
        (folder / "run_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n",
                                                  encoding="utf-8")
        folder.rename(output)
    print(json.dumps(by_step))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("stage", choices=("r2", "full"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.archive, args.stage, args.output)
