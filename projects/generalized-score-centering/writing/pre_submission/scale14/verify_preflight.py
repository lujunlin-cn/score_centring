"""Read-only checks for the proposed EXP-003 Qwen3-14B allocation.

Run with python -B. The only outputs are stdout and a success/failure exit code.
No model, platform access, external package, experiment launch or result is needed.
"""

import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import sys
import tarfile

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
EXP = PROJECT / "experiments/EXP-002"
ENGINEERING = PROJECT / "experiments/EXP-003/engineering"
sys.dont_write_bytecode = True
sys.path[:0] = [str(EXP / "v1.2/verification"), str(EXP / "v0.6/code")]
import window_splits
from check_split import DATASET, RG, SEEDS, check_source, describe, digest
from countdown import score


def read(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_later_receipts(ids):
    """Extend the v1.2 archive scan to the specified local evidence trees."""
    trees = [
        EXP / "v1.1/engineering/logs",
        EXP / "v1.2/verification/tail-replay",
        EXP / "v1.3/logs",
        EXP / "v1.3/runs",
        EXP / "v1.4/verification/replay006",
        EXP / "v1.5/engineering",
        EXP / "v1.5/diagnostics",
        ENGINEERING / "ascend-pair/runs",
    ]
    files = [
        EXP / "v1.4/engineering/run003_evidence.tar.gz",
        EXP / "v1.4/engineering/smoke_run006.tar.gz",
        EXP / "v1.5/formal/execution_freeze.json",
        EXP / "v1.5/formal/execution_freeze_relaunch.json",
    ]
    suffixes = {".json", ".jsonl", ".csv", ".log", ".md", ".txt"}
    for tree in trees:
        require(tree.is_dir(), f"Missing receipt tree {tree}")
        files.extend(p for p in tree.rglob("*") if p.is_file() and
                     (p.suffix in suffixes or p.name.endswith(".tar.gz")))
    candidates = {sid.encode() for sid in ids}
    pattern = re.compile(rb"[0-9a-fA-F]{64}")

    def matches(data):
        return any(hit.group().lower() in candidates for hit in pattern.finditer(data))

    counts = {"plain": 0, "archives": 0, "text_members": 0, "literal_matches": 0}
    for path in files:
        if path.name.endswith(".tar.gz"):
            counts["archives"] += 1
            with tarfile.open(path, "r|gz") as bundle:
                for member in bundle:
                    if member.isfile() and Path(member.name).suffix in suffixes:
                        data = bundle.extractfile(member).read()
                        require(not matches(data), f"Inspect {path.name}/{member.name}")
                        counts["text_members"] += 1
        else:
            require(not matches(path.read_bytes()), f"Inspect {path}")
            counts["plain"] += 1
    return counts


def check_questions():
    prior = read(EXP / "v1.2/verification/window_splits.json")
    # JSON keys for the excluded index are strings in the archived version.
    current = json.loads(json.dumps(window_splits.build()))
    require(current == prior, "Archived v1.2 allocation or history has changed")
    require(current["direct_text_and_single_level_tar_search"]["literal_matches"] == 0,
            "Review v1.1/v1.2 receipt matches")
    window = prior["windows"]["conditional_14"]
    require([window["start"], window["stop"], window["count"]] == [905, 977, 72],
            "Unexpected 14B interval")
    train, test, sources = check_source()
    selected = test[905:977]
    require(digest(selected) == window["ids_sha256"] and len(set(selected)) == 72,
            "14B identity mismatch")

    with tarfile.open(EXP / DATASET) as bundle:
        rows = list(map(json.loads, bundle.extractfile("author_test.jsonl").read().splitlines()))
        numbers = {tuple(sorted(row["numbers"])) for row in rows[905:977]}
        require(len(numbers) == 72, "Repeated candidate operand multiset")
        for name in read(EXP / "v0.5/data_manifest.json")["splits"]:
            data = bundle.extractfile(name + ".jsonl").read()
            for index, row in enumerate(map(json.loads, data.splitlines())):
                if name == "author_test" and 905 <= index < 977:
                    continue
                require(tuple(sorted(row["numbers"])) not in numbers,
                        f"Candidate multiset also in {name} at {index}")
    # The full RG validation bank includes rows outside the v0.5 role splits.
    with tarfile.open(EXP / RG) as bundle:
        for part in ("train", "validation", "test"):
            raw = bundle.extractfile(f"data/{part}.jsonl").read()
            for row in map(json.loads, raw.splitlines()):
                require(tuple(sorted(row["numbers"])) not in numbers,
                        f"Candidate multiset also in RG {part}")

    snapshot = read(EXP / "v1.2/inputs.json")["questions"]["test"]
    historical = [*range(416, 440), *range(448, 544)]
    require(snapshot == {str(i): rows[i] for i in historical}, "v1.2 input changed")
    development = read(EXP / "v1.4/inputs.json")["development"]
    require(development == {str(i): rows[i] for i in range(544, 568)}, "v1.4 input changed")
    confirmation = read(EXP / "v1.5/diagnostics/confirmation_inputs.json")
    require(confirmation["questions"] == [dict(rows[i], index=i) for i in range(761, 905)],
            "v1.5 confirmation table changed")
    training = read(EXP / "v1.4/engineering/arm17/question_table.json")
    require(training["source"] == "author_train", "Unknown training source")
    schedule, allocations, train_ids = [], [], set()
    for slot, seed in enumerate(SEEDS):
        ordered = sorted(train, key=lambda sid: digest(["v1.0", seed, "schedule", sid]))[:256]
        require(training["seeds"][str(seed)] == dict(ids=ordered, **describe(ordered)),
                f"v1.5 training schedule changed for {seed}")
        train_ids.update(ordered)
        start = 905 + 24 * slot
        stop = start + 24
        allocation = dict(first=start, last_inclusive=stop - 1, **describe(test[start:stop]))
        require(allocation == window["ordered_slots"][slot], f"Changed slot for {seed}")
        allocations.append(dict(seed=seed, training=describe(ordered), confirmation=allocation))
        for index in range(start, stop):
            row = rows[index]
            for field in ("proof", "reference"):
                require(score(row[field], row["numbers"], row["target"]) == (1, "correct"),
                        f"Invalid {field} for author_test[{index}]")
            schedule.append((seed, index - start, index, row["source_index"], test[index]))
    require(not train_ids.intersection(selected), "Training and confirmation overlap")
    summary = dict(
        status="DRAFT_FOR_REVIEW",
        dispatch_authorized=False,
        source_pins=sources["sha256"],
        author_test=sources["author_test"],
        conditional_14=describe(selected),
        reserve_untouched=prior["windows"]["reserve"]["count"],
        seeds=allocations,
        unique_training_ids=len(train_ids),
        candidate_operand_multisets=len(numbers),
        other_split_operand_overlaps=0,
        verified_witnesses=2 * len(schedule),
        history_v06=current["history_v06"],
        history_v11_v12=current["direct_text_and_single_level_tar_search"],
        additional_receipts=check_later_receipts(selected),
    )
    return schedule, summary


def capacity():
    """Compute decimal-byte estimates for a single A learner, one seed at a time."""
    model_path = PROJECT / "references/qwen3_14b_source.json"
    pins_path = ENGINEERING / "ascend-pair/qwen3_14b_pins.json"
    model = read(model_path)
    pins = read(pins_path)
    for path, expected in (
        (model_path, "f2566eb610e7f4ce25c78ef8a7c77e12d34d115614f3bb01a058dbcc1e8f5129"),
        (pins_path, "0d00e114c99d50324ebb6fa616dc8c8d27cfe608d2e594b6997c981f34aa9813"),
    ):
        normalized = path.read_bytes().replace(b"\r\n", b"\n")
        require(sha256(normalized).hexdigest() == expected, f"Changed source {path.name}")
    require(model["revision"] == pins["revision"] == "40c069824f4251a91eefaf281ebe4c544efd3e18",
            "Wrong model revision")
    files = pins["files"]
    shards = [file for name, file in files.items() if name.endswith(".safetensors")]
    require(len(shards) == 8 and all(shard["sha256"] for shard in shards),
            "Incomplete weight manifest")
    config = model["config.json"]["metadata"]
    hidden, vocab = config["hidden_size"], config["vocab_size"]
    # Match model_layout.py. Each layer has Q/K/V/O, three MLP projections,
    # two residual RMSNorms and two head norms. Embedding and head are untied.
    layer = (2 * hidden**2 + 2 * hidden * 8 * 128 + 3 * hidden * 17408
             + 2 * hidden + 2 * 128)
    stages = [9 * layer + vocab * hidden, 11 * layer, 11 * layer,
              9 * layer + vocab * hidden + hidden]
    parameters = sum(stages)
    require(not config["tie_word_embeddings"] and config["num_hidden_layers"] == 40
            and parameters == model["safetensors"]["total"] == 14_768_307_200
            and 2 * parameters == model["model.safetensors.index.json"]["metadata"]["total_size"],
            "Inconsistent 14B dimensions")
    master = 4 * parameters
    checkpoint = master + max(64 * 2**20, master // 100)
    model_files = sum(file["size"] for file in files.values())
    fixed = model_files + (80 + 100) * 10**9
    return dict(
        model_revision=model["revision"], model_files_bytes=model_files,
        parameters=parameters, stage_parameters=stages,
        fp32_master_bytes=master, estimated_checkpoint_bytes=checkpoint,
        raw_archive_a16_a32_bytes=6 * master, raw_96_writes_bytes=96 * master,
        train_peak_if_archived_bytes=fixed + 6 * checkpoint,
        train_peak_if_all_live_bytes=fixed + 10 * checkpoint,
        confirm_base_three_a32_bytes=fixed + 3 * checkpoint,
        confirm_base_nine_live_bytes=fixed + 9 * checkpoint,
        full_gram_fp32_vectors_bytes=12 * master,
        stage_gram_fp32_vectors_bytes=[12 * 4 * p for p in stages],
        fp64_gram_bytes=12 * 12 * 8,
        max_group_q_fp32_bytes=8 * 1024 * vocab * 4,
        max_confirmation_q_fp32_bytes=72 * 8 * 1024 * vocab * 4,
        max_confirmation_two_replica_wire_bytes=72 * 8 * 1024 * (256 + 2 * 3 * 12),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", choices=["csv", "json"], help="Preview a derived file on stdout")
    args = parser.parse_args()
    rows, summary = check_questions()
    summary["capacity_estimates"] = capacity()
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["seed", "index", "split_index", "source_index", "semantic_id"])
    writer.writerows(rows)
    if args.show == "csv":
        print(output.getvalue(), end="")
    elif args.show == "json":
        print(json.dumps(summary, indent=2, allow_nan=False))
    else:
        require((HERE / "candidate_questions.csv").read_text(encoding="utf-8") == output.getvalue(),
                "Candidate CSV differs from reconstructed schedule")
        require(read(HERE / "preflight.json") == summary, "Preflight differs from local evidence")
        print("PASS offline checks | DRAFT | 3 x 24 |", summary["conditional_14"]["ids_sha256"])


if __name__ == "__main__":
    main()
