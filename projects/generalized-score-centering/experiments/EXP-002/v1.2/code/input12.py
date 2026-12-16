"""Pin v1.2 inputs locally, then restore one A32 snapshot without the archive."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile

V12 = Path(__file__).resolve().parents[1]
EXP = V12.parent
for folder in (EXP / "v1.1/code", EXP / "v0.6/code", EXP / "v0.6/engineering"):
    if folder.is_dir() and str(folder) not in sys.path:
        sys.path.append(str(folder))

from build_data import sha
from countdown import score
from runtime11 import SEEDS, digest

MANIFEST = V12 / "inputs.json"
MANIFEST_DIGEST = "9d99b36d10757d6f219d9933ef9bf5a2f4871fd8c1659ba0f05fe7c55ed7ac7b"
MANIFEST_FILE_SHA256 = "754355bea0df35d6bb5eb90d0e9ad3e50fb2dc77ea3fc5e214216168848c80ce"
DATA_SHA = "1b791b01354a46555606d80691b75d6fc96fa0b3d009c9b4623268d73db740c0"
HASHES_SHA = "73fceb04e9d20c7759847962381cbe6f8d4792adb3506c0b86dc5bafbb347508"
PROTOCOL_SHA = "bac0ccfa2d61af2bb9167e3ea083fea450330d8415ffc64079ae0d41291fcfff"
PROTOCOL_COMMIT = "d6de15584924a181fb001d13275bf0e1dd4ac1de"


def _indices(seed, phase):
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError(f"Unknown seed {seed}")
    i = SEEDS.index(seed)
    if phase == "smoke":
        return range(1)
    if phase == "cal":
        return range(416 + i * 8, 424 + i * 8)
    if phase == "confirm":
        return range(448 + i * 32, 480 + i * 32)
    raise ValueError(f"Unknown phase {phase}")


def input_manifest():
    raw = MANIFEST.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_FILE_SHA256:
        raise ValueError("Frozen v1.2 manifest file changed")
    manifest = json.loads(raw)
    if digest(manifest) != MANIFEST_DIGEST:
        raise ValueError("Frozen v1.2 manifest changed")
    return manifest


def _check_row(row):
    if digest([sorted(row["numbers"]), row["target"]]) != row["semantic_id"]:
        raise ValueError("Countdown semantic ID mismatch")
    for key in ("proof", "reference"):
        if score(row[key], row["numbers"], row["target"]) != (1, "correct"):
            raise ValueError(f"Invalid Countdown {key}")


def cases(seed, phase):
    indices = _indices(seed, phase)
    manifest = input_manifest()
    source = "smoke" if phase == "smoke" else "test"
    result = []
    for index in indices:
        row = manifest["questions"][source][str(index)]
        _check_row(row)
        result.append(dict(row, split=phase, split_index=index, interface="tags"))
    return result


def load_snapshot(seed, path, device=1):
    """Load only the requested FP32 master on CPU and project onto a BF16 learner."""
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError(f"Unknown seed {seed}")
    if type(device) is not int or device not in (0, 1):
        raise ValueError("Expected process-local device 0 or 1")
    record = input_manifest()["snapshots"][str(seed)]
    path = Path(path)
    if not path.is_file() or path.stat().st_size != record["bytes"]:
        raise ValueError("Wrong A32 checkpoint size")
    import train11
    import torch

    learner = train11._learner(device)
    if digest(learner.optimizer.state_dict()) != record["state"]["optimizer_sha256"]:
        raise ValueError("SGD configuration changed")
    # TrialLearner.restore checks file SHA, metadata, parameter order, shapes and dtypes.
    learner.restore(path, record["sha256"], record["metadata"])
    if train11._model_receipt(learner) != record["state"]:
        raise ValueError("A32 FP32, BF16 or SGD digest mismatch")
    model = learner.model
    if model.training or any(p.dtype != torch.bfloat16 or not p.requires_grad
                             for p in model.parameters()):
        raise ValueError("Expected an eval-mode full-parameter BF16 learner")
    return model


def _questions():
    path = EXP / "v0.5/logs/dataset.tar.gz"
    if sha(path) != DATA_SHA:
        raise ValueError("Countdown archive changed")
    with tarfile.open(path) as archive:
        files = {k: archive.extractfile(f"author_{k}.jsonl").read()
                 for k in ("test", "smoke", "train", "screen", "ablate", "reward")}
    rows = {name: [json.loads(line) for line in data.splitlines()] for name, data in files.items()}
    if len(rows["test"]) != 1000 or len(rows["smoke"]) != 1:
        raise ValueError("Countdown split size changed")
    old = rows["test"][:416]
    for name in ("train", "screen", "ablate", "reward", "smoke"):
        old.extend(rows[name])
    excluded_ids = {r["semantic_id"] for r in old}
    excluded_numbers = {tuple(sorted(r["numbers"])) for r in old}
    result = {"smoke": {"0": rows["smoke"][0]}, "test": {}}
    _check_row(rows["smoke"][0])
    for phase in ("cal", "confirm"):
        for seed in SEEDS:
            for index in _indices(seed, phase):
                row = rows["test"][index]
                _check_row(row)
                numbers = tuple(sorted(row["numbers"]))
                if row["semantic_id"] in excluded_ids or numbers in excluded_numbers:
                    raise ValueError(f"Repeated question or number multiset {index}")
                excluded_ids.add(row["semantic_id"])
                excluded_numbers.add(numbers)
                result["test"][str(index)] = row
    info = {k: dict(count=len(rows[k]), sha256=hashlib.sha256(files[k]).hexdigest())
            for k in ("test", "smoke")}
    return result, info


def _snapshots(archive_root):
    import torch
    import train11
    from recovery_gate import tensor_digest

    torch.set_num_threads(4)
    hashes = EXP / "v1.1/runs/RUN-002/verification/archive/hashes.json"
    if sha(hashes) != HASHES_SHA:
        raise ValueError("RUN-002 archive index changed")
    index = {item["path"]: item for item in json.loads(hashes.read_bytes())["files"]}
    saved = json.loads((V12 / "trial_budget.json").read_bytes())["historical"]["saved_states"]
    run = archive_root / "RUN-002"
    freeze = run / "execution_freeze.json"
    if sha(freeze) != index["RUN-002/execution_freeze.json"]["sha256"]:
        raise ValueError("RUN-002 execution identity changed")
    identity = json.loads(freeze.read_bytes())
    result = {}
    for seed in SEEDS:
        case = run / "seeds" / str(seed)
        training = json.loads((case / "training_identity.json").read_bytes())
        if training != dict(engineering=False, identity=identity, seed=seed):
            raise ValueError("Training identity mismatch")
        chain = train11._history(case, identity, seed)
        if len(chain) != 32:
            raise ValueError("Incomplete paired checkpoint chain")
        for step in chain:
            name = f"RUN-002/seeds/{seed}/checkpoints/step_{step['step']:02d}.json"
            if sha(archive_root / name) != index[name]["sha256"]:
                raise ValueError(f"Unpinned chain entry {name}")
        entry = chain[-1]
        record = entry["arms"]["A"]
        path = train11._weights(case, entry, "A")
        name = path.relative_to(archive_root).as_posix()
        if (dict(path=name, bytes=record["bytes"], sha256=record["sha256"]) != saved[str(seed)]["A"]
                or index[name]["size"] != record["bytes"]
                or index[name]["sha256"] != record["sha256"] or sha(path) != record["sha256"]):
            raise ValueError("Unpinned A32 weights")
        metadata = train11._metadata(identity, seed, entry, "A")
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        master = state["master"]
        if state["metadata"] != metadata or any(t.dtype != torch.float32 for t in master.values()):
            raise ValueError("A32 metadata or dtype mismatch")
        bf16 = {k: t.bfloat16() for k, t in master.items()}
        observed = dict(master_sha256=tensor_digest(master), bf16_sha256=tensor_digest(bf16),
                        optimizer_sha256=digest(state["optimizer"]))
        if observed != record["state"]:
            raise ValueError("A32 tensor or optimizer state mismatch")
        result[str(seed)] = dict(record, path=name, metadata=metadata, step_digest=digest(entry),
                                 tensors=len(master), parameters=sum(t.numel() for t in master.values()))
        del bf16, master, state
    return result


def rebuild(archive_root):
    protocol = (V12 / "protocol_freeze.md").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(protocol).hexdigest() != PROTOCOL_SHA:
        raise ValueError("Protocol freeze mismatch")
    questions, files = _questions()
    return dict(protocol="EXP-002/v1.2", protocol_commit=PROTOCOL_COMMIT,
                protocol_freeze_sha256=PROTOCOL_SHA, dataset_sha256=DATA_SHA,
                archive_index_sha256=HASHES_SHA, sources=files, questions=questions,
                snapshots=_snapshots(archive_root))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive-root", required=True, type=Path,
                        help="Local archive folder containing RUN-002")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    options = parser.parse_args()
    result = rebuild(options.archive_root)
    if options.write:
        with MANIFEST.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    elif result != input_manifest():
        raise ValueError("Rebuilt v1.2 inputs differ")
    print(digest(result))
