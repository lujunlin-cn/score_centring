"""Run one restartable Qwen3-1.7B ordinary-score A32 seed on a local NPU pair.

The six-card controller starts three copies with visible pairs 0,1, 2,3 and
4,5. The implementation reuses the audited v0.6 sampler, fused rollout,
accelerated learner and atomic checkpoint writer. It changes only the model,
the 32-step schedule, and the storage root frozen by v1.5.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

RELEASE = Path("/root/work/hajimi2026/releases/gsc11-six-6486504be6/code")
DATA = Path("/root/work/filestorage/datasets/exp002-countdown-v0.6")
ROOT = Path("/root/work/filestorage/ckpt/exp002-v15-formal")
MODEL = "Qwen3-1.7B"
SEEDS = (2026121401, 2026121402, 2026121403)
PAIRS = ("0,1", "2,3", "4,5")
UPDATES = 32


def run(seed):
    if seed not in SEEDS:
        raise ValueError(f"unexpected seed {seed}")
    pair = PAIRS[SEEDS.index(seed)]
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != pair:
        raise RuntimeError(f"expected logical pair {pair}")
    if os.environ.get("EXP002_PAIR") != pair:
        raise RuntimeError("missing pair binding")
    sys.path.insert(0, str(RELEASE))
    os.chdir(DATA)
    import torch
    import torch_npu
    import training
    from accelerated_learner import accumulate_group
    from fused_rollout import generate
    from training import train
    from policy import load
    from transformers import AutoTokenizer

    if torch.npu.device_count() != 2:
        raise RuntimeError("expected two visible NPUs")
    if not torch.are_deterministic_algorithms_enabled():
        torch.use_deterministic_algorithms(True, warn_only=False)
    training.UPDATES = UPDATES
    weights = json.loads((DATA / "data" / "weights.json").read_text())[MODEL]
    tokenizer = AutoTokenizer.from_pretrained(str(Path(weights["path"])), local_files_only=True)
    valid = set(tokenizer.get_vocab().values())
    sampler = load(MODEL, 0, learner=False)
    case = ROOT / MODEL / str(seed)
    case.mkdir(parents=True, exist_ok=True)
    (case / "logs").mkdir(parents=True, exist_ok=True)
    config = dict(protocol="EXP-002/v1.5", model=MODEL, seed=seed, width=2,
                  updates=UPDATES, groups_per_step=8, responses_per_group=8,
                  execution_sha256=os.environ["GSC_V15_FREEZE"])
    train_rows = training.rows(training.DATA / "train.jsonl")
    ordered = sorted(
        train_rows,
        key=lambda row: hashlib.sha256(
            training.encode(["v1.0", seed, "schedule", row["semantic_id"]])
        ).hexdigest(),
    )[: UPDATES * training.GROUPS]
    expected_ids = [row["semantic_id"] for row in ordered]

    def frozen_schedule(current_seed, rows):
        if current_seed != seed or len(rows) != len(train_rows):
            raise ValueError("Unexpected author_train schedule input")
        if [row["semantic_id"] for row in ordered] != expected_ids:
            raise ValueError("Changed author_train schedule")
        positions = {row["semantic_id"]: index for index, row in enumerate(train_rows)}
        return [dict(index=positions[row["semantic_id"]], semantic_id=row["semantic_id"]) for row in ordered]

    training.schedule = frozen_schedule
    training.UPDATES = UPDATES
    result = train(case, sampler, tokenizer, valid, config, sample_group=generate,
                   accumulate=accumulate_group, prefetch=True)
    print("A32_COMPLETE", seed, result, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    run(args.seed)


if __name__ == "__main__":
    main()

