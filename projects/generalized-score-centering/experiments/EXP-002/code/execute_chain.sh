#!/usr/bin/env bash
set -eo pipefail

root=/root/work/filestorage/hajimi2026
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$code"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1

results=$1
checkpoints=$2
commit=$3
smoke=$4
dataset="$root/assets/datasets/exp002-countdown-v0.2"
mkdir -- "$results"
mkdir -- "$checkpoints"

event() {
    printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$results/chain.status"
}

if ! (
    test -s source.sha256 || exit 1
    sha256sum -c source.sha256 || exit 1
    for model in 0.8B 2B; do
        python3 diagnostic_probe.py "/root/work/filestorage/Qwen3.5-$model-Base" "$dataset/validation_$model.jsonl" || exit 1
    done
    python3 - "$smoke" "$dataset" "$commit" "$results" <<'PY'
import json
from pathlib import Path
import sys
from countdown_data import hash_file, write_json

smoke, data, commit, results = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
proof = json.loads((smoke / "dataset_check" / "dataset_verification.json").read_text())
assert proof["unique_questions"] == 22000 and proof["status"] == "PASS"
models = ["0.8B", "2B"]
for model in models:
    check = json.loads((smoke / f"smoke-{model}" / "smoke_result.json").read_text())
    assert check["status"] == "PASS"
    regression = check["formal_sampler_regression"]
    assert len(regression["outcomes"]) == 8
    assert 0 <= regression["sampler_max_row_sum_error"] <= 2e-6
    outcome = json.loads((smoke / f"smoke-{model}" / "outcome.json").read_text())
    assert outcome["status"] == "COMPLETE"
    old = json.loads((smoke / f"smoke-{model}" / "run_manifest.json").read_text())
    assert old["source_commit"] == commit and old["seed"] == 2026121102
    assert old["dataset_manifest_sha256"] == hash_file(data / "dataset_manifest.json")
    assert old["prompt_manifest_sha256"] == hash_file(data / f"prompt_manifest_{model}.json")
    for entry in ("policy.py", "run_exp002.py", "countdown_data.py"):
        tested = Path(entry)
        assert old["code_sha256"][entry] == hash_file(tested), entry
    for entry in ("optimization/code/vllm_probability_capture.py", "optimization/code/sitecustomize.py"):
        tested = Path("..") / entry
        assert old["code_sha256"][entry] == hash_file(tested), entry
sha_paths = [data / "dataset_manifest.json", *(data / f"prompt_manifest_{m}.json" for m in models)]
write_json(results / "execution_freeze.json", dict(
    source_commit=commit, model_seed_order=[[m, seed] for m in models for seed in (2026121102, 2026121103, 2026121104)],
    inputs={str(path): hash_file(path) for path in sha_paths},
    code_hashes=Path("source.sha256").read_text().splitlines(), smoke_directory=str(smoke),
    checkpoint_policy={"0.8B": [16, 64], "2B": [64], "recovery_steps": {"0.8B": 16, "2B": 32},
                       "retain_recovery_until_inference_checkpoints_verified": True},
    allocation={"sampler": "npu:0", "learner": "npu:1"},
    seed_replay="Each group uses a deterministic SHA-256 derived seed. No portable mutable RNG state is required across steps."))
PY
) >"$results/freeze.log" 2>&1; then
    event BLOCKED execution_freeze
    exit 1
fi

for model in 0.8B 2B; do
    for index in 1 2 3; do
        seed=$((2026121101 + index))
        run=$(printf 'RUN-%03d' "$index")
        mkdir -p -- "$results/$run" "$checkpoints/$run"
        case_dir="$results/$run/$model"
        case_log="$results/$run/${model}_console.log"
        event START "$run" "$model" "$seed"
        if python3 -u run_exp002.py --model "$model" --seed "$seed" --dataset "$dataset" \
            --output "$case_dir" --checkpoints "$checkpoints/$run/$model" \
            --source-commit "$commit" >"$case_log" 2>&1; then
            event COMPLETE "$run" "$model" "$seed"
        else
            if [[ -f "$case_dir/outcome.json" ]]; then
                state=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["status"])' "$case_dir/outcome.json")
            else
                state=BLOCKED
            fi
            event "$state" "$run" "$model" "$seed" "log=$case_log"
            exit 1
        fi
    done
done
if python3 aggregate.py "$results" >"$results/aggregate.log" 2>&1; then
    event COMPLETE all_models_and_seeds
else
    event PARTIAL aggregate
    exit 1
fi
