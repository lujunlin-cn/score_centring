# EXP-003 v0.3 A32 execution freeze

Human confirmed three platform tasks after the gate. This approval supersedes the draft flag in the pre-gate seed manifest. The gate job j-80a0fcd78388b56bc17b29543832 exited successfully with an eight-group replay at 2026-12-21 23:46:32 Asia/Shanghai. Original logs and the four FP32 shards reside in /root/work/filestorage/ckpt/exp003-v03-gate-20261221-r4/2026121401. First-step training inputs and weights match the three per-seed input bindings. The training release is /root/work/hajimi2026/releases/gsc14-formal-16ebf7c, Git 16ebf7ccd8ac257d2b2064bcfc9489441865f0bf, SHA-256 a1f5d19a25150e60bbb4af67aec39f5210dd219c47ef14b19e5be74eab661d19. The operational wrapper start_seed.py has SHA-256 eafcd34a2c6f2a37f59a28ddd8d1ed861101f4eddd61af3f7a7c2cbe281b0a3a. It enables replay on retries, validates the sealed history and completes the interrupted receipt window. The wrapper uses the gate's long14.py with the formal seed and run ID in each seed JSON. The commands below supersede the relative shell templates in the task descriptions.

Each task requests rlinfra V4, one instance, 2 Ascend 910B2, 40 CPU cores, 480 GB, high priority and 20 automatic recovery attempts. Logical 0 samples from the initial Qwen3-14B and logical 1 trains A. Clip the global token-normalized gradient to L2 1 before SGD. The fourth consecutive update with no mixed group stops before updating. Initial equal-weight parity uses 2e-6. Subsequent observations report policy drift. A32 completion requires all 32 updates, all 256 groups, step 1 restore and replay, plus complete milestones 8/16/24/32. The goal is snapshot generation.

The three tasks need 708.88 GB for twelve milestone payloads. Step 1 recovery payloads are temporary, eligible for retirement only after validating a later recoverable milestone and preserving all receipts. The 1.7B archive transfer continues in parallel. Available space before dispatch is 735.87 GB. Check storage during execution and verify backups before releasing redundant 1.7B data.

## gsc-v03-14b-a32-s1

```bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
echo "eafcd34a2c6f2a37f59a28ddd8d1ed861101f4eddd61af3f7a7c2cbe281b0a3a  /root/work/hajimi2026/dispatch/exp003-v03-20261221/start_seed.py" | sha256sum -c -
exec python3 -Bu /root/work/hajimi2026/dispatch/exp003-v03-20261221/start_seed.py 2026121401
```

## gsc-v03-14b-a32-s2

```bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
echo "eafcd34a2c6f2a37f59a28ddd8d1ed861101f4eddd61af3f7a7c2cbe281b0a3a  /root/work/hajimi2026/dispatch/exp003-v03-20261221/start_seed.py" | sha256sum -c -
exec python3 -Bu /root/work/hajimi2026/dispatch/exp003-v03-20261221/start_seed.py 2026121402
```

## gsc-v03-14b-a32-s3

```bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
echo "eafcd34a2c6f2a37f59a28ddd8d1ed861101f4eddd61af3f7a7c2cbe281b0a3a  /root/work/hajimi2026/dispatch/exp003-v03-20261221/start_seed.py" | sha256sum -c -
exec python3 -Bu /root/work/hajimi2026/dispatch/exp003-v03-20261221/start_seed.py 2026121403
```
