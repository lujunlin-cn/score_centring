# EXP-003 v0.5 · D14-A direct execution freeze

The author requested a fresh direct test of six estimators. The scheduler runs one independent two-device job per seed. Both sampler and learner load official post-trained Qwen3-14B. Parameter updates equal zero. No legacy learner or prompt history enters the run.

- [Protocol](../protocol_freeze.md) committed at a7db3eb20012f4816eba757039c53842f8af080d. The code, data packaging and per-question checks are bound to 3417266cfddcdfd2fbbb26bfd14e0cb8b6cb9650.
- Deployment path /root/work/hajimi2026/dispatch/d14a-3417266cfdd. Runner manifest SHA-256 c9d84b9466032befe1c726d89ed01c3e7b62d1a653546d5169eb4a327172b494. The ten files were uploaded to a new path after an hx dry run. Each job checks the entry point and manifest, then the pinned parent releases, original loss, dataset, tokenizer, model digests and runtime. [Bindings](../code/bindings.py) and [release builder](build.py).
- [Implementation review](../verification/implementation_audit.md). Four CPU measurement tests and seven offline readout tests passed. [Device gate](../verification/smoke.json) exits 0 on an independent engineering question, two real response positions per lane after a full rollout, 16 positions, mixed rewards, all 443 tensors, 13 directions and all four parameter stages. Both cards passed the same-weight 2e-6 check. This short gate covers mechanics and excludes the engineering question from confirmation. Full-length memory and restart behavior on the platform are assessed during execution.
- Fixed 72 questions, three disjoint blocks of 24, two independent replicas and 23 conditional redraws per replica. Random keys use the d14-confirmation phase as defined in [messages.py](../code/messages.py). Column order is the labels array in the gate receipt. The oracle records six int32 slots with six float64 conditional weights per replica. Cost fields auxiliary_draws and conditional_resamples are per replica. Both-replica totals are explicit. Stage timings sum worker seconds.
- Training task UI, pool 6, public resource group, custom rlinfra V4, high priority, one instance with two Ascend 910B2, 40 CPU cores and 480 GB per job, recovery enabled, cumulative retry ceiling 20. Recovery uses this run's sealed question prefix and replays its boundary. Every seed writes to /root/work/filestorage/ckpt/exp003-v05-d14a/confirmation/run-001/<seed>. Signs, thresholds, bootstrap and stop rules follow the protocol.

## gsc-d14a-14b-direct-s1

~~~bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
echo "3b9dbd836108d9f5ecfda77afaa350f59139a7ad91eab27f36e8bfa7cff2beaf  /root/work/hajimi2026/dispatch/d14a-3417266cfdd/run.py" | sha256sum -c -
exec python3 -IBu /root/work/hajimi2026/dispatch/d14a-3417266cfdd/run.py --seed 2026121401 --release c9d84b9466032befe1c726d89ed01c3e7b62d1a653546d5169eb4a327172b494 --run run-001
~~~

## gsc-d14a-14b-direct-s2

~~~bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
echo "3b9dbd836108d9f5ecfda77afaa350f59139a7ad91eab27f36e8bfa7cff2beaf  /root/work/hajimi2026/dispatch/d14a-3417266cfdd/run.py" | sha256sum -c -
exec python3 -IBu /root/work/hajimi2026/dispatch/d14a-3417266cfdd/run.py --seed 2026121402 --release c9d84b9466032befe1c726d89ed01c3e7b62d1a653546d5169eb4a327172b494 --run run-001
~~~

## gsc-d14a-14b-direct-s3

~~~bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
echo "3b9dbd836108d9f5ecfda77afaa350f59139a7ad91eab27f36e8bfa7cff2beaf  /root/work/hajimi2026/dispatch/d14a-3417266cfdd/run.py" | sha256sum -c -
exec python3 -IBu /root/work/hajimi2026/dispatch/d14a-3417266cfdd/run.py --seed 2026121403 --release c9d84b9466032befe1c726d89ed01c3e7b62d1a653546d5169eb4a327172b494 --run run-001
~~~
