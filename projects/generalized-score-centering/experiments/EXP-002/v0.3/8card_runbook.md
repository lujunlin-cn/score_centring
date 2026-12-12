# Eight-card execution runbook

`launch_8card_preflight.sh` is a preflight launcher. It does not start the six formal training cases.

The launcher expects the v0.3 directory, the verified `data/` output, both model directories from `model_pins.json`, and eight visible Ascend 910B2 devices. If `data/data_manifest.json` is missing, it runs the exact data builder before touching a model.

The two probability lanes run concurrently. The process-local pairs are `0,1` for Qwen3-0.6B and `2,3` for Qwen3-1.7B. Each lane uses local NPU 0 as sampler and local NPU 1 as learner. The old vLLM batch hook is checked first, then the HF incremental path measures batch sizes 1, 2, 4 and 8 at lengths 32, 128, 512 and 1,024.

After the 64-row probability matrix is merged, the two full-parameter gradient lanes run concurrently on physical pairs `4,5` and `6,7`. Both read the merged raw probability rows. Every lane has a separate output directory and log, so a failed model does not overwrite the other model's evidence.

```bash
cd /root/work/filestorage/hajimi2026/workspaces/exp002-v03-8card-source
bash launch_8card_preflight.sh /root/work/filestorage/hajimi2026/workspaces/exp002-v03-8card-run
```

The final status is `PREFLIGHT_COMPLETE` only after both model lanes pass. The formal mapping reserved for the later training launcher is fixed in `device_plan_8card.json`.

| Physical device | Later formal role |
|---:|---|
| 0 | 0.6B sampler |
| 1 | 0.6B A learner |
| 2 | 0.6B B learner |
| 3 | 1.7B sampler |
| 4 | 1.7B A learner |
| 5, 6 | Diagnostics and bootstrap workers |
| 7 | Orchestrator and checkpoint writer |

Before first use on the new host, check `npu-smi info`, the two model SHA-256 values, and the actual physical-to-logical device order. If the host enumerates cards differently, update the plan and record a new protocol or execution-freeze hash before running.
