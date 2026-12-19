# EXP-003 14B engineering review checklist

Status: DRAFT_FOR_REVIEW. Each item is an approval input. No item authorizes dispatch.

| Area | Existing evidence | Proposed pre-freeze check | Status |
|---|---|---|---|
| Model and tokenizer | Pinned Qwen3-14B revision and local source manifests | Hash the real model, tokenizer, config, and index on the target volume | OPEN |
| Topology | Two-NPU and four-stage engineering probes | Inventory two containers with four 910B2 cards each and record physical/logical IDs | OPEN |
| Stage placement | QWEN14_STAGES = (0,9),(9,20),(20,31),(31,40) | Run a real four-card learner stage load and record HBM/RSS per stage | OPEN |
| Shared sampler | sampler14.py smoke path and replay checks | Bind one shared behavior trace per group and verify two independent replays | OPEN |
| Cross-container transport | Existing HCCL two-rank communication probe | Verify the approved payload boundary, timeout, retry, and byte receipts | OPEN |
| Full-parameter VJP | chain14.py stage-wise reverse sweep | Compare both numerical paths on the same 12 labels and all 443 tensors | OPEN |
| Sharded Gram | shard_gram.py accepts 8 or 16 rows | Extend or wrap it for the frozen 12-row layout and test streamed shard merges | OPEN |
| A32 persistence | checkpoints.py, paired_io.py, and policy_storage.py | Decide whether A32 is optional engineering/training state or a frozen experiment input. If used, archive and verify before release | OPEN |
| Disk accounting | preflight.json estimates and 1 TB scenarios | Recompute from live free bytes before each seed and keep a reserve margin | OPEN |
| Recovery | Local checkpoint unit tests and two-card restore probe | Interrupt one rank and replay the last committed group and checkpoint in a fresh process | OPEN |
| Archive closure | Windows archive and receipt helpers | Transfer sealed summaries and selected weights, verify SHA-256, then issue close | OPEN |
| Statistical adapter | v1.5 analysis has 48 groups/seed | Parameterize for approved 24 groups/seed only after GPT audits the implementation | OPEN |
| Execution freeze | v1.5 freeze pattern | Record code SHA, config digest, device map, model hashes, question digest, seed, command, and stop policy | OPEN |

No platform result is inferred from the local smoke suite.
