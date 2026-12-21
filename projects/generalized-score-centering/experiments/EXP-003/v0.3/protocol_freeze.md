# EXP-003 v0.3 · Qwen3-14B long-training replication

Status: **DRAFT_FOR_TEST_GATE**

This version replaces the fixed-track 24-question confirmation plan. The experiment follows the completed Qwen3-1.7B R16b long-training protocol and uses the 14B model to generate three independent training seeds.

## Training design

- Model: `/root/work/filestorage/models/Qwen3-14B`, revision `40c069824f4251a91eefaf281ebe4c544efd3e18`.
- Seeds: `2026121401`, `2026121402`, `2026121403`.
- Each seed: 32 updates, 8 prompt groups per update, group size 8, 256 groups, 2,048 responses.
- Training questions: the frozen `author_train` schedule derived from `exp002-countdown-v0.6`, using the same SHA-256 schedule rule as EXP-002 v1.5. Each seed has its own deterministic 256-question schedule.
- Prompt, tokenizer, `enable_thinking=False`, answer parser, AST/Fraction verifier, reward and advantage mapping are copied from EXP-002 v1.5.
- The long-training arm is the ordinary Score A arm, matching the completed Qwen3-1.7B R16b snapshot-generation run. There is no second SC learner arm in this protocol. Each seed has one sampler and one A learner state.

## Optimization and learner

- Full-parameter BF16 device weights with FP32 CPU master weights.
- SGD with LR `0.01`, momentum `0`, weight decay `0`.
- Global token-level loss normalization by valid response-token count.
- The formal arm is ordinary Score A, matching R16b. Full-vocabulary Score
  Centering is not applied in this A-only learner. Sampler probabilities are
  detached and retained only in rollout receipts and parity diagnostics.
- KV reuse, segmented reverse, graph/fast path and bounded CPU offload are enabled only after exact trajectory, probability, gradient and cotangent parity.
- Checkpoints at updates 8, 16, 24 and 32. Each seed requires fresh-process restore and first-step replay.
- Platform task priority high, resume enabled, maximum 20 automatic retries.

## Test gate before dispatch

The two-card test environment must show a successful one-step learner rehearsal with finite non-zero full-parameter gradients, exact rollout/q/reward/advantage receipts, a non-zero SGD displacement, checkpoint seal and fresh-process restore. The rehearsal may use the existing eight-group engineering input only to validate the implementation path. It is not a scientific result and cannot substitute for the 256-group seed.

After the test gate, the three long-running platform tasks are dispatched independently, one seed per task. The task command must contain the seed, run ID, code SHA, model SHA, tokenizer SHA, schedule digest and checkpoint root.

## Stop conditions

Stop a seed and preserve the scene on probability drift, A/B rollout mismatch, NaN/Inf, zero or non-finite gradient, checkpoint or replay failure, all-zero reward streak, schedule mismatch, missing receipt or disk/HBM exhaustion. Incomplete seeds remain PARTIAL.

## Interpretation

The long-training run tests whether the 14B implementation can reproduce the 1.7B training protocol and produce auditable snapshots. It does not by itself establish a general training advantage. Any claim about SC versus ordinary Score requires a separate matched-arm analysis and independent Result Audit.
