# EXP-003 / 14B fixed-track execution protocol draft

This is a preparation document. It does not authorize dispatch and does not modify an existing EXP-003 freeze.

## Purpose

Use Qwen3-14B to test whether the restricted-interface fixed-trajectory boundary observed on Qwen3-0.6B and, conditionally, Qwen3-1.7B remains numerically reproducible at a larger dense model. The target is a scale replication of the fixed-track theorem and cost/risk comparison.

## Required approval before dispatch

- Human approves a new EXP-003 version and protocol freeze.
- GPT completes implementation audit against the exact release SHA.
- Model and tokenizer hashes are sealed.
- Dataset, question schedule, prompt and answer parser hashes are sealed.
- Resource topology, checkpoint root and retry policy are recorded.
- The six method labels and call/byte accounting are frozen.

## Proposed topology

Use two containers with four Ascend 910B2 cards each if the platform exposes the requested topology. One sampler lane and learner lanes must be identified by device IDs in the manifest. If the platform cannot guarantee the topology, stop before execution and create a new amendment.

## Methods

- `L0`: full replay reference.
- `Ptail`: original proportion-tail baseline from the fixed author implementation.
- `MC6`: six independent conditional draws.
- `C23`: one original count plus 23 conditional resamples.
- `DC23`: independent audit replica of C23.
- `winner_probability`: only if a separate approved interface is added. It is not silently mixed into the v1.5 channel.

## Design

- Three seeds, shared question schedule and independent seed-specific random streams.
- 48 confirmation groups per seed, 8 responses per group.
- Same fixed behavior snapshot for all methods.
- No parameter updates during the fixed-track confirmation.
- Two numerical paths with independent accumulation order.
- Full parameter VJP and FP64 block Gram. No logit-space proxy.
- 5,000 PCG64 prompt-group bootstrap draws, at least 4,750 valid draws.
- Checkpoint and replay receipts for every long-running stage.

## Success gate

The v1.5 primary gate remains unchanged unless a new protocol version is approved. `PASS_PRIMARY` requires both numerical paths to agree, at least eight mixed groups per seed, valid denominators, two or more positive seed estimates, positive leave-one-seed-out gains and a lower 95% bootstrap bound above 5%. A sign reversal is reported as `REVERSED`, an interval below 5% as `BELOW_TARGET`, and all incomplete or conflicting evidence as `UNRESOLVED` or `PARTIAL`.

## Stop gate

Stop and preserve the scene on NaN/Inf, probability mismatch, checkpoint mismatch, missing response rows, all-zero reward seed, A/B rollout mismatch, invalid denominator, path disagreement or insufficient bootstrap coverage.

## Storage and artifact layout

Keep model and raw checkpoint files under `/root/work/filestorage` with separate model, dataset, benchmark and checkpoint folders. Copy only sealed summaries, manifests, metrics, logs and figures into the Git repository. Transfer large checkpoints to the user's Windows archive after verification, then record their SHA-256 and deletion receipt.

## Paper role

A passing 14B fixed-track run strengthens scale robustness. It does not prove multi-step optimization gain. A matched 14B SC/A training comparison requires a separate freeze with shared rollouts, equal token normalization, independent optimizer state and a pre-registered reward/variance endpoint.
