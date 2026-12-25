# EXP-004 v0.1 · Human decision record

## Decision

The researcher approved extending the 14B study from fixed-trajectory gradient reconstruction to a short end-to-end training experiment that may support reward and short-horizon training-trajectory claims.

The experiment is capped at **16 updates**. Results from this protocol must not be described as evidence for asymptotic convergence, long-run stability, cross-task generalization, or deployment efficiency.

## Required scope

- Three independent seeds.
- The same post-trained Qwen3-14B initial checkpoint and tokenizer for all seeds.
- Independent optimizer state and parameter trajectory for each arm.
- Default arms are full-vocabulary reference L0, ordinary six-draw MC6, and conditional redraw C23.
- Each arm rolls out from its own updated policy after every update. Reusing one frozen behavior batch for all 16 updates is not valid for an end-to-end reward claim.
- Equal rollout budgets, task partitions, random-seed rules, and held-out evaluation prompts across arms.
- Record reward, accuracy, collapse rate, KL, TV, gradient and parameter displacement, distance to L0, per-update cost, memory, checkpoint/reload receipts, and retry history.
- Separate training-sampler reward from held-out evaluation reward.
- Use paired bootstrap across the three seeds and preserve all raw rollout, probability, reward, advantage, and checkpoint receipts.

## Required control

The protocol must define a compute-matched independent-resampling control. MC24 is the preferred control because C23 uses more conditional samples than MC6. If MC24 is not run for all 16 updates, it must run for a pre-registered one-update or four-update comparison. Long-horizon causal wording must then remain limited to the MC6 versus C23 comparison.

## Gates before dispatch

1. Finish EXP-003 v0.6 and its independent result audits.
2. Write and freeze the EXP-004 protocol_freeze.md and execution_freeze.md files.
3. Run a one-update real-machine pilot with fresh-process restore.
4. Pass GPT implementation audit and verify live storage and rolling-checkpoint policy.
5. Dispatch the three-seed 16-update run only after the pilot passes.

The earlier 14B A-only plan record is PARTIAL and cannot serve as a completed matched baseline. A new frozen A/L0 plus C23 comparison is required, with MC6 included when the compute budget permits.

## Status

DECISION_RECORDED · PROTOCOL_NOT_FROZEN · NOT_DISPATCHED
