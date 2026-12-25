# Result audit · EXP-002 v1.6

**WITHDRAWN.** The following historical checklist is superseded by the
correction at the top of report.md. Exclude all v1.6 runs from D22-C estimates.

## Audit state

`IN_REVIEW`. This file records the audit checklist for independent GPT review.

## Checks completed by the implementation

- All observed Gram matrices have the frozen 12-label order.
- Non-finite values and materially indefinite Grams are rejected.
- MC6 and C23 use paired replicas from the same group.
- SGD learning rate is fixed at 0.01 with zero momentum and weight decay.
- R1 dot products are derived from full-parameter Gram entries.
- Remote scripts returned exit code 0 through hx CLI.
- NPU smoke changed both independent parameter tensors and left both cards
  healthy after completion.
- The real-model VJP engineering smoke reached Qwen3-1.7B model loading and
  rollout, then failed at the author-tail JAX helper because the test image has
  no `jax` package. This is a recorded environment blocker, not a pass.

## Open review items

- Verify the raw archive count against the planned 144 mixed groups.
- Confirm that the surrogate wording is preserved in every paper table.
- Require new full-model paired VJP receipts before claiming R2/R3 as training
  evidence.
- Review the cost denominator and whether conditional-resampling cost should be
  normalized by valid response tokens or prompt groups.
- Decide whether to add JAX to a new test image before repeating the real-VJP
  smoke. The current run must remain failed and excluded from R1–R4 aggregates.

No independent GPT Result Audit has been completed in this run. The current
scientific status is therefore PARTIAL and the restricted claim above is the
maximum supported claim.
